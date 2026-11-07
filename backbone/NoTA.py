import os
import json
import logging
import math
from typing import List, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from timm.models.vision_transformer import VisionTransformer as timm_ViT

_LOGGER = logging.getLogger(__name__)


# Safe loader: prefer weights_only=True (PyTorch future default). Fallback when needed.
def _safe_torch_load(path: str, allow_non_tensor: bool = False):
    """Load a checkpoint safely.

    - Tries weights_only=True first to avoid arbitrary code execution via pickle.
    - Falls back to default load for older PyTorch (no weights_only) or when
      non-tensor objects are expected and safe to load.
    """
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        # Older torch without weights_only kwarg
        return torch.load(path)
    except Exception:
        if allow_non_tensor:
            return torch.load(path)
        raise


def _save_torch_once_atomic(payload, path: str) -> bool:
    """Atomically create a torch checkpoint without ever replacing it.

    Returns True when this call created the file and False when an immutable
    checkpoint already existed.  The hard-link publication step exposes only a
    fully written temporary file and fails harmlessly if another writer won.
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if os.path.exists(path):
        return False
    tmp_path = f"{path}.tmp.{os.getpid()}.{id(payload)}"
    try:
        torch.save(payload, tmp_path)
        try:
            os.link(tmp_path, path)
            return True
        except FileExistsError:
            return False
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def default_tensor_factorization(dim: int, d: int = 3) -> List[int]:
    if dim == 768 and d == 3:
        return [12, 8, 8]
    if dim == 1024 and d == 4:
        return [8, 8, 8, 2]
    sizes = []
    remaining = dim
    for i in range(d - 1):
        s = max(2, int(round(remaining ** (1.0 / (d - i)))))
        while remaining % s != 0 and s > 2:
            s -= 1
        sizes.append(s)
        remaining //= s
    sizes.append(remaining)
    return sizes


_TASK_NORM_MODES = frozenset({'off', 'dense', 'factor_product'})


def _resolve_task_norm_mode(
    task_norm_mode: Optional[str], legacy_task_norm_rescale: bool
) -> str:
    """Resolve task normalization from explicit or fallback settings."""
    if task_norm_mode is None:
        return 'dense' if bool(legacy_task_norm_rescale) else 'off'
    if not isinstance(task_norm_mode, str):
        raise ValueError(
            "task_norm_mode must be one of 'off', 'dense', or 'factor_product'"
        )
    mode = task_norm_mode.strip().lower()
    if mode not in _TASK_NORM_MODES:
        raise ValueError(
            "task_norm_mode must be one of 'off', 'dense', or 'factor_product', "
            f"got {task_norm_mode!r}"
        )
    return mode


def _validate_factor_norm_epsilon(value: float) -> float:
    epsilon = float(value)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("factor_norm_epsilon must be finite and strictly positive")
    return epsilon


class ParameterScalar(nn.Module):
    def __init__(self, init: float = 1.0):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(float(init)))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.param


class ParameterVector(nn.Module):
    """Learnable vector parameter, used as a diagonal scaling on last rank dim.

    Shape: (R,) where R is the last rank dimension size of a core.
    """
    def __init__(self, size: int, init: float = 1.0):
        super().__init__()
        self.param = nn.Parameter(torch.full((int(size),), float(init)))

    def forward(self, x: Tensor) -> Tensor:
        # Broadcast on last dimension (rank-right)
        return x * self.param.view(1, 1, 1, -1)


def _coerce_beta_entry(entry):
    """Normalize stored beta entries to Python scalars or float lists."""
    if isinstance(entry, torch.Tensor):
        return [float(x) for x in entry.detach().cpu().view(-1).tolist()]
    if isinstance(entry, (list, tuple)):
        return [float(x) for x in entry]
    return float(entry)


class MPOCore(nn.Module):
    def __init__(self, in_i: int, out_i: int, r_left: int, r_right: int):
        super().__init__()
        self.G = nn.Parameter(torch.zeros(r_left, in_i, out_i, r_right))
        # Kaiming Uniform with a = sqrt(5)
        nn.init.kaiming_uniform_(self.G, a=math.sqrt(5))


def mpo_cores_to_dense(cores: List[Tensor]) -> Tensor:
    # Start with first core -> (out1, in1, r1)
    left = cores[0].permute(2, 1, 3, 0).contiguous().squeeze(-1)
    for i in range(1, len(cores)):
        Gi = cores[i]  # (r_prev, in_i, out_i, r_i)
        # Contract over r_prev, keep both previous (out,in) and current (in,out) modes
        # left: (o_prev, i_prev, r_prev), Gi: (r_prev, in_i, out_i, r_i)
        left = torch.einsum('abp,pcdr->abcdr', left, Gi)
        o_prev, i_prev, in_i, out_i, r_i = left.shape
        # Merge (o_prev,out_i) and (i_prev,in_i) to grow dense dimensions; keep r_i as rank
        left = left.permute(0, 3, 1, 2, 4).contiguous().view(o_prev * out_i, i_prev * in_i, r_i)
    # Sum over final rank to get dense (out_total, in_total)
    return left.sum(dim=-1)


def sum_task_cores(weighted_task_cores: List[List[Tensor]]) -> List[Tensor]:
    d = len(weighted_task_cores[0])
    outs = []
    for i in range(d):
        s = None
        for k in range(len(weighted_task_cores)):
            c = weighted_task_cores[k][i]
            s = c.clone() if s is None else s + c
        outs.append(s)
    return outs


class _NoTA_qkv_timm(nn.Module):
    def __init__(
        self,
        qkv: nn.Module,
        embed_dim: int,
        mpo_rank: int,
        mpo_depth: int,
        dims: Optional[List[int]] = None,
        task_id: int = 0,
        saved_q: Optional[Dict[str, List[Tensor]]] = None,
        saved_v: Optional[Dict[str, List[Tensor]]] = None,
        betas_prev: Optional[List[List[float]]] = None,
        betas_prev_ref: Optional[List[List[float]]] = None,
        beta_curr: Optional[List["ParameterScalar"]] = None,
        layer_index: int = 0,
        policy: str = 'all',
        k_freeze: int = 0,
        eval_mode: bool = False,
        use_implicit: bool = False,
        task_norm_rescale: bool = False,
        total_norm_rescale: bool = False,
        norm_rescale: Optional[bool] = None,
        alpha: float = 1.0,
        alpha_norm_floor: float = 0.0,
        global_norm_epsilon: Optional[float] = None,
        coarse_cores: Optional[List[int]] = None,
        fine_cores: Optional[List[int]] = None,
        beta_prev_trainable: bool = False,
        beta_prev_lambda: float = 0.0,
        rank_gating: bool = False,
        gate_reg: float = 0.0,
        global_rank_budget: Optional[int] = None,
        coarse_first: bool = False,
        current_task_boost: float = 1.0,
        beta_schedule: bool = True,
        zero_last_core_init: bool = False,
        zero_last_core_init_t0_only: bool = False,
        freeze_current_beta: bool = False,
        freeze_current_beta_t0_only: bool = False,
        freeze_last_core_beta: bool = False,
        freeze_current_alpha: bool = False,
        finalize_current_beta_after_task: bool = False,
        use_task_alpha: bool = False,
        task_alpha_prev: Optional[nn.ModuleList] = None,
        task_alpha_curr: Optional["ParameterScalar"] = None,
        task_alpha_prev_trainable: bool = True,
        use_bond_modulation: bool = True,
        train_bond_modulation: Optional[bool] = None,
        force_identity_bond_modulation: bool = False,
        train_task_coefficients: Optional[bool] = None,
        force_identity_task_coefficients: bool = False,
        use_coefficient_anchoring: bool = True,
        after_t0_mode: str = 'normal',
        task_norm_mode: Optional[str] = None,
        factor_norm_epsilon: float = 1e-12,
    ):
        super().__init__()
        self.qkv = qkv
        self.embed_dim = qkv.in_features
        assert self.embed_dim == embed_dim
        self.task_id = task_id
        self.rank = mpo_rank
        self.depth = mpo_depth
        self.dims = dims or default_tensor_factorization(embed_dim, mpo_depth)
        self.layer_index = layer_index
        self.policy = policy
        self.k_freeze = k_freeze
        self.eval_mode = eval_mode
        self.use_implicit = use_implicit
        self.task_norm_rescale = bool(task_norm_rescale)
        self.total_norm_rescale = bool(total_norm_rescale)
        if norm_rescale is not None:
            legacy_flag = bool(norm_rescale)
            if not self.task_norm_rescale:
                self.task_norm_rescale = legacy_flag
            if not self.total_norm_rescale:
                self.total_norm_rescale = legacy_flag
        self.task_norm_mode = _resolve_task_norm_mode(
            task_norm_mode, self.task_norm_rescale
        )
        self.task_norm_rescale = self.task_norm_mode == 'dense'
        self.factor_norm_epsilon = _validate_factor_norm_epsilon(
            factor_norm_epsilon
        )
        self.alpha = float(alpha)
        self.alpha_norm_floor = float(alpha_norm_floor)
        self.global_norm_epsilon = (
            max(self.alpha_norm_floor, 1e-12)
            if global_norm_epsilon is None
            else max(float(global_norm_epsilon), 1e-12)
        )
        self.zero_last_core_init = bool(zero_last_core_init)
        self.zero_last_core_init_t0_only = bool(zero_last_core_init_t0_only)
        # Core groups and coefficient controls.
        self.coarse_indices = set(coarse_cores or [])
        self.fine_indices = set(fine_cores or [])
        self.beta_prev_trainable = bool(beta_prev_trainable)
        self.beta_prev_lambda = float(beta_prev_lambda)
        self.rank_gating = bool(rank_gating)
        self.gate_reg = float(gate_reg)
        self.global_rank_budget = None if global_rank_budget is None else int(global_rank_budget)
        self.coarse_first = bool(coarse_first)
        self.current_task_boost = float(current_task_boost)
        self.beta_schedule = bool(beta_schedule)
        self.freeze_current_beta = bool(freeze_current_beta)
        self.freeze_current_beta_t0_only = bool(freeze_current_beta_t0_only)
        self.freeze_last_core_beta = bool(freeze_last_core_beta)
        self.freeze_current_alpha = bool(freeze_current_alpha)
        self.use_bond_modulation = bool(use_bond_modulation)
        self.train_bond_modulation = (
            None if train_bond_modulation is None else bool(train_bond_modulation)
        )
        self.force_identity_bond_modulation = bool(force_identity_bond_modulation)
        self.train_task_coefficients = (
            None if train_task_coefficients is None else bool(train_task_coefficients)
        )
        self.force_identity_task_coefficients = bool(force_identity_task_coefficients)
        self.use_coefficient_anchoring = bool(use_coefficient_anchoring)
        if not self.use_bond_modulation or self.train_bond_modulation is False:
            self.force_identity_bond_modulation = True
            self.beta_prev_trainable = False
            self.freeze_current_beta = True
            self.freeze_current_beta_t0_only = False
        elif self.train_bond_modulation is True:
            self.beta_prev_trainable = True
            self.freeze_current_beta = False
            self.freeze_current_beta_t0_only = False
        if self.train_task_coefficients is False:
            self.force_identity_task_coefficients = True
            self.freeze_current_alpha = True
            task_alpha_prev_trainable = False
        elif self.train_task_coefficients is True:
            self.freeze_current_alpha = False
            task_alpha_prev_trainable = True
        if not self.use_coefficient_anchoring:
            self.beta_prev_lambda = 0.0
        # allow post-task finalization even if betas were trained during the task
        self.finalize_current_beta_after_task = bool(finalize_current_beta_after_task)
        # task-level alpha settings
        self.use_task_alpha = bool(use_task_alpha)
        self.task_alpha_prev = task_alpha_prev if self.use_task_alpha else None
        self.task_alpha_curr = task_alpha_curr if self.use_task_alpha else None
        self.task_alpha_prev_trainable = bool(task_alpha_prev_trainable)

        # store after_t0_mode internally
        self._after_t0_mode = after_t0_mode

        self.prev_q = saved_q or {}
        self.prev_v = saved_v or {}
        # previous tasks' betas (floats), current task betas are ParameterVectors (diag on last-rank)
        self.betas_prev_per_core = betas_prev or []
        # Use immutable B references when supplied; otherwise anchor to the
        # previous-stage values.
        self.betas_prev_ref_per_core = (
            betas_prev_ref if betas_prev_ref is not None else self.betas_prev_per_core
        )
        # build cores first so we know rank-right sizes
        # MPO cores (task-specific T for current task)
        self.cores_q = nn.ModuleList([
            MPOCore(self.dims[i], self.dims[i], self.rank if i > 0 else 1, self.rank if i < self.depth - 1 else 1)
            for i in range(self.depth)
        ])
        self.cores_v = nn.ModuleList([
            MPOCore(self.dims[i], self.dims[i], self.rank if i > 0 else 1, self.rank if i < self.depth - 1 else 1)
            for i in range(self.depth)
        ])
        # current-task betas: per-core vectors sized by last-rank (r_right). Last core will have size 1 -> scalar.
        if beta_curr is not None:
            assert len(beta_curr) == self.depth, "beta_curr must have one entry per MPO core"
            self.beta_curr_per_core = nn.ModuleList(beta_curr)
        else:
            self.beta_curr_per_core = nn.ModuleList([
                ParameterVector(int(self.cores_q[i].G.shape[3]), 1.0) for i in range(self.depth)
            ])

        if self.force_identity_bond_modulation:
            identity_prev: List[List[List[float]]] = []
            for _ in range(len(self.betas_prev_per_core)):
                identity_prev.append([
                    [1.0] * int(self.cores_q[i].G.shape[3]) for i in range(self.depth)
                ])
            self.betas_prev_per_core = identity_prev
            self.betas_prev_ref_per_core = identity_prev

        # Optional: learnable previous betas with L2 regularization
        self.beta_prev_params = None
        self.beta_prev_ref = None
        if self.beta_prev_trainable and len(self.betas_prev_per_core) > 0:
            # keep references for regularization target while preserving vector structure
            self.beta_prev_ref = []
            mod_list = []
            for k in range(len(self.betas_prev_per_core)):
                saved_k = self.betas_prev_per_core[k]
                saved_ref_k = (
                    self.betas_prev_ref_per_core[k]
                    if k < len(self.betas_prev_ref_per_core)
                    else saved_k
                )
                ref_k: List = []
                vec_list = []
                for i in range(self.depth):
                    rr_i = int(self.cores_q[i].G.shape[3])
                    # Freeze last core for previous tasks: force constant 1.0 and no grad
                    if i == self.depth - 1:
                        pv = ParameterVector(1, 1.0)
                        with torch.no_grad():
                            pv.param.fill_(1.0)
                        pv.param.requires_grad = False
                        ref_k.append([1.0])
                        vec_list.append(pv)
                        continue
                    coerced = _coerce_beta_entry(saved_k[i]) if i < len(saved_k) else 1.0
                    coerced_ref = (
                        _coerce_beta_entry(saved_ref_k[i])
                        if i < len(saved_ref_k)
                        else coerced
                    )
                    if isinstance(coerced, list):
                        vec = coerced[:rr_i]
                        if len(vec) < rr_i:
                            vec = vec + [1.0] * (rr_i - len(vec))
                        if len(vec) == 0:
                            vec = [1.0] * rr_i
                        pv = ParameterVector(rr_i, 1.0)
                        with torch.no_grad():
                            pv.param.data = torch.tensor(vec, device=pv.param.device, dtype=pv.param.dtype)
                        if isinstance(coerced_ref, list):
                            ref_vec = coerced_ref[:rr_i]
                            if len(ref_vec) < rr_i:
                                ref_vec = ref_vec + [1.0] * (rr_i - len(ref_vec))
                            if len(ref_vec) == 0:
                                ref_vec = [1.0] * rr_i
                        else:
                            ref_vec = [float(coerced_ref)] * rr_i
                        ref_k.append([float(x) for x in ref_vec])
                        vec_list.append(pv)
                    else:
                        val = float(coerced)
                        pv = ParameterVector(rr_i, val)
                        if isinstance(coerced_ref, list):
                            ref_vec = coerced_ref[:rr_i]
                            if len(ref_vec) < rr_i:
                                ref_vec = ref_vec + [1.0] * (rr_i - len(ref_vec))
                            if len(ref_vec) == 0:
                                ref_vec = [1.0] * rr_i
                            ref_k.append([float(x) for x in ref_vec])
                        else:
                            ref_k.append([float(coerced_ref)] * rr_i)
                        vec_list.append(pv)
                self.beta_prev_ref.append(ref_k)
                ml = nn.ModuleList(vec_list)
                mod_list.append(ml)
            self.beta_prev_params = nn.ModuleList(mod_list)

        # Configure task-alpha trainability for previous tasks
        if self.use_task_alpha and self.task_alpha_prev is not None:
            for i in range(len(self.task_alpha_prev)):
                try:
                    if self.force_identity_task_coefficients:
                        with torch.no_grad():
                            self.task_alpha_prev[i].param.fill_(1.0)
                    self.task_alpha_prev[i].param.requires_grad = bool(self.task_alpha_prev_trainable)
                except Exception:
                    pass
        if self.use_task_alpha and self.task_alpha_curr is not None:
            if self.force_identity_task_coefficients:
                with torch.no_grad():
                    self.task_alpha_curr.param.fill_(1.0)
            if self.train_task_coefficients is not None:
                self.task_alpha_curr.param.requires_grad = bool(self.train_task_coefficients)

        # MPO cores (task-specific T for current task)
        self.cores_q = nn.ModuleList([
            MPOCore(self.dims[i], self.dims[i], self.rank if i > 0 else 1, self.rank if i < self.depth - 1 else 1)
            for i in range(self.depth)
        ])
        self.cores_v = nn.ModuleList([
            MPOCore(self.dims[i], self.dims[i], self.rank if i > 0 else 1, self.rank if i < self.depth - 1 else 1)
            for i in range(self.depth)
        ])

        # Beta handling policy
        with torch.no_grad():
            dev = self.qkv.weight.device if hasattr(self.qkv, 'weight') else None
            freeze_now = self.freeze_current_beta or (self.freeze_current_beta_t0_only and self.task_id == 0)
            for i in range(self.depth):
                if i < len(self.beta_curr_per_core):
                    # Keep the final-core beta fixed at one.
                    if self.freeze_last_core_beta and i == self.depth - 1:
                        if dev is not None:
                            self.beta_curr_per_core[i].param.data = self.beta_curr_per_core[i].param.data.to(dev)
                        self.beta_curr_per_core[i].param.data.fill_(1.0)
                        self.beta_curr_per_core[i].param.requires_grad = False
                    elif freeze_now:
                        if dev is not None:
                            self.beta_curr_per_core[i].param.data = self.beta_curr_per_core[i].param.data.to(dev)
                        self.beta_curr_per_core[i].param.data.fill_(1.0)
                        self.beta_curr_per_core[i].param.requires_grad = False
                    else:
                        if self.beta_curr_per_core[i].param.device != (dev or self.beta_curr_per_core[i].param.device):
                            self.beta_curr_per_core[i].param.data = self.beta_curr_per_core[i].param.data.to(dev)
                        self.beta_curr_per_core[i].param.requires_grad = True
            self.beta_schedule = False

        # rank-partition masks per core
        self.rank_masks_q = [None for _ in range(self.depth)]
        self.rank_masks_v = [None for _ in range(self.depth)]
        # rank gating between cores (interface along last rank dim)
        self.gates_q = [None for _ in range(max(0, self.depth - 1))]
        self.gates_v = [None for _ in range(max(0, self.depth - 1))]
        self.gate_masks_q = [None for _ in range(max(0, self.depth - 1))]
        self.gate_masks_v = [None for _ in range(max(0, self.depth - 1))]
        if self.rank_gating and self.depth > 1:
            for j in range(self.depth - 1):
                rr_q = int(self.cores_q[j].G.shape[3])
                rr_v = int(self.cores_v[j].G.shape[3])
                if rr_q > 1:
                    raw = torch.full((rr_q,), 2.0)
                    self.gates_q[j] = nn.Parameter(raw)
                    self.gate_masks_q[j] = torch.ones_like(raw)
                if rr_v > 1:
                    raw = torch.full((rr_v,), 2.0)
                    self.gates_v[j] = nn.Parameter(raw)
                    self.gate_masks_v[j] = torch.ones_like(raw)

        # Zero-initialize the last core for current task at init time if enabled
        if self.zero_last_core_init and (not self.zero_last_core_init_t0_only or self.task_id == 0):
            with torch.no_grad():
                try:
                    self.cores_q[-1].G.zero_()
                    self.cores_v[-1].G.zero_()
                except Exception:
                    pass

        # Cache dense sum of previous tasks when safe (betas_prev not trainable)
        self._prev_dense_q = None
        self._prev_dense_v = None
        if self.task_id > 0 and not self.beta_prev_trainable and not (self.use_task_alpha and self.task_alpha_prev_trainable):
            dev = self.qkv.weight.device if hasattr(self.qkv, 'weight') else None
            with torch.no_grad():
                def build_prev_dense(which: str) -> Optional[Tensor]:
                    prev = self.prev_q if which == 'q' else self.prev_v
                    W_prev: Optional[Tensor] = None
                    for k in range(self.task_id):
                        key = f"task_{k}_layer_{self.layer_index}_{which}"
                        if key not in prev:
                            continue
                        cores_k = [t.detach() for t in prev[key]]
                        if dev is not None:
                            cores_k = [t.to(dev) for t in cores_k]
                        # betas for task k: default 1.0 (supports scalar or vector per core)
                        bks = self.betas_prev_per_core[k] if k < len(self.betas_prev_per_core) else [1.0] * self.depth
                        if len(bks) != self.depth:
                            bks = (bks + [1.0] * self.depth)[: self.depth]
                        scaled = []
                        for i in range(self.depth):
                            rr_i = int(cores_k[i].shape[3])
                            if isinstance(bks[i], (list, tuple)):
                                vec = list(map(float, bks[i]))
                                if len(vec) < rr_i:
                                    vec = vec + [1.0] * (rr_i - len(vec))
                                elif len(vec) > rr_i:
                                    vec = vec[:rr_i]
                                b_vec = torch.tensor(vec, device=cores_k[i].device)
                            else:
                                b_vec = torch.full((rr_i,), float(bks[i]), device=cores_k[i].device)
                            Gi = self._scale_core_with_beta(cores_k[i], b_vec, task_idx=k)
                            scaled.append(Gi)
                        scaled = self._shape_task_direction(scaled, task_idx=k)
                        Wk = mpo_cores_to_dense(scaled)
                        W_prev = Wk if W_prev is None else (W_prev + Wk)
                    return W_prev
                self._prev_dense_q = build_prev_dense('q')
                self._prev_dense_v = build_prev_dense('v')

        # Apply training policy and enforce beta scheduling
        self.apply_training_policy(self.policy, self.k_freeze)
        if self.beta_schedule:
            for i in range(self.depth):
                if i < len(self.beta_curr_per_core):
                    self.beta_curr_per_core[i].param.requires_grad = False

        # Ablations applied after task 0.
        if self.task_id > 0:
            if self._after_t0_mode == 'freeze_coef':
                # Train MPO cores with current coefficients fixed at one.
                try:
                    if hasattr(self, 'beta_curr_per_core') and self.beta_curr_per_core is not None:
                        for i in range(self.depth):
                            if hasattr(self.beta_curr_per_core[i], 'param'):
                                self.beta_curr_per_core[i].param.requires_grad = False
                                with torch.no_grad():
                                    self.beta_curr_per_core[i].param.fill_(1.0)
                except Exception:
                    pass
                if self.use_task_alpha:
                    try:
                        if self.task_alpha_curr is not None and hasattr(self.task_alpha_curr, 'param'):
                            self.task_alpha_curr.param.requires_grad = False
                            with torch.no_grad():
                                self.task_alpha_curr.param.fill_(1.0)
                    except Exception:
                        pass
                
                # Freeze historical coefficients at their stored values.
                if self.beta_prev_params is not None:
                    for ml in self.beta_prev_params:
                        for b in ml:
                            if hasattr(b, 'param'):
                                b.param.requires_grad = False
                if self.use_task_alpha and self.task_alpha_prev is not None:
                    for m in self.task_alpha_prev:
                        if hasattr(m, 'param'):
                            m.param.requires_grad = False
                            
            elif self._after_t0_mode == 'freeze_mpo':
                # Reuse task-0 cores and adapt coefficients only.
                try:
                    key_q = f"task_0_layer_{self.layer_index}_q"
                    key_v = f"task_0_layer_{self.layer_index}_v"
                    if key_q in self.prev_q:
                        with torch.no_grad():
                            for i in range(self.depth):
                                src_q = self.prev_q[key_q][i]
                                if src_q.device != self.cores_q[i].G.device:
                                    src_q = src_q.to(self.cores_q[i].G.device)
                                self.cores_q[i].G.copy_(src_q)
                    if key_v in self.prev_v:
                        with torch.no_grad():
                            for i in range(self.depth):
                                src_v = self.prev_v[key_v][i]
                                if src_v.device != self.cores_v[i].G.device:
                                    src_v = src_v.to(self.cores_v[i].G.device)
                                self.cores_v[i].G.copy_(src_v)
                except Exception:
                    pass
                
                # Freeze the copied MPO cores.
                for i in range(self.depth):
                    self.cores_q[i].G.requires_grad = False
                    self.cores_v[i].G.requires_grad = False
                
                # Coefficient trainability follows the configuration.

    def _set_current_beta_trainability(self, core_index: int, core_trainable: bool = True):
        """Apply the coefficient contract without allowing a policy to re-enable fixed B gates."""
        if core_index >= len(self.beta_curr_per_core):
            return
        param = self.beta_curr_per_core[core_index].param
        freeze_now = self.freeze_current_beta or (
            self.freeze_current_beta_t0_only and self.task_id == 0
        )
        invariant_last = self.freeze_last_core_beta and core_index == self.depth - 1
        identity_required = (
            not self.use_bond_modulation
            or self.force_identity_bond_modulation
            or freeze_now
            or invariant_last
        )
        if identity_required:
            with torch.no_grad():
                param.fill_(1.0)
        trainable = (
            bool(core_trainable)
            and self.use_bond_modulation
            and not identity_required
            and self.train_bond_modulation is not False
        )
        param.requires_grad = trainable

    def apply_training_policy(self, policy: str = 'all', k_freeze: int = 0):
        # Apply potential current alpha freezing
        if self.use_task_alpha and self.task_alpha_curr is not None and hasattr(self.task_alpha_curr, 'param'):
            if self.force_identity_task_coefficients:
                with torch.no_grad():
                    self.task_alpha_curr.param.fill_(1.0)
                self.task_alpha_curr.param.requires_grad = False
            elif getattr(self, 'freeze_current_alpha', False):
                self.task_alpha_curr.param.requires_grad = False
                # Optional: Force to 1.0 if we freeze it so it acts as pure base
                # with torch.no_grad():
                #     self.task_alpha_curr.param.fill_(1.0)

        # Task 0: always train all parameters regardless of chosen policy
        if self.task_id == 0:
            for i in range(self.depth):
                self.cores_q[i].G.requires_grad = True
                self.cores_v[i].G.requires_grad = True
                self._set_current_beta_trainability(i, core_trainable=True)
                self.rank_masks_q[i] = None
                self.rank_masks_v[i] = None
            return
        if policy == 'all':
            for i in range(self.depth):
                self.cores_q[i].G.requires_grad = True
                self.cores_v[i].G.requires_grad = True
                self._set_current_beta_trainability(i, core_trainable=True)
                # clear any previous rank masks
                self.rank_masks_q[i] = None
                self.rank_masks_v[i] = None
        elif policy == 'coarse_to_fine':
            # Two schedules: fine-first (default) or coarse-first (when coarse_first=True)
            for i in range(self.depth):
                is_fine = (i in self.fine_indices) if len(self.fine_indices) > 0 else (i >= (self.depth // 2))
                is_coarse = (i in self.coarse_indices) if len(self.coarse_indices) > 0 else (i < (self.depth // 2))
                train_now = (is_coarse if self.coarse_first else is_fine)
                self.cores_q[i].G.requires_grad = train_now
                self.cores_v[i].G.requires_grad = train_now
                self._set_current_beta_trainability(i, core_trainable=train_now)
                self.rank_masks_q[i] = None
                self.rank_masks_v[i] = None
        elif policy == 'rank_partition':
            # Only a tail slice of rank dims is trainable; others are masked out (both forward and grad)
            # k_freeze means how many rank channels to freeze from the head side; active_r = rank - k_freeze
            active_r = max(1, min(self.rank, self.rank - int(k_freeze)))
            for i in range(self.depth):
                self.cores_q[i].G.requires_grad = True
                self.cores_v[i].G.requires_grad = True
                self._set_current_beta_trainability(i, core_trainable=True)
                # Build masks shaped like core tensor (r_left, in_i, out_i, r_right)
                Gq = self.cores_q[i].G
                Gv = self.cores_v[i].G
                rl_q, _, _, rr_q = Gq.shape
                rl_v, _, _, rr_v = Gv.shape
                # determine active indices on rank dims: keep last active_r channels on dims >1
                def build_mask(rl: int, rr: int, like: Tensor) -> Tensor:
                    m = torch.zeros((rl, like.shape[1], like.shape[2], rr), device=like.device, dtype=like.dtype)
                    # active ranges
                    l_keep = rl if rl == 1 else min(rl, active_r)
                    r_keep = rr if rr == 1 else min(rr, active_r)
                    l_start = 0 if rl == 1 else rl - l_keep
                    r_start = 0 if rr == 1 else rr - r_keep
                    m[l_start:rl, :, :, r_start:rr] = 1.0
                    return m
                mq = build_mask(rl_q, rr_q, Gq)
                mv = build_mask(rl_v, rr_v, Gv)
                self.rank_masks_q[i] = mq
                self.rank_masks_v[i] = mv
                # zero out frozen part; gradients will be masked automatically via forward-time multiplication
                with torch.no_grad():
                    Gq.mul_(mq)
                    Gv.mul_(mv)
        elif policy == 'tail_k':
            d = self.depth
            head = max(0, min(k_freeze, d - 1))
            for i in range(d):
                req = i >= head
                self.cores_q[i].G.requires_grad = req
                self.cores_v[i].G.requires_grad = req
                self._set_current_beta_trainability(i, core_trainable=req)
                if not req:
                    with torch.no_grad():
                        self.cores_q[i].G.zero_()
                        self.cores_v[i].G.zero_()
                # clear masks if any
                self.rank_masks_q[i] = None
                self.rank_masks_v[i] = None
        elif policy == 'first_half':
            # Train the first half cores, freeze the latter half
            d = self.depth
            cut = d // 2
            for i in range(d):
                req = i < cut
                self.cores_q[i].G.requires_grad = req
                self.cores_v[i].G.requires_grad = req
                self._set_current_beta_trainability(i, core_trainable=req)
                if not req:
                    with torch.no_grad():
                        self.cores_q[i].G.zero_()
                        self.cores_v[i].G.zero_()
                self.rank_masks_q[i] = None
                self.rank_masks_v[i] = None
        elif policy == 'second_half':
            # Train the latter half cores, freeze the first half
            d = self.depth
            cut = d // 2
            for i in range(d):
                req = i >= cut
                self.cores_q[i].G.requires_grad = req
                self.cores_v[i].G.requires_grad = req
                self._set_current_beta_trainability(i, core_trainable=req)
                if not req:
                    with torch.no_grad():
                        self.cores_q[i].G.zero_()
                        self.cores_v[i].G.zero_()
                self.rank_masks_q[i] = None
                self.rank_masks_v[i] = None
        else:
            raise ValueError('Unknown policy')

    def set_coarse_enabled(self, enabled: bool):
        """Enable/disable coarse cores' training dynamically (for coarse_to_fine)."""
        if self.policy != 'coarse_to_fine':
            return
        for i in range(self.depth):
            if i in self.coarse_indices:
                self.cores_q[i].G.requires_grad = enabled
                self.cores_v[i].G.requires_grad = enabled

    def set_fine_enabled(self, enabled: bool):
        """Enable/disable fine cores' training dynamically (for coarse_first schedule)."""
        if self.policy != 'coarse_to_fine':
            return
        for i in range(self.depth):
            if i in self.fine_indices:
                self.cores_q[i].G.requires_grad = enabled
                self.cores_v[i].G.requires_grad = enabled

    @torch.no_grad()
    def finalize_betas_after_task(self):
        """
        Optionally set current-task betas to Frobenius norm(s) and normalize cores after training.
        Enabled when either freeze_current_beta is True (legacy behavior) or
        finalize_current_beta_after_task is True (new behavior that doesn't freeze during training).
        """
        if getattr(self, 'freeze_current_beta', False):
            return
        if not getattr(self, 'finalize_current_beta_after_task', False):
            return
        eps = 1e-6
        with torch.no_grad():
            for i in range(self.depth):
                if i == self.depth - 1:
                    if i < len(self.beta_curr_per_core):
                        param = getattr(self.beta_curr_per_core[i], 'param', None)
                        if param is not None:
                            self.beta_curr_per_core[i].param.data = torch.ones_like(param)
                    continue
                nq = self.cores_q[i].G.norm(p='fro')
                nv = self.cores_v[i].G.norm(p='fro')
                n = 0.5 * (nq + nv)
                s = float(max(n.item(), eps))
                if i < len(self.beta_curr_per_core):
                    dev = self.beta_curr_per_core[i].param.device
                    size = int(self.beta_curr_per_core[i].param.numel())
                    self.beta_curr_per_core[i].param.data = torch.full((size,), s, device=dev)
                if s != 0.0 and not math.isinf(s) and not math.isnan(s):
                    self.cores_q[i].G.div_(s)
                    self.cores_v[i].G.div_(s)

    def _collect_all_task_cores(self, which: str) -> List[List[Tensor]]:
        tasks = []
        prev = self.prev_q if which == 'q' else self.prev_v
        for k in range(self.task_id):
            key = f"task_{k}_layer_{self.layer_index}_{which}"
            if key in prev:
                dev = self.qkv.weight.device if hasattr(self.qkv, 'weight') else None
                cores_k = [t.detach() for t in prev[key]]
                if dev is not None:
                    cores_k = [t.to(dev) for t in cores_k]
                tasks.append(cores_k)
        curr = [c.G for c in (self.cores_q if which == 'q' else self.cores_v)]
        # Omit historical cores in current-only ablations.
        if getattr(self, '_ignore_prev_cores', False):
            return [curr]
        # Omit current cores in history-only ablations.
        if getattr(self, '_ignore_current_cores', False):
            return tasks
        # apply rank masks to current task cores if present; move mask to same device as core param
        if which == 'q' and any(m is not None for m in self.rank_masks_q):
            new_curr = []
            for i, g in enumerate(curr):
                m = self.rank_masks_q[i]
                if m is not None:
                    if m.device != g.device:
                        m = m.to(g.device)
                        self.rank_masks_q[i] = m
                    new_curr.append(g * m)
                else:
                    new_curr.append(g)
            curr = new_curr
        if which == 'v' and any(m is not None for m in self.rank_masks_v):
            new_curr = []
            for i, g in enumerate(curr):
                m = self.rank_masks_v[i]
                if m is not None:
                    if m.device != g.device:
                        m = m.to(g.device)
                        self.rank_masks_v[i] = m
                    new_curr.append(g * m)
                else:
                    new_curr.append(g)
            curr = new_curr
        tasks.append(curr)
        return tasks

    def _collect_betas_per_core(self) -> List[List[Tensor]]:
        """Return list over tasks, each a list over cores of tensors on device."""
        out: List[List[Tensor]] = []
        dev = self.qkv.weight.device if hasattr(self.qkv, 'weight') else None
        # previous tasks: stored as floats
        for k in range(min(self.task_id, len(self.betas_prev_per_core))):
            beta_list: List[Tensor] = []
            if self.beta_prev_trainable and self.beta_prev_params is not None:
                params_k: nn.ModuleList = self.beta_prev_params[k]  # type: ignore
                for i in range(self.depth):
                    # vector parameter on last-rank
                    beta_list.append(params_k[i].param)
            else:
                # non-trainable: use saved floats as constants (fallback 1.0)
                saved = self.betas_prev_per_core[k] if k < len(self.betas_prev_per_core) else [1.0] * self.depth
                for i in range(self.depth):
                    rr_i = int(self.cores_q[i].G.shape[3])
                    # Force last core beta to constant 1.0 for previous tasks
                    if i == self.depth - 1:
                        beta_list.append(torch.full((rr_i,), 1.0, device=dev))
                        continue
                    if i < len(saved) and isinstance(saved[i], (list, tuple)):
                        vec = list(map(float, saved[i]))
                        # adjust length to rr_i
                        if len(vec) < rr_i:
                            vec = vec + [1.0] * (rr_i - len(vec))
                        elif len(vec) > rr_i:
                            vec = vec[:rr_i]
                        beta_list.append(torch.tensor(vec, device=dev))
                    else:
                        val = float(saved[i]) if i < len(saved) else 1.0
                        beta_list.append(torch.full((rr_i,), val, device=dev))
            out.append(beta_list)
        # Add coefficients only when current cores are included.
        if not getattr(self, '_ignore_current_cores', False):
            cur_list = []
            for i in range(self.depth):
                bcur = self.beta_curr_per_core[i]
                # vector parameter for last-rank
                if isinstance(bcur, ParameterVector):
                    cur_list.append(bcur.param)
                elif isinstance(bcur, ParameterScalar):
                    # backward-compat: expand scalar to vector
                    rr_i = int(self.cores_q[i].G.shape[3])
                    cur_list.append(torch.full((rr_i,), float(bcur.param.detach().cpu()), device=dev))
                else:
                    cur_list.append(torch.full((int(self.cores_q[i].G.shape[3]),), 1.0, device=dev))
            out.append(cur_list)
        return out

    @staticmethod
    def _apply_beta_to_core(G: Tensor, beta_vec: Tensor) -> Tensor:
        """Apply per-core beta on last-rank dim; supports scalar (0-d) or vector (R,)."""
        if beta_vec.dim() == 0:
            return G * beta_vec
        # broadcast on last dimension
        return G * beta_vec.view(1, 1, 1, -1)

    def _task_alpha_value(self, task_idx: int) -> Optional[Tensor]:
        if not self.use_task_alpha:
            return None
        if task_idx < self.task_id:
            if self.task_alpha_prev is not None and task_idx < len(self.task_alpha_prev):
                return self.task_alpha_prev[task_idx].param
            return None
        if task_idx == self.task_id:
            if self.task_alpha_curr is not None:
                return self.task_alpha_curr.param
        return None

    def _scale_core_with_beta(self, G: Tensor, beta_vec: Tensor, task_idx: int) -> Tensor:
        if not self.use_bond_modulation or self.force_identity_bond_modulation:
            return G
        if beta_vec.device != G.device:
            raise RuntimeError(f"beta vector device mismatch: core on {G.device}, beta on {beta_vec.device}")
        return self._apply_beta_to_core(G, beta_vec)

    def _shape_task_direction(self, cores: List[Tensor], task_idx: int, eps: float = 1e-6) -> List[Tensor]:
        shaped = list(cores)
        scale = None
        if self.task_norm_mode == 'factor_product':
            # `shaped` already contains the effective B-modulated cores.  Work
            # in the log domain so a deep MPO does not underflow/overflow while
            # forming the product of Frobenius norms.  Alpha is applied below,
            # after this normalization.
            factor_norms = torch.stack([core.norm(p='fro') for core in shaped])
            tiny = torch.finfo(factor_norms.dtype).tiny
            safe_factor_norms = torch.clamp(factor_norms, min=tiny)
            log_product = torch.log(safe_factor_norms).sum()
            log_product = torch.where(
                torch.any(factor_norms == 0),
                torch.full_like(log_product, -torch.inf),
                log_product,
            )
            log_floor = math.log(self.factor_norm_epsilon)
            log_denom = torch.clamp(log_product, min=log_floor)
            scale = torch.exp(-log_denom)
            shaped[0] = shaped[0] * scale
        elif self.task_norm_rescale:
            dense = mpo_cores_to_dense(shaped)
            norm = dense.norm(p='fro')
            floor = max(self.alpha_norm_floor, eps)
            denom = torch.clamp(norm, min=floor)
            scale = 1.0 / denom
            shaped[0] = shaped[0] * scale
        alpha = self._task_alpha_value(task_idx)
        if alpha is not None:
            alpha_tensor = alpha.view(-1)[0] if alpha.dim() > 0 else alpha
            if alpha_tensor.device != shaped[0].device:
                alpha_tensor = alpha_tensor.to(shaped[0].device)
            alpha_scalar = alpha_tensor
            if shaped:
                shaped[0] = shaped[0] * alpha_scalar
        return shaped

    def _weighted_sum_cores(self, which: str) -> List[Tensor]:
        """
        Build direct-sum (block-diagonal along rank dims) of MPO cores across tasks,
        scaling each task's core by its per-core beta, and optionally gating only
        the current task's interface ranks (last-rank dimension) similar to SD-LoRA
        where A/B are concatenated (B add columns, A add rows).
        """
        tasks = self._collect_all_task_cores(which)
        betas = self._collect_betas_per_core()  # List[tasks][cores]
        T = len(tasks)
        d = self.depth
        merged: List[Tensor] = []
        device = self.qkv.weight.device if hasattr(self.qkv, 'weight') else None
        dtype = None
        # pre-scale per task per core and cache shapes
        scaled: List[List[Tensor]] = []
        rl_list: List[List[int]] = []
        rr_list: List[List[int]] = []
        for k in range(T):
            scaled_k: List[Tensor] = []
            rl_k: List[int] = []
            rr_k: List[int] = []
            for i in range(d):
                G = tasks[k][i]
                b = betas[k][i]
                Gi = self._scale_core_with_beta(G, b, task_idx=k)
                scaled_k.append(Gi)
                rl_k.append(int(Gi.shape[0]))
                rr_k.append(int(Gi.shape[3]))
                if device is None and isinstance(Gi, torch.Tensor):
                    device = Gi.device
                if dtype is None and isinstance(Gi, torch.Tensor):
                    dtype = Gi.dtype
            scaled_k = self._shape_task_direction(scaled_k, task_idx=k)
            scaled.append(scaled_k)
            rl_list.append(rl_k)
            rr_list.append(rr_k)
        # merge by core index i
        for i in range(d):
            in_i = int(scaled[0][i].shape[1])
            out_i = int(scaled[0][i].shape[2])
            if i == 0:
                # concat along r_right
                parts = [scaled[k][i] for k in range(T)]
                merged_i = torch.cat(parts, dim=3)
            elif i == d - 1:
                # concat along r_left
                parts = [scaled[k][i] for k in range(T)]
                merged_i = torch.cat(parts, dim=0)
            else:
                # block-diagonal across (r_left, r_right)
                total_rl = sum(rl_list[k][i] for k in range(T))
                total_rr = sum(rr_list[k][i] for k in range(T))
                merged_i = torch.zeros((total_rl, in_i, out_i, total_rr), device=scaled[0][i].device, dtype=scaled[0][i].dtype)
                l_off = 0
                r_off = 0
                for k in range(T):
                    Gi = scaled[k][i]
                    rl = rl_list[k][i]
                    rr = rr_list[k][i]
                    merged_i[l_off:l_off+rl, :, :, r_off:r_off+rr] = Gi
                    l_off += rl
                    r_off += rr
            merged.append(merged_i)
        if self.rank_gating and len(merged) > 1:
            k_cur = T - 1  # current task appended at the end
            if which == 'q':
                for j in range(len(merged) - 1):
                    gate = self.gates_q[j]
                    mask = self.gate_masks_q[j]
                    if gate is None or mask is None:
                        continue
                    # total rr on this interface and current slice range
                    total_rr = sum(rr_list[k][j] for k in range(T))
                    rr_cur = rr_list[k_cur][j]
                    off_cur = sum(rr_list[k][j] for k in range(T-1))
                    eff_small = torch.sigmoid(gate)
                    if eff_small.device != merged[j].device:
                        eff_small = eff_small.to(merged[j].device)
                        self.gate_masks_q[j] = self.gate_masks_q[j].to(merged[j].device)
                    eff_small = eff_small * self.gate_masks_q[j]
                    eff_full = torch.ones((total_rr,), device=merged[j].device, dtype=eff_small.dtype)
                    eff_full[off_cur:off_cur+rr_cur] = eff_small
                    merged[j] = merged[j] * eff_full.view(1, 1, 1, -1)
            else:
                for j in range(len(merged) - 1):
                    gate = self.gates_v[j]
                    mask = self.gate_masks_v[j]
                    if gate is None or mask is None:
                        continue
                    total_rr = sum(rr_list[k][j] for k in range(T))
                    rr_cur = rr_list[k_cur][j]
                    off_cur = sum(rr_list[k][j] for k in range(T-1))
                    eff_small = torch.sigmoid(gate)
                    if eff_small.device != merged[j].device:
                        eff_small = eff_small.to(merged[j].device)
                        self.gate_masks_v[j] = self.gate_masks_v[j].to(merged[j].device)
                    eff_small = eff_small * self.gate_masks_v[j]
                    eff_full = torch.ones((total_rr,), device=merged[j].device, dtype=eff_small.dtype)
                    eff_full[off_cur:off_cur+rr_cur] = eff_small
                    merged[j] = merged[j] * eff_full.view(1, 1, 1, -1)
        return merged

    def _delta_dense(self, which: str) -> Tensor:
        # Use cached dense prev sum when available; only densify current task
        d = self.depth
        dev = self.qkv.weight.device if hasattr(self.qkv, 'weight') else None
        if which == 'q' and self._prev_dense_q is not None:
            if getattr(self, '_ignore_current_cores', False):
                return self._prev_dense_q.clone()
            W_total = self._prev_dense_q.clone()
            betas = self._collect_betas_per_core()
            tasks = self._collect_all_task_cores(which)
            k_cur = len(tasks) - 1
            cores_k = []
            for i in range(d):
                G = tasks[k_cur][i]
                b = betas[k_cur][i]
                Gi = self._scale_core_with_beta(G, b, task_idx=k_cur)
                cores_k.append(Gi)
            cores_k = self._shape_task_direction(cores_k, task_idx=k_cur)
            if self.rank_gating and d > 1:
                for j in range(d - 1):
                    gate = self.gates_q[j]
                    mask = self.gate_masks_q[j]
                    if gate is None or mask is None:
                        continue
                    eff = torch.sigmoid(gate)
                    if eff.device != cores_k[j].device:
                        eff = eff.to(cores_k[j].device)
                        self.gate_masks_q[j] = self.gate_masks_q[j].to(cores_k[j].device)
                    eff = eff * self.gate_masks_q[j]
                    cores_k[j] = cores_k[j] * eff.view(1, 1, 1, -1)
            Wk = mpo_cores_to_dense(cores_k)
            if self.current_task_boost != 1.0:
                Wk = Wk * self.current_task_boost
            if W_total.device != Wk.device:
                W_total = W_total.to(Wk.device)
            return W_total + Wk
        if which == 'v' and self._prev_dense_v is not None:
            if getattr(self, '_ignore_current_cores', False):
                return self._prev_dense_v.clone()
            W_total = self._prev_dense_v.clone()
            betas = self._collect_betas_per_core()
            tasks = self._collect_all_task_cores(which)
            k_cur = len(tasks) - 1
            cores_k = []
            for i in range(d):
                G = tasks[k_cur][i]
                b = betas[k_cur][i]
                Gi = self._scale_core_with_beta(G, b, task_idx=k_cur)
                cores_k.append(Gi)
            cores_k = self._shape_task_direction(cores_k, task_idx=k_cur)
            if self.rank_gating and d > 1:
                for j in range(d - 1):
                    gate = self.gates_v[j]
                    mask = self.gate_masks_v[j]
                    if gate is None or mask is None:
                        continue
                    eff = torch.sigmoid(gate)
                    if eff.device != cores_k[j].device:
                        eff = eff.to(cores_k[j].device)
                        self.gate_masks_v[j] = self.gate_masks_v[j].to(cores_k[j].device)
                    eff = eff * self.gate_masks_v[j]
                    cores_k[j] = cores_k[j] * eff.view(1, 1, 1, -1)
            Wk = mpo_cores_to_dense(cores_k)
            if self.current_task_boost != 1.0:
                Wk = Wk * self.current_task_boost
            if W_total.device != Wk.device:
                W_total = W_total.to(Wk.device)
            return W_total + Wk
        # Fallback: densify each task and sum (applies gating only to current)
        tasks = self._collect_all_task_cores(which)
        betas = self._collect_betas_per_core()
        T = len(tasks)
        W_total = None
        for k in range(T):
            cores_k = []
            for i in range(d):
                G = tasks[k][i]
                b = betas[k][i]
                Gi = self._scale_core_with_beta(G, b, task_idx=k)
                cores_k.append(Gi)
            cores_k = self._shape_task_direction(cores_k, task_idx=k)
            if self.rank_gating and d > 1 and k == T - 1:
                for j in range(d - 1):
                    gate = self.gates_q[j] if which == 'q' else self.gates_v[j]
                    mask = self.gate_masks_q[j] if which == 'q' else self.gate_masks_v[j]
                    if gate is None or mask is None:
                        continue
                    eff = torch.sigmoid(gate)
                    if eff.device != cores_k[j].device:
                        eff = eff.to(cores_k[j].device)
                        if which == 'q':
                            self.gate_masks_q[j] = self.gate_masks_q[j].to(cores_k[j].device)
                            mask = self.gate_masks_q[j]
                        else:
                            self.gate_masks_v[j] = self.gate_masks_v[j].to(cores_k[j].device)
                            mask = self.gate_masks_v[j]
                    eff = eff * mask
                    cores_k[j] = cores_k[j] * eff.view(1, 1, 1, -1)
            Wk = mpo_cores_to_dense(cores_k)
            if self.rank_gating and d > 1 and k == T - 1 and self.current_task_boost != 1.0:
                Wk = Wk * self.current_task_boost
            W_total = Wk if W_total is None else (W_total + Wk)
        return W_total if W_total is not None else torch.zeros((self.embed_dim, self.embed_dim), device=dev)

    def _total_normalized_delta(self, W: Tensor) -> Tensor:
        if self.total_norm_rescale:
            # Frobenius norm rescale to stabilize magnitude similar to SD-LoRA
            norm = W.norm(p='fro')
            floor = self.global_norm_epsilon
            denom = torch.clamp(norm, min=floor)
            W = W * (self.alpha / denom)
            # Enforce the theoretical <= tau bound despite float32 reduction
            # rounding on large dense adapters (a few ulps can otherwise be
            # reported above alpha even though the analytic formula is exact).
            target = torch.nextafter(
                torch.as_tensor(self.alpha, device=W.device, dtype=W.dtype),
                torch.zeros((), device=W.device, dtype=W.dtype),
            )
            for _ in range(3):
                observed = torch.clamp(W.norm(p='fro'), min=floor)
                W = W * torch.clamp(target / observed, max=1.0)
        return W

    def _apply_mpo_delta(self, x: Tensor, which: str) -> Tensor:
        W = self._total_normalized_delta(self._delta_dense(which))
        return torch.einsum('bnc,oc->bno', x, W)

    def forward(self, x: Tensor) -> Tensor:
        qkv = self.qkv(x)
        C = self.embed_dim
        new_q = self._apply_mpo_delta(x, 'q')
        new_v = self._apply_mpo_delta(x, 'v')
        qkv[:, :, :C] += new_q
        qkv[:, :, -C:] += new_v
        return qkv

    # ===== Regularization & Pruning helpers =====
    def reg_loss(self) -> Tensor:
        loss = torch.tensor(0.0, device=self.qkv.weight.device)
        # Anchor each historical beta vector to its reference.
        if (
            self.use_bond_modulation
            and not self.force_identity_bond_modulation
            and self.use_coefficient_anchoring
            and self.beta_prev_trainable
            and self.beta_prev_params is not None
            and self.beta_prev_ref is not None
            and self.beta_prev_lambda > 0
        ):
            for k in range(len(self.beta_prev_params)):
                for i in range(self.depth):
                    # References may be stored as scalars or vectors.
                    param_tensor: Tensor = self.beta_prev_params[k][i].param
                    ref_val = self.beta_prev_ref[k][i]
                    if isinstance(ref_val, (float, int)):
                        ref_tensor = torch.full_like(param_tensor, float(ref_val))
                    elif isinstance(ref_val, (list, tuple)):
                        ref_tensor = torch.tensor(ref_val, device=param_tensor.device, dtype=param_tensor.dtype)
                        if ref_tensor.shape != param_tensor.shape:
                            ref_tensor = ref_tensor.expand_as(param_tensor)
                    elif isinstance(ref_val, torch.Tensor):
                        ref_tensor = ref_val.to(param_tensor.device, dtype=param_tensor.dtype)
                        if ref_tensor.shape != param_tensor.shape:
                            ref_tensor = ref_tensor.expand_as(param_tensor)
                    else:
                        ref_tensor = torch.full_like(param_tensor, 1.0)
                    loss = loss + self.beta_prev_lambda * torch.sum((param_tensor - ref_tensor) ** 2)
        # gate L1
        if self.rank_gating and self.gate_reg > 0:
            for gate, mask in zip(self.gates_q, self.gate_masks_q):
                if gate is None or mask is None:
                    continue
                eff = torch.sigmoid(gate) * mask.to(gate.device)
                loss = loss + self.gate_reg * eff.abs().sum()
            for gate, mask in zip(self.gates_v, self.gate_masks_v):
                if gate is None or mask is None:
                    continue
                eff = torch.sigmoid(gate) * mask.to(gate.device)
                loss = loss + self.gate_reg * eff.abs().sum()
        return loss

    @torch.no_grad()
    def prune_to_budget(self):
        if not self.rank_gating or self.global_rank_budget is None or self.depth <= 1:
            return
        budget = int(self.global_rank_budget)
        # For each interface, keep top-K by effective gate value
        for j in range(self.depth - 1):
            if self.gates_q[j] is not None and self.gate_masks_q[j] is not None:
                eff = torch.sigmoid(self.gates_q[j]).detach().abs()
                k = min(budget, eff.numel())
                if k < eff.numel():
                    thresh = torch.topk(eff, k).values.min()
                    mask = (eff >= thresh).float()
                    self.gate_masks_q[j] = mask.to(self.gates_q[j].device)
            if self.gates_v[j] is not None and self.gate_masks_v[j] is not None:
                eff = torch.sigmoid(self.gates_v[j]).detach().abs()
                k = min(budget, eff.numel())
                if k < eff.numel():
                    thresh = torch.topk(eff, k).values.min()
                    mask = (eff >= thresh).float()
                    self.gate_masks_v[j] = mask.to(self.gates_v[j].device)



class H_MPO_ViT_timm(nn.Module):
    def __init__(
        self,
        vit_model: timm_ViT,
        mpo_rank: int = 4,
        mpo_depth: int = 3,
        dims: Optional[List[int]] = None,
        increment: int = 10,
        filepath: str = './',
        num_classes: int = 0,
        cur_task_index: Optional[int] = None,
        eval: bool = False,
        policy: str = 'all',
        k_freeze: int = 0,
        use_implicit: bool = False,
        task_norm_rescale: bool = False,
        total_norm_rescale: bool = False,
        norm_rescale: Optional[bool] = None,
        alpha: float = 1.0,
        global_norm_epsilon: Optional[float] = None,
        coarse_cores: Optional[List[int]] = None,
        fine_cores: Optional[List[int]] = None,
        beta_prev_trainable: bool = False,
        beta_prev_lambda: float = 0.0,
        beta_prev_lr_scale: float = 0.1,
        beta_curr_lr_scale: Optional[float] = None,
        beta_anchor_reference: str = 'previous_stage',
        rank_gating: bool = False,
        gate_reg: float = 0.0,
        global_rank_budget: Optional[int] = None,
        coarse_first: bool = False,
        current_task_boost: float = 1.0,
        alpha_norm_floor: float = 0.0,
        beta_use_norm: bool = False,
        zero_last_core_init: bool = False,
        zero_last_core_init_t0_only: bool = False,
        init_last_core_from_prev: bool = False,
        freeze_current_beta: bool = False,
        freeze_current_beta_t0_only: bool = False,
        freeze_last_core_beta: bool = True,
        freeze_current_alpha: bool = False,
        finalize_current_beta_after_task: bool = False,
        # Task-level alpha (global per task) similar to SD-LoRA
        task_alpha: bool = False,
        task_alpha_init: float = 0.8,
        task_alpha_init_t0: Optional[float] = None,
        task_alpha_prev_trainable: bool = True,
        task_alpha_prev_lr_scale: float = 1.0,
        task_alpha_prev_lambda: float = 0.0,
        task_alpha_curr_lambda: float = 0.0,
        reset_prev_coeff_each_task: bool = False,
        reset_prev_coeff_value: float = 0.8,
        # Shared controls; None preserves per-component defaults.
        use_task_coefficients: Optional[bool] = None,
        train_task_coefficients: Optional[bool] = None,
        use_bond_modulation: Optional[bool] = None,
        train_bond_modulation: Optional[bool] = None,
        use_coefficient_anchoring: Optional[bool] = None,
        # Task-0 ablations for subsequent tasks.
        after_t0_mode: str = 'normal',
        task_norm_mode: Optional[str] = None,
        factor_norm_epsilon: float = 1e-12,
    ):
        super().__init__()
        self.base_vit = vit_model
        self.rank = mpo_rank
        self.depth = mpo_depth
        self.dims = dims
        self.increment = increment
        self.save_dir = filepath
        self.eval_mode = eval
        self.policy = policy
        self.k_freeze = k_freeze
        self.use_implicit = use_implicit
        self.task_norm_rescale = bool(task_norm_rescale)
        self.total_norm_rescale = bool(total_norm_rescale)
        if norm_rescale is not None:
            legacy_flag = bool(norm_rescale)
            if not self.task_norm_rescale:
                self.task_norm_rescale = legacy_flag
            if not self.total_norm_rescale:
                self.total_norm_rescale = legacy_flag
        self.task_norm_mode = _resolve_task_norm_mode(
            task_norm_mode, self.task_norm_rescale
        )
        self.task_norm_rescale = self.task_norm_mode == 'dense'
        self._factor_norm_epsilon = _validate_factor_norm_epsilon(
            factor_norm_epsilon
        )
        self.norm_rescale = (
            bool(norm_rescale)
            if norm_rescale is not None
            else (self.task_norm_mode != 'off' and self.total_norm_rescale)
        )
        self.alpha = float(alpha)
        self._global_norm_epsilon = (
            None if global_norm_epsilon is None else float(global_norm_epsilon)
        )
        self._alpha_norm_floor = float(alpha_norm_floor)
        self._beta_use_norm = bool(beta_use_norm)
        self._zero_last_core_init = bool(zero_last_core_init)
        self._zero_last_core_init_t0_only = bool(zero_last_core_init_t0_only)
        self._init_last_core_from_prev = bool(init_last_core_from_prev)
        self._coarse_cores = list(coarse_cores or [])
        self._fine_cores = list(fine_cores or [])
        self._beta_prev_trainable = bool(beta_prev_trainable)
        self._beta_prev_lambda = float(beta_prev_lambda)
        self._beta_prev_lr_scale = float(beta_prev_lr_scale)
        # Current B uses the historical LR scale unless specified separately.
        self._beta_curr_lr_scale = (
            self._beta_prev_lr_scale
            if beta_curr_lr_scale is None
            else float(beta_curr_lr_scale)
        )
        if self._beta_prev_lr_scale < 0.0 or self._beta_curr_lr_scale < 0.0:
            raise ValueError("B learning-rate scales must be non-negative")
        self._beta_anchor_reference = str(beta_anchor_reference).strip().lower()
        if self._beta_anchor_reference not in {'task_birth', 'previous_stage'}:
            raise ValueError(
                "beta_anchor_reference must be 'task_birth' or 'previous_stage', "
                f"got {beta_anchor_reference!r}"
            )
        self._rank_gating = bool(rank_gating)
        self._gate_reg = float(gate_reg)
        self._global_rank_budget = None if global_rank_budget is None else int(global_rank_budget)
        self._coarse_first = bool(coarse_first)
        self._current_task_boost = float(current_task_boost)
        self._freeze_current_beta = bool(freeze_current_beta)
        self._freeze_current_beta_t0_only = bool(freeze_current_beta_t0_only)
        self._freeze_last_core_beta = bool(freeze_last_core_beta)
        self._freeze_current_alpha = bool(freeze_current_alpha)
        self._finalize_current_beta_after_task = bool(finalize_current_beta_after_task)
        # task-level alpha config
        self._use_task_alpha = (
            bool(task_alpha) if use_task_coefficients is None else bool(use_task_coefficients)
        )
        self._train_task_coefficients = (
            None if train_task_coefficients is None else bool(train_task_coefficients)
        )
        self._use_bond_modulation = (
            True if use_bond_modulation is None else bool(use_bond_modulation)
        )
        self._train_bond_modulation = (
            None if train_bond_modulation is None else bool(train_bond_modulation)
        )
        self._use_coefficient_anchoring = (
            True if use_coefficient_anchoring is None else bool(use_coefficient_anchoring)
        )
        if not self._use_task_alpha and self._train_task_coefficients is True:
            raise ValueError("train_task_coefficients=True requires use_task_coefficients=True")
        if not self._use_bond_modulation and self._train_bond_modulation is True:
            raise ValueError("train_bond_modulation=True requires use_bond_modulation=True")
        self._force_identity_task_coefficients = (
            self._use_task_alpha and self._train_task_coefficients is False
        )
        self._force_identity_bond_modulation = (
            not self._use_bond_modulation or self._train_bond_modulation is False
        )
        if self._train_task_coefficients is not None:
            self._freeze_current_alpha = not self._train_task_coefficients
            task_alpha_prev_trainable = self._train_task_coefficients
        if self._train_bond_modulation is not None:
            self._freeze_current_beta = not self._train_bond_modulation
            self._freeze_current_beta_t0_only = False
            self._beta_prev_trainable = self._train_bond_modulation
        if not self._use_bond_modulation:
            self._freeze_current_beta = True
            self._freeze_current_beta_t0_only = False
            self._beta_prev_trainable = False
        if not self._use_coefficient_anchoring:
            self._beta_prev_lambda = 0.0
            task_alpha_prev_lambda = 0.0
            task_alpha_curr_lambda = 0.0
        self._task_alpha_init = float(task_alpha_init)
        self._task_alpha_init_t0 = (None if task_alpha_init_t0 is None else float(task_alpha_init_t0))
        self._task_alpha_prev_trainable = bool(task_alpha_prev_trainable)
        self._task_alpha_prev_lr_scale = float(task_alpha_prev_lr_scale)
        self._task_alpha_prev_lambda = float(task_alpha_prev_lambda)
        self._task_alpha_curr_lambda = float(task_alpha_curr_lambda)
        self._reset_prev_coeff_each_task = bool(reset_prev_coeff_each_task)
        self._reset_prev_coeff_value = float(reset_prev_coeff_value)
        self._task_alpha_prev_ref: List[float] = []
        self._task_alpha_curr_ref: Optional[float] = None
        self._beta_birth_provenance: Dict[int, Dict[str, object]] = {}
        self._after_t0_mode = str(after_t0_mode).lower()

        self.task_id = 0 if cur_task_index is None else int(cur_task_index)
        for p in self.base_vit.parameters():
            p.requires_grad = False

        self.saved_q: Dict[str, List[Tensor]] = {}
        self.saved_v: Dict[str, List[Tensor]] = {}
        # Load saved cores for previous tasks
        if self.task_id > 0:
            for k in range(self.task_id):
                q_path = os.path.join(self.save_dir, f'NoTA_q_task_{k}.pt')
                v_path = os.path.join(self.save_dir, f'NoTA_v_task_{k}.pt')
                if os.path.exists(q_path):
                    self.saved_q.update(_safe_torch_load(q_path))
                if os.path.exists(v_path):
                    self.saved_v.update(_safe_torch_load(v_path))
        # Prepare per-layer betas file paths for previous tasks
        self._betas_prev_files: Dict[int, Dict[str, str]] = {
            k: {
                'modern': os.path.join(self.save_dir, f'NoTA_beta_task_{k}.pt'),
                'legacy': os.path.join(self.save_dir, f'NoTA_beta_{k}.pt'),
                'birth': os.path.join(self.save_dir, f'NoTA_beta_birth_task_{k}.pt'),
                'coeff_json': os.path.join(self.save_dir, f'NoTA_coeffs_task_{k}.json'),
            } for k in range(self.task_id)
        }

        self.embed_dim = self.base_vit.blocks[0].attn.qkv.in_features
        # Build per-task alpha scalars (shared across layers) mimicking SD-LoRA (init 0.8)
        self.task_alpha_prev = None
        self.task_alpha_curr = None
        if self._use_task_alpha:
            prev_list: List[ParameterScalar] = []
            for k in range(self.task_id):
                # use t0-specific init for k==0 if provided, otherwise default
                init_val = (self._task_alpha_init if k > 0 else (self._task_alpha_init_t0 if self._task_alpha_init_t0 is not None else self._task_alpha_init))
                if self._force_identity_task_coefficients:
                    init_val = 1.0
                elif self._reset_prev_coeff_each_task and self.task_id > 0:
                    init_val = self._reset_prev_coeff_value
                else:
                    # try to load saved alpha if exists
                    apath = os.path.join(self.save_dir, f'NoTA_taskalpha_task_{k}.pt')
                    if os.path.exists(apath):
                        try:
                            init_val = float(_safe_torch_load(apath, allow_non_tensor=True))
                        except Exception:
                            init_val = (self._task_alpha_init if k > 0 else (self._task_alpha_init_t0 if self._task_alpha_init_t0 is not None else self._task_alpha_init))
                prev_list.append(ParameterScalar(init_val))
                self._task_alpha_prev_ref.append(float(init_val))
            self.task_alpha_prev = nn.ModuleList(prev_list)
            # current task alpha uses t0-specific init when task_id==0
            curr_init = (self._task_alpha_init if self.task_id > 0 else (self._task_alpha_init_t0 if self._task_alpha_init_t0 is not None else self._task_alpha_init))
            if self._force_identity_task_coefficients:
                curr_init = 1.0
            self.task_alpha_curr = ParameterScalar(curr_init)
            self._task_alpha_curr_ref = float(curr_init)

        # load previous gates/masks if any (from last task)
        self._gates_prev = None
        if self.task_id > 0:
            gpath = os.path.join(self.save_dir, f'NoTA_gates_task_{self.task_id - 1}.pt')
            if os.path.exists(gpath):
                try:
                    self._gates_prev = _safe_torch_load(gpath, allow_non_tensor=True)
                except Exception:
                    self._gates_prev = None

        self.lora_layer = list(range(len(self.base_vit.blocks)))
        for t_layer_i, blk in enumerate(self.base_vit.blocks):
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            # build per-layer betas_prev (list over tasks -> list over cores, each core accepts float or list[float])
            betas_prev_per_layer: List[List] = []
            betas_prev_ref_per_layer: List[List] = []
            for k in range(self.task_id):
                # If freezing all betas and not training previous betas, force identity betas
                if self._freeze_current_beta and not self._beta_prev_trainable:
                    betas_prev_per_layer.append([1.0 for _ in range(self.depth)])
                    continue
                if self._reset_prev_coeff_each_task and self.task_id > 0:
                    reset_val = self._reset_prev_coeff_value
                    vals_for_layer = [reset_val for _ in range(self.depth)]
                else:
                    vals_for_layer = None
                if vals_for_layer is None:
                    modern = self._betas_prev_files[k]['modern']
                    legacy = self._betas_prev_files[k]['legacy']
                    if os.path.exists(modern):
                        beta_dict = _safe_torch_load(modern, allow_non_tensor=True)
                        # keys may be int or str; support both
                        if isinstance(beta_dict, dict):
                            if t_layer_i in beta_dict:
                                # allow either list of floats (per-core scalar) or list of list (per-core vector), keep as-is
                                raw = beta_dict[t_layer_i]
                                vals_for_layer = raw
                            elif f"layer_{t_layer_i}" in beta_dict:
                                raw = beta_dict[f"layer_{t_layer_i}"]
                                vals_for_layer = raw
                    if vals_for_layer is None:
                        # fallback: legacy single scalar replicated per core
                        if os.path.exists(legacy):
                            val = float(_safe_torch_load(legacy, allow_non_tensor=True))
                        else:
                            val = 1.0
                        vals_for_layer = [val for _ in range(self.depth)]
                if not isinstance(vals_for_layer, list):
                    vals_for_layer = list(vals_for_layer) if isinstance(vals_for_layer, (tuple, list)) else [vals_for_layer for _ in range(self.depth)]
                coerced_vals = [_coerce_beta_entry(entry) for entry in vals_for_layer]
                if len(coerced_vals) < self.depth:
                    coerced_vals += [1.0] * (self.depth - len(coerced_vals))
                elif len(coerced_vals) > self.depth:
                    coerced_vals = coerced_vals[:self.depth]
                last_idx = self.depth - 1
                last_entry = coerced_vals[last_idx]
                if isinstance(last_entry, list):
                    coerced_vals[last_idx] = [1.0] * (len(last_entry) if len(last_entry) > 0 else 1)
                else:
                    coerced_vals[last_idx] = 1.0
                betas_prev_per_layer.append(coerced_vals)

                # Historical B parameters resume from the latest mutable values
                # above, but anchoring can target the immutable value captured
                # when task k first completed.  Legacy checkpoints without a
                # birth file fall back to the per-task coefficient JSON, whose B
                # payload was written only for the task when it was current.
                ref_vals_for_layer = None
                if self._beta_anchor_reference == 'task_birth':
                    birth_path = self._betas_prev_files[k]['birth']
                    if os.path.exists(birth_path):
                        birth_obj = _safe_torch_load(birth_path, allow_non_tensor=True)
                        birth_dict = birth_obj
                        if isinstance(birth_obj, dict) and 'betas' in birth_obj:
                            if birth_obj.get('kind') != 'NoTA_beta_birth':
                                raise ValueError(
                                    f"Invalid task-birth B checkpoint kind in {birth_path}"
                                )
                            if int(birth_obj.get('task_id', -1)) != int(k):
                                raise ValueError(
                                    f"Task-birth B checkpoint id mismatch in {birth_path}"
                                )
                            birth_dict = birth_obj.get('betas')
                            self._beta_birth_provenance[k] = {
                                'source': str(birth_obj.get('source', 'native_task_completion')),
                                'exact_birth': bool(birth_obj.get('exact_birth', True)),
                            }
                        if isinstance(birth_dict, dict):
                            ref_vals_for_layer = birth_dict.get(
                                t_layer_i, birth_dict.get(f"layer_{t_layer_i}")
                            )
                    if ref_vals_for_layer is None:
                        coeff_path = self._betas_prev_files[k]['coeff_json']
                        if os.path.exists(coeff_path):
                            try:
                                with open(coeff_path, 'r') as handle:
                                    coeff_obj = json.load(handle)
                                coeff_betas = (
                                    coeff_obj.get('betas', {})
                                    if isinstance(coeff_obj, dict)
                                    else {}
                                )
                                if isinstance(coeff_betas, dict):
                                    ref_vals_for_layer = coeff_betas.get(
                                        str(t_layer_i), coeff_betas.get(t_layer_i)
                                    )
                                    if ref_vals_for_layer is not None:
                                        self._beta_birth_provenance[k] = {
                                            'source': 'legacy_coeffs_json',
                                            'exact_birth': True,
                                        }
                            except Exception as exc:
                                logging.warning(
                                    "Failed to load legacy task-birth B reference "
                                    f"for task {k} layer {t_layer_i}: {exc}"
                                )
                if ref_vals_for_layer is None:
                    ref_vals_for_layer = coerced_vals
                    if self._beta_anchor_reference == 'task_birth':
                        self._beta_birth_provenance[k] = {
                            'source': 'legacy_live_fallback',
                            'exact_birth': False,
                        }
                        logging.warning(
                            "Task-birth B reference is unavailable for task %s layer %s; "
                            "falling back to the latest historical B value.",
                            k,
                            t_layer_i,
                        )
                if not isinstance(ref_vals_for_layer, list):
                    ref_vals_for_layer = (
                        list(ref_vals_for_layer)
                        if isinstance(ref_vals_for_layer, tuple)
                        else [ref_vals_for_layer for _ in range(self.depth)]
                    )
                coerced_refs = [_coerce_beta_entry(entry) for entry in ref_vals_for_layer]
                if len(coerced_refs) < self.depth:
                    coerced_refs += [1.0] * (self.depth - len(coerced_refs))
                elif len(coerced_refs) > self.depth:
                    coerced_refs = coerced_refs[:self.depth]
                ref_last = coerced_refs[last_idx]
                if isinstance(ref_last, list):
                    coerced_refs[last_idx] = [1.0] * (len(ref_last) if len(ref_last) > 0 else 1)
                else:
                    coerced_refs[last_idx] = 1.0
                betas_prev_ref_per_layer.append(coerced_refs)

            # current task betas per core (trainable for first depth-1 cores; last core fixed 1.0 to avoid redundant scalar)
            beta_curr_list: List[ParameterVector | Tensor] = []
            for i in range(self.depth):
                if i < self.depth - 1:
                    beta_curr_list.append(ParameterVector(self.rank, 1.0))
                else:
                    # Use a ParameterVector of size 1 but freeze it so ModuleList accepts it while remaining constant
                    pv_last = ParameterVector(1, 1.0)
                    with torch.no_grad():
                        pv_last.param.fill_(1.0)
                    pv_last.param.requires_grad = False
                    beta_curr_list.append(pv_last)
            wrap = _NoTA_qkv_timm(
                qkv=w_qkv_linear,
                embed_dim=self.embed_dim,
                mpo_rank=self.rank,
                mpo_depth=self.depth,
                dims=self.dims or default_tensor_factorization(self.embed_dim, self.depth),
                task_id=self.task_id,
                saved_q=self.saved_q,
                saved_v=self.saved_v,
                betas_prev=betas_prev_per_layer,
                betas_prev_ref=betas_prev_ref_per_layer,
                beta_curr=beta_curr_list,
                layer_index=t_layer_i,
                policy=self.policy,
                k_freeze=self.k_freeze,
                eval_mode=self.eval_mode,
                use_implicit=self.use_implicit,
                task_norm_rescale=self.task_norm_rescale,
                total_norm_rescale=self.total_norm_rescale,
                alpha=self.alpha,
                alpha_norm_floor=self._alpha_norm_floor,
                global_norm_epsilon=self._global_norm_epsilon,
                coarse_cores=self._coarse_cores,
                fine_cores=self._fine_cores,
                beta_prev_trainable=self._beta_prev_trainable,
                beta_prev_lambda=self._beta_prev_lambda,
                rank_gating=self._rank_gating,
                gate_reg=self._gate_reg,
                global_rank_budget=self._global_rank_budget,
                coarse_first=self._coarse_first,
                current_task_boost=self._current_task_boost,
                zero_last_core_init=self._zero_last_core_init,
                zero_last_core_init_t0_only=self._zero_last_core_init_t0_only,
                freeze_current_beta=self._freeze_current_beta,
                freeze_current_beta_t0_only=self._freeze_current_beta_t0_only,
                freeze_current_alpha=self._freeze_current_alpha,
                freeze_last_core_beta=self._freeze_last_core_beta,
                finalize_current_beta_after_task=self._finalize_current_beta_after_task,
                # task alpha wiring
                use_task_alpha=self._use_task_alpha,
                task_alpha_prev=self.task_alpha_prev,
                task_alpha_curr=self.task_alpha_curr,
                task_alpha_prev_trainable=self._task_alpha_prev_trainable,
                use_bond_modulation=self._use_bond_modulation,
                train_bond_modulation=self._train_bond_modulation,
                force_identity_bond_modulation=self._force_identity_bond_modulation,
                train_task_coefficients=self._train_task_coefficients,
                force_identity_task_coefficients=self._force_identity_task_coefficients,
                use_coefficient_anchoring=self._use_coefficient_anchoring,
                after_t0_mode=self._after_t0_mode,
                task_norm_mode=self.task_norm_mode,
                factor_norm_epsilon=self._factor_norm_epsilon,
            )
            # load previous gates if present
            if self._gates_prev is not None and isinstance(self._gates_prev, dict):
                layer_state = self._gates_prev.get(t_layer_i, None) or self._gates_prev.get(f"layer_{t_layer_i}", None)
                if layer_state is not None:
                    # q
                    q_list = layer_state.get('q', [])
                    for j, item in enumerate(q_list):
                        try:
                            if wrap.gates_q[j] is not None and 'gate' in item:
                                wrap.gates_q[j].data = item['gate'].to(wrap.gates_q[j].device)
                            if wrap.gate_masks_q[j] is not None and 'mask' in item:
                                wrap.gate_masks_q[j] = item['mask'].to(wrap.gate_masks_q[j].device)
                        except Exception:
                            pass
                    # v
                    v_list = layer_state.get('v', [])
                    for j, item in enumerate(v_list):
                        try:
                            if wrap.gates_v[j] is not None and 'gate' in item:
                                wrap.gates_v[j].data = item['gate'].to(wrap.gates_v[j].device)
                            if wrap.gate_masks_v[j] is not None and 'mask' in item:
                                wrap.gate_masks_v[j] = item['mask'].to(wrap.gate_masks_v[j].device)
                        except Exception:
                            pass
            blk.attn.qkv = wrap

        if not self.eval_mode:
            self.base_vit.head = torch.nn.Identity()
        self.out_dim = self.embed_dim

    def forward(self, x: Tensor, eval: bool = False) -> Tensor:
        return self.base_vit(x)

    def set_training_policy(self, policy: str = 'all', k_freeze: int = 0):
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                blk.attn.qkv.apply_training_policy(policy, k_freeze)

    def save_NoTA_parameters(self, filename: str, task_id: int, full_output: bool = False):
        os.makedirs(filename, exist_ok=True)
        # Before saving, recompute current-task betas as inverse Frobenius if beta scheduling was used
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                try:
                    blk.attn.qkv.finalize_betas_after_task()
                except Exception:
                    pass
        q_dict: Dict[str, List[Tensor]] = {}
        v_dict: Dict[str, List[Tensor]] = {}
        betas_per_layer: Dict[int, List[List[float]]] = {}
        historical_betas: Dict[int, Dict[int, List[List[float]]]] = {
            k: {} for k in range(int(task_id))
        }
        historical_birth_betas: Dict[int, Dict[int, List[List[float]]]] = {
            k: {} for k in range(int(task_id))
        }
        gates_per_layer: Dict[int, Dict[str, List[Dict[str, Tensor]]]] = {}
        # capture task-level alpha if enabled
        alpha_val: Optional[float] = None
        try:
            if getattr(self, '_use_task_alpha', False) and self.task_alpha_curr is not None:
                alpha_val = float(self.task_alpha_curr.param.detach().cpu())
        except Exception:
            alpha_val = None
        for idx, blk in enumerate(self.base_vit.blocks):
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrapper: _NoTA_qkv_timm = blk.attn.qkv
            q_key = f"task_{task_id}_layer_{idx}_q"
            v_key = f"task_{task_id}_layer_{idx}_v"
            q_dict[q_key] = [c.G.detach().cpu() for c in wrapper.cores_q]
            v_dict[v_key] = [c.G.detach().cpu() for c in wrapper.cores_v]
            # collect per-core beta vectors for this layer (list of floats per core)
            per_core_vecs: List[List[float]] = []
            for b in wrapper.beta_curr_per_core:
                try:
                    if getattr(wrapper, 'freeze_current_beta', False):
                        v_tensor = torch.ones_like(b.param.detach()).cpu() if hasattr(b, 'param') else torch.ones(1)
                    elif hasattr(b, 'param'):
                        v_tensor = b.param.detach().cpu()
                    else:  # fixed tensor (e.g., last core constant 1)
                        v_tensor = torch.as_tensor(b).detach().cpu()
                    v = v_tensor.view(-1).tolist()
                except Exception:
                    v = []
                if getattr(wrapper, 'freeze_current_beta', False):
                    if len(v) == 0:
                        v = [1.0]
                    else:
                        v = [1.0] * len(v)
                per_core_vecs.append([float(x) for x in v])
            if len(per_core_vecs) >= wrapper.depth and wrapper.depth > 0:
                last = per_core_vecs[-1]
                n_elem = len(last) if len(last) > 0 else 1
                per_core_vecs[-1] = [1.0] * n_elem
            betas_per_layer[idx] = per_core_vecs
            # Previous B gates remain trainable in full H-NoTA/B-only. Persist their
            # latest in-memory values back to the files that the next task loads.
            if (
                self._use_bond_modulation
                and self._beta_prev_trainable
                and wrapper.beta_prev_params is not None
            ):
                for k in range(min(int(task_id), len(wrapper.beta_prev_params))):
                    previous_core_vecs: List[List[float]] = []
                    for core_idx, beta_module in enumerate(wrapper.beta_prev_params[k]):
                        values = beta_module.param.detach().cpu().view(-1).tolist()
                        if core_idx == wrapper.depth - 1:
                            values = [1.0] * max(1, len(values))
                        previous_core_vecs.append([float(x) for x in values])
                    historical_betas[k][idx] = previous_core_vecs
            if (
                self._beta_anchor_reference == 'task_birth'
                and wrapper.beta_prev_ref is not None
            ):
                for k in range(min(int(task_id), len(wrapper.beta_prev_ref))):
                    reference_core_vecs: List[List[float]] = []
                    for core_idx, values in enumerate(wrapper.beta_prev_ref[k]):
                        coerced = _coerce_beta_entry(values)
                        if isinstance(coerced, list):
                            vector = [float(x) for x in coerced]
                        else:
                            vector = [float(coerced)]
                        if core_idx == wrapper.depth - 1:
                            vector = [1.0] * max(1, len(vector))
                        reference_core_vecs.append(vector)
                    historical_birth_betas[k][idx] = reference_core_vecs
            # collect gate params and masks
            if wrapper.rank_gating and (len(wrapper.gates_q) > 0 or len(wrapper.gates_v) > 0):
                layer_state = {'q': [], 'v': []}
                for j in range(len(wrapper.gates_q)):
                    if wrapper.gates_q[j] is not None:
                        layer_state['q'].append({
                            'gate': wrapper.gates_q[j].detach().cpu(),
                            'mask': (wrapper.gate_masks_q[j].detach().cpu() if wrapper.gate_masks_q[j] is not None else torch.tensor([])),
                        })
                for j in range(len(wrapper.gates_v)):
                    if wrapper.gates_v[j] is not None:
                        layer_state['v'].append({
                            'gate': wrapper.gates_v[j].detach().cpu(),
                            'mask': (wrapper.gate_masks_v[j].detach().cpu() if wrapper.gate_masks_v[j] is not None else torch.tensor([])),
                        })
                gates_per_layer[idx] = layer_state
        torch.save(q_dict, os.path.join(filename, f'NoTA_q_task_{task_id}.pt'))
        torch.save(v_dict, os.path.join(filename, f'NoTA_v_task_{task_id}.pt'))
        # save modern per-layer, per-core betas
        torch.save(betas_per_layer, os.path.join(filename, f'NoTA_beta_task_{task_id}.pt'))
        for previous_task, previous_state in historical_betas.items():
            if not previous_state:
                continue
            beta_path = os.path.join(filename, f'NoTA_beta_task_{previous_task}.pt')
            tmp_path = beta_path + '.tmp'
            torch.save(previous_state, tmp_path)
            os.replace(tmp_path, beta_path)
        # Keep a second, immutable copy of B from the exact boundary where each
        # task first completed.  Mutable NoTA_beta_task_k.pt files continue to
        # carry small historical refinements across tasks, while anchoring always
        # targets this birth snapshot.
        if (
            self._use_bond_modulation
            and self._use_coefficient_anchoring
            and not self._force_identity_bond_modulation
            and self._beta_anchor_reference == 'task_birth'
        ):
            birth_states: Dict[int, Dict[int, List[List[float]]]] = dict(
                historical_birth_betas
            )
            birth_states[int(task_id)] = betas_per_layer
            for birth_task, birth_state in birth_states.items():
                if not birth_state:
                    continue
                provenance = self._beta_birth_provenance.get(
                    int(birth_task),
                    {'source': 'native_task_completion', 'exact_birth': True},
                )
                if int(birth_task) == int(task_id):
                    provenance = {
                        'source': 'native_task_completion',
                        'exact_birth': True,
                    }
                payload = {
                    'format_version': 1,
                    'kind': 'NoTA_beta_birth',
                    'task_id': int(birth_task),
                    'source': str(provenance.get('source', 'native_task_completion')),
                    'exact_birth': bool(provenance.get('exact_birth', True)),
                    'num_layers': int(len(birth_state)),
                    'depth': int(self.depth),
                    'rank': int(self.rank),
                    'betas': birth_state,
                }
                birth_path = os.path.join(
                    filename, f'NoTA_beta_birth_task_{int(birth_task)}.pt'
                )
                _save_torch_once_atomic(payload, birth_path)
        if len(gates_per_layer) > 0:
            torch.save(gates_per_layer, os.path.join(filename, f'NoTA_gates_task_{task_id}.pt'))
        # save task-level alpha for this task if enabled (single scalar shared across layers)
        try:
            if getattr(self, '_use_task_alpha', False) and self.task_alpha_curr is not None:
                aval = float(self.task_alpha_curr.param.detach().cpu())
                torch.save(aval, os.path.join(filename, f'NoTA_taskalpha_task_{task_id}.pt'))
                # prefer the value we just saved
                alpha_val = aval
                # Also snapshot ALL task-level alphas (0..task_id):
                # Persist updated historical alphas for the next task.
                try:
                    all_alphas = []
                    # gather from prev list and current
                    T = int(task_id) + 1
                    for k in range(T):
                        if k < task_id and self.task_alpha_prev is not None and k < len(self.task_alpha_prev):
                            v = float(self.task_alpha_prev[k].param.detach().cpu())
                        elif k == task_id and self.task_alpha_curr is not None:
                            v = float(self.task_alpha_curr.param.detach().cpu())
                        else:
                            # fallback: try to read from disk if module absent
                            v = None
                            pt = os.path.join(filename, f'NoTA_taskalpha_task_{k}.pt')
                            if os.path.exists(pt):
                                try:
                                    v = float(_safe_torch_load(pt, allow_non_tensor=True))
                                except Exception:
                                    v = None
                        all_alphas.append(v)
                    # overwrite per-task .pt with latest values to keep them in sync
                    for k, v in enumerate(all_alphas):
                        if v is None:
                            continue
                        try:
                            torch.save(float(v), os.path.join(filename, f'NoTA_taskalpha_task_{k}.pt'))
                        except Exception:
                            pass
                    # write combined JSON for convenience
                    if full_output:
                        try:
                            combo = {
                                'last_task_id': int(task_id),
                                'num_tasks': len(all_alphas),
                                'alphas': all_alphas,
                            }
                            with open(os.path.join(filename, 'NoTA_taskalphas_all.json'), 'w') as f:
                                json.dump(combo, f, indent=2)
                            # write per-task snapshot: after current task t, we should have t+1 alphas
                            snap = {
                                'task_id': int(task_id),
                                'alphas': all_alphas,
                            }
                            with open(os.path.join(filename, f'NoTA_taskalphas_after_task_{int(task_id)}.json'), 'w') as f:
                                json.dump(snap, f, indent=2)
                            # maintain a history file accumulating all snapshots
                            hist_path = os.path.join(filename, 'NoTA_taskalphas_history.json')
                            history = {'snapshots': []}
                            if os.path.exists(hist_path):
                                try:
                                    with open(hist_path, 'r') as f:
                                        history = json.load(f)
                                        if not isinstance(history, dict) or 'snapshots' not in history:
                                            history = {'snapshots': []}
                                except Exception:
                                    history = {'snapshots': []}
                            # replace or append snapshot for this task_id
                            updated = False
                            for it in history['snapshots']:
                                if int(it.get('task_id', -1)) == int(task_id):
                                    it['alphas'] = all_alphas
                                    updated = True
                                    break
                            if not updated:
                                history['snapshots'].append({'task_id': int(task_id), 'alphas': all_alphas})
                            # keep snapshots ordered by task_id
                            try:
                                history['snapshots'].sort(key=lambda x: int(x.get('task_id', 0)))
                            except Exception:
                                pass
                            with open(hist_path, 'w') as f:
                                json.dump(history, f, indent=2)
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            pass

        if not full_output:
            return

        # persist beta stats snapshot/history (after current task)
        try:
            beta_stats = None
            if hasattr(self, 'beta_stats'):
                beta_stats = self.beta_stats()
            if beta_stats is not None:
                snap_path = os.path.join(filename, f'NoTA_betastats_after_task_{int(task_id)}.json')
                snap_obj = {
                    'task_id': int(task_id),
                    'stats': beta_stats,
                }
                with open(snap_path, 'w') as f:
                    json.dump(snap_obj, f, indent=2)
                hist_path = os.path.join(filename, 'NoTA_betastats_history.json')
                history = {'snapshots': []}
                if os.path.exists(hist_path):
                    try:
                        with open(hist_path, 'r') as f:
                            history = json.load(f)
                    except Exception:
                        history = {'snapshots': []}
                history.setdefault('snapshots', []).append(snap_obj)
                try:
                    with open(hist_path, 'w') as f:
                        json.dump(history, f, indent=2)
                except Exception:
                    pass
        except Exception:
            pass

        # persist per-task beta vectors (0..task_id) snapshot/history to see whether previous-task betas change
        try:
            # Helper: flatten per-layer per-core vectors into a 1D list, ordered by layer index then core index.
            def _flatten_layer_core_dict(layer_core_dict: Dict[int, List[List[float]]]) -> List[float]:
                flat: List[float] = []
                for li in sorted(layer_core_dict.keys()):
                    cores = layer_core_dict[li]
                    for vec in cores:
                        flat.extend([float(x) for x in (vec or [])])
                return flat

            def _stats_from_flat(flat: List[float]) -> Dict[str, float]:
                if not flat:
                    return {'count': 0, 'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'mean_abs': 0.0}
                import math as _math
                n = len(flat)
                m = sum(flat) / n
                var = sum((x - m) ** 2 for x in flat) / max(1, n)
                return {
                    'count': int(n),
                    'mean': float(m),
                    'std': float(_math.sqrt(var)),
                    'min': float(min(flat)),
                    'max': float(max(flat)),
                    'mean_abs': float(sum(abs(x) for x in flat) / n),
                }

            # Collect per-task betas across all layers.
            all_tasks_betas: List[Dict[str, object]] = []
            T = int(task_id) + 1
            num_layers = 0
            depth = None
            for k in range(T):
                per_task_layer: Dict[int, List[List[float]]] = {}
                for idx, blk in enumerate(self.base_vit.blocks):
                    if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                        continue
                    wrapper: _NoTA_qkv_timm = blk.attn.qkv
                    num_layers = max(num_layers, idx + 1)
                    if depth is None:
                        depth = int(getattr(wrapper, 'depth', 0) or 0)
                    per_core_vecs: List[List[float]] = []
                    if k == int(task_id):
                        # current task betas
                        for b in wrapper.beta_curr_per_core:
                            try:
                                if getattr(wrapper, 'freeze_current_beta', False):
                                    v_tensor = torch.ones_like(b.param.detach()).cpu() if hasattr(b, 'param') else torch.ones(1)
                                elif hasattr(b, 'param'):
                                    v_tensor = b.param.detach().cpu()
                                else:
                                    v_tensor = torch.as_tensor(b).detach().cpu()
                                v = v_tensor.view(-1).tolist()
                            except Exception:
                                v = []
                            if getattr(wrapper, 'freeze_current_beta', False):
                                if len(v) == 0:
                                    v = [1.0]
                                else:
                                    v = [1.0] * len(v)
                            per_core_vecs.append([float(x) for x in v])
                    else:
                        # previous task betas (prefer trainable params if present)
                        if getattr(wrapper, 'beta_prev_params', None) is not None and k < len(wrapper.beta_prev_params):
                            bk = wrapper.beta_prev_params[k]
                            for i in range(int(wrapper.depth)):
                                try:
                                    b = bk[i]
                                    v = b.param.detach().cpu().view(-1).tolist() if hasattr(b, 'param') else []
                                except Exception:
                                    v = []
                                per_core_vecs.append([float(x) for x in v])
                        elif getattr(wrapper, 'betas_prev_per_core', None) is not None and k < len(wrapper.betas_prev_per_core):
                            saved_k = wrapper.betas_prev_per_core[k]
                            for i in range(int(wrapper.depth)):
                                try:
                                    coerced = _coerce_beta_entry(saved_k[i]) if i < len(saved_k) else [1.0]
                                    if isinstance(coerced, list):
                                        v = [float(x) for x in coerced]
                                    else:
                                        v = [float(coerced)]
                                except Exception:
                                    v = [1.0]
                                per_core_vecs.append(v)
                        else:
                            # final fallback: load from disk (may not reflect in-memory updates)
                            per_core_vecs = []
                            try:
                                pt = os.path.join(filename, f'NoTA_beta_task_{k}.pt')
                                if os.path.exists(pt):
                                    obj = _safe_torch_load(pt, allow_non_tensor=True)
                                    layer_entry = obj.get(idx, None) if isinstance(obj, dict) else None
                                    if layer_entry is not None:
                                        per_core_vecs = [[float(x) for x in vec] for vec in layer_entry]
                            except Exception:
                                per_core_vecs = []
                        # ensure depth length
                        if depth is not None and len(per_core_vecs) < int(depth):
                            for _ in range(int(depth) - len(per_core_vecs)):
                                per_core_vecs.append([1.0])

                    # force last core beta to ones (implementation invariant)
                    if len(per_core_vecs) >= int(wrapper.depth) and int(wrapper.depth) > 0:
                        last = per_core_vecs[-1]
                        n_elem = len(last) if len(last) > 0 else 1
                        per_core_vecs[-1] = [1.0] * n_elem
                    per_task_layer[idx] = per_core_vecs

                flat = _flatten_layer_core_dict(per_task_layer)
                all_tasks_betas.append({
                    'task_id': int(k),
                    'stats': _stats_from_flat(flat),
                    'betas_flat': flat,
                })

            snap = {
                'task_id': int(task_id),
                'num_tasks': int(T),
                'num_layers': int(num_layers),
                'depth': int(depth or 0),
                'tasks': all_tasks_betas,
            }
            with open(os.path.join(filename, f'NoTA_betas_after_task_{int(task_id)}.json'), 'w') as f:
                json.dump(snap, f, indent=2)

            hist_path = os.path.join(filename, 'NoTA_betas_history.json')
            history = {'snapshots': []}
            if os.path.exists(hist_path):
                try:
                    with open(hist_path, 'r') as f:
                        history = json.load(f)
                        if not isinstance(history, dict) or 'snapshots' not in history:
                            history = {'snapshots': []}
                except Exception:
                    history = {'snapshots': []}
            # replace or append snapshot for this task_id
            updated = False
            for it in history.get('snapshots', []):
                if int(it.get('task_id', -1)) == int(task_id):
                    it.update(snap)
                    updated = True
                    break
            if not updated:
                history.setdefault('snapshots', []).append(snap)
            try:
                history['snapshots'].sort(key=lambda x: int(x.get('task_id', 0)))
            except Exception:
                pass
            with open(hist_path, 'w') as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass

        # Export current-task coefficient values and statistics.
        try:
            # flatten all beta values for quick statistics
            all_betas: List[float] = []
            for layer, cores in betas_per_layer.items():
                for vec in cores:
                    all_betas.extend(vec)
            beta_stats = None
            if len(all_betas) > 0:
                import numpy as _np
                arr = _np.array(all_betas, dtype=_np.float64)
                beta_stats = {
                    'count': int(arr.size),
                    'mean': float(arr.mean()),
                    'std': float(arr.std()),
                    'min': float(arr.min()),
                    'p10': float(_np.percentile(arr, 10)),
                    'p50': float(_np.percentile(arr, 50)),
                    'p90': float(_np.percentile(arr, 90)),
                    'max': float(arr.max()),
                }
            # concise log line
            try:
                logging.info(
                    f"NoTA coeffs (task {task_id}): alpha={alpha_val if alpha_val is not None else 'N/A'}, "
                    + (f"beta(mean={beta_stats['mean']:.4g}, min={beta_stats['min']:.4g}, max={beta_stats['max']:.4g}, n={beta_stats['count']})" if beta_stats else "beta=N/A")
                )
            except Exception:
                pass
            # full JSON dump (per-layer vectors + alpha)
            coeffs = {
                'task_id': int(task_id),
                'task_alpha': (float(alpha_val) if alpha_val is not None else None),
                'betas': {str(k): v for k, v in betas_per_layer.items()},
                'beta_stats': beta_stats,
            }
            json_path = os.path.join(filename, f'NoTA_coeffs_task_{task_id}.json')
            with open(json_path, 'w') as f:
                json.dump(coeffs, f, indent=2)
        except Exception as e:
            try:
                logging.warning(f"Failed to write NoTA coeffs JSON for task {task_id}: {e}")
            except Exception:
                pass

        # Aggregate saved coefficients across tasks.
        try:
            # collect all per-task coeff json files in the same directory
            files = []
            try:
                for fn in os.listdir(filename):
                    if fn.startswith('NoTA_coeffs_task_') and fn.endswith('.json'):
                        files.append(os.path.join(filename, fn))
            except Exception:
                files = []
            tasks_data = []
            for fp in files:
                try:
                    with open(fp, 'r') as f:
                        obj = json.load(f)
                    # validate schema minimally
                    if isinstance(obj, dict) and ('task_id' in obj):
                        tasks_data.append(obj)
                except Exception:
                    continue
            if len(tasks_data) > 0:
                # sort by task_id
                try:
                    tasks_data.sort(key=lambda x: int(x.get('task_id', 0)))
                except Exception:
                    pass
                # Previous task alphas can keep training after their own task ended.
                # Prefer the latest saved scalar over stale per-task coeff JSON values.
                for t in tasks_data:
                    try:
                        tid = int(t.get('task_id', 0))
                        pt_path = os.path.join(filename, f'NoTA_taskalpha_task_{tid}.pt')
                        if os.path.exists(pt_path):
                            t['task_alpha'] = float(_safe_torch_load(pt_path, allow_non_tensor=True))
                    except Exception:
                        pass
                # write full aggregation
                all_out = {
                    'num_tasks': len(tasks_data),
                    'tasks': tasks_data,
                }
                with open(os.path.join(filename, 'NoTA_coeffs_all.json'), 'w') as f:
                    json.dump(all_out, f, indent=2)
                # write compact summary (alpha + beta_stats only)
                summary_tasks = []
                for t in tasks_data:
                    tid = int(t.get('task_id', 0))
                    aval = t.get('task_alpha', None)
                    # backfill alpha from .pt if missing
                    if aval is None:
                        try:
                            pt_path = os.path.join(filename, f'NoTA_taskalpha_task_{tid}.pt')
                            if os.path.exists(pt_path):
                                aval = float(_safe_torch_load(pt_path, allow_non_tensor=True))
                        except Exception:
                            pass
                    summary_tasks.append({
                        'task_id': tid,
                        'task_alpha': (None if aval is None else float(aval)),
                        'beta_stats': t.get('beta_stats', None),
                    })
                summary_out = {
                    'num_tasks': len(summary_tasks),
                    'tasks': summary_tasks,
                }
                with open(os.path.join(filename, 'NoTA_coeffs_summary.json'), 'w') as f:
                    json.dump(summary_out, f, indent=2)
                # print concise multi-task comparison
                try:
                    lines = [f"NoTA coeffs summary across {len(summary_tasks)} tasks:"]
                    for t in summary_tasks:
                        tid = t['task_id']
                        aval = t['task_alpha']
                        stats = t['beta_stats']
                        aval_str = (f"{aval:.4g}" if isinstance(aval, (int, float)) else 'N/A')
                        if isinstance(stats, dict) and 'mean' in stats and 'min' in stats and 'max' in stats:
                            lines.append(
                                f"  - task {tid}: alpha={aval_str}, beta(mean={stats['mean']:.4g}, std={stats.get('std', 0.0):.4g}, "
                                f"min={stats['min']:.4g}, max={stats['max']:.4g}, n={stats.get('count', 'NA')})"
                            )
                        else:
                            lines.append(f"  - task {tid}: alpha={aval_str}, beta=N/A")
                    logging.info("\n".join(lines))
                except Exception:
                    pass
        except Exception as e:
            try:
                logging.warning(f"Failed to aggregate NoTA coeffs across tasks: {e}")
            except Exception:
                pass

    @torch.no_grad()
    def fuse_to_base(self):
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                wrap: _NoTA_qkv_timm = blk.attn.qkv
                Wq = wrap._delta_dense('q')
                Wv = wrap._delta_dense('v')
                C = wrap.embed_dim
                qkv_lin: nn.Linear = wrap.qkv
                w = qkv_lin.weight
                w[:C, :] += Wq
                w[-C:, :] += Wv
                blk.attn.qkv = qkv_lin

    def reg_loss(self) -> Tensor:
        # Get a safe device from base model parameters
        try:
            device = next(self.base_vit.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
        total = torch.tensor(0.0, device=device)
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                total = total + blk.attn.qkv.reg_loss()
        if (
            getattr(self, '_use_task_alpha', False)
            and not getattr(self, '_force_identity_task_coefficients', False)
            and getattr(self, '_use_coefficient_anchoring', True)
        ):
            lam_prev = getattr(self, '_task_alpha_prev_lambda', 0.0)
            if lam_prev > 0 and self.task_alpha_prev is not None:
                for idx, module in enumerate(self.task_alpha_prev):
                    if module is None:
                        continue
                    param = getattr(module, 'param', None)
                    if param is None or not param.requires_grad:
                        continue
                    ref_val = 1.0
                    if idx < len(self._task_alpha_prev_ref):
                        ref_val = float(self._task_alpha_prev_ref[idx])
                    ref_tensor = torch.full_like(param, float(ref_val))
                    total = total + lam_prev * torch.sum((param - ref_tensor) ** 2)
            lam_curr = getattr(self, '_task_alpha_curr_lambda', 0.0)
            if lam_curr > 0 and self.task_alpha_curr is not None:
                param = getattr(self.task_alpha_curr, 'param', None)
                if param is not None and param.requires_grad:
                    ref_val = self._task_alpha_curr_ref if self._task_alpha_curr_ref is not None else 1.0
                    ref_tensor = torch.full_like(param, float(ref_val))
                    total = total + lam_curr * torch.sum((param - ref_tensor) ** 2)
        return total

    @torch.no_grad()
    def prune_to_budget(self):
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                blk.attn.qkv.prune_to_budget()

    def set_coarse_enabled(self, enabled: bool):
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                blk.attn.qkv.set_coarse_enabled(enabled)

    def set_fine_enabled(self, enabled: bool):
        for blk in self.base_vit.blocks:
            if isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                blk.attn.qkv.set_fine_enabled(enabled)

    @torch.no_grad()
    def delta_norm(self) -> Dict[int, float]:
        """Return per-layer Frobenius norm of q and v deltas as a simple diagnostic."""
        out = {}
        for idx, blk in enumerate(self.base_vit.blocks):
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrap: _NoTA_qkv_timm = blk.attn.qkv
            nq = wrap._delta_dense('q').norm(p='fro').item()
            nv = wrap._delta_dense('v').norm(p='fro').item()
            out[idx] = float(nq + nv)
        return out

    @torch.no_grad()
    def adapter_magnitude_stats(self) -> Dict[str, object]:
        """Measure the complete cumulative adapter before and after outer TotalNorm."""
        modules: Dict[str, Dict[str, float]] = {}
        raw_modules: Dict[str, float] = {}
        normalized_modules: Dict[str, float] = {}
        raw_sq = 0.0
        normalized_sq = 0.0
        for idx, blk in enumerate(self.base_vit.blocks):
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrapper: _NoTA_qkv_timm = blk.attn.qkv
            for which in ('q', 'v'):
                raw = wrapper._delta_dense(which)
                normalized = wrapper._total_normalized_delta(raw)
                raw_norm = float(raw.norm(p='fro').item())
                normalized_norm = float(normalized.norm(p='fro').item())
                module_name = f'block_{idx}.{which}'
                modules[module_name] = {
                    'raw': raw_norm,
                    'normalized': normalized_norm,
                    'raw_fro': raw_norm,
                    'normalized_fro': normalized_norm,
                    'raw_frobenius_norm': raw_norm,
                    'normalized_frobenius_norm': normalized_norm,
                    'total_norm_enabled': bool(wrapper.total_norm_rescale),
                    'tau': float(wrapper.alpha),
                    'epsilon': float(wrapper.global_norm_epsilon),
                }
                raw_modules[module_name] = raw_norm
                normalized_modules[module_name] = normalized_norm
                raw_sq += raw_norm * raw_norm
                normalized_sq += normalized_norm * normalized_norm
        return {
            'task_id': int(self.task_id),
            'phi_raw': float(math.sqrt(raw_sq)),
            'phi_normalized': float(math.sqrt(normalized_sq)),
            'raw_modules': raw_modules,
            'normalized_modules': normalized_modules,
            'modules': modules,
        }

    def _coefficient_entries(self) -> List[Dict[str, object]]:
        entries: List[Dict[str, object]] = []

        def append_entry(
            name: str,
            kind: str,
            scope: str,
            task_index: int,
            tensor: Tensor,
            parameter: Optional[nn.Parameter],
            expected_identity: bool,
        ):
            entries.append({
                'name': name,
                'kind': kind,
                'scope': scope,
                'task_index': int(task_index),
                '_tensor': tensor,
                '_parameter': parameter,
                'expected_identity': bool(expected_identity),
            })

        if self._use_task_alpha:
            if self.task_alpha_prev is not None:
                for task_index, module in enumerate(self.task_alpha_prev):
                    append_entry(
                        f'alpha.task_{task_index}', 'alpha', 'previous', task_index,
                        module.param, module.param,
                        self._force_identity_task_coefficients,
                    )
            if self.task_alpha_curr is not None:
                append_entry(
                    f'alpha.task_{self.task_id}', 'alpha', 'current', self.task_id,
                    self.task_alpha_curr.param, self.task_alpha_curr.param,
                    self._force_identity_task_coefficients,
                )

        for layer_index, blk in enumerate(self.base_vit.blocks):
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrapper: _NoTA_qkv_timm = blk.attn.qkv
            for core_index, module in enumerate(wrapper.beta_curr_per_core):
                freeze_now = wrapper.freeze_current_beta or (
                    wrapper.freeze_current_beta_t0_only and wrapper.task_id == 0
                )
                append_entry(
                    f'B.layer_{layer_index}.task_{self.task_id}.core_{core_index}',
                    'B', 'current', self.task_id, module.param, module.param,
                    (
                        wrapper.force_identity_bond_modulation
                        or freeze_now
                        or (wrapper.freeze_last_core_beta and core_index == wrapper.depth - 1)
                    ),
                )
            for task_index in range(min(self.task_id, len(wrapper.betas_prev_per_core))):
                for core_index in range(wrapper.depth):
                    parameter: Optional[nn.Parameter] = None
                    if (
                        wrapper.beta_prev_params is not None
                        and task_index < len(wrapper.beta_prev_params)
                    ):
                        parameter = wrapper.beta_prev_params[task_index][core_index].param
                        tensor = parameter
                    else:
                        saved = wrapper.betas_prev_per_core[task_index]
                        value = _coerce_beta_entry(saved[core_index]) if core_index < len(saved) else 1.0
                        if isinstance(value, list):
                            tensor = torch.tensor(value, dtype=torch.float32)
                        else:
                            tensor = torch.tensor([float(value)], dtype=torch.float32)
                    append_entry(
                        f'B.layer_{layer_index}.task_{task_index}.core_{core_index}',
                        'B', 'previous', task_index, tensor, parameter,
                        wrapper.force_identity_bond_modulation or core_index == wrapper.depth - 1,
                    )
        return entries

    def _history_core_entries(self) -> List[Dict[str, object]]:
        entries: List[Dict[str, object]] = []
        for which, saved in (('q', self.saved_q), ('v', self.saved_v)):
            for key in sorted(saved):
                for core_index, tensor in enumerate(saved[key]):
                    entries.append({
                        # Q and V checkpoints deliberately use parallel task/layer
                        # keys, so the branch must be part of the stable audit key.
                        'name': f'{which}.{key}.core_{core_index}',
                        'kind': 'history_mpo_core',
                        'which': which,
                        '_tensor': tensor,
                    })
        return entries

    @torch.no_grad()
    def history_core_state(self, include_tensors: bool = False, optimizer=None) -> Dict[str, object]:
        """Describe historical MPO tensors and prove they are not trainable Parameters."""
        optimizer_ids = set()
        optimizer_checked = optimizer is not None
        if optimizer is not None:
            for group in getattr(optimizer, 'param_groups', []):
                optimizer_ids.update(id(param) for param in group.get('params', []))
        elif hasattr(self, '_last_optimizer_parameter_ids'):
            optimizer_ids = set(self._last_optimizer_parameter_ids)
            optimizer_checked = True
        public_entries: List[Dict[str, object]] = []
        for entry in self._history_core_entries():
            tensor: Tensor = entry['_tensor']  # type: ignore[assignment]
            public = {key: value for key, value in entry.items() if not key.startswith('_')}
            public.update({
                'shape': list(tensor.shape),
                'numel': int(tensor.numel()),
                'frobenius_norm': float(tensor.detach().float().norm(p='fro').item()),
                'is_parameter': bool(isinstance(tensor, nn.Parameter)),
                'requires_grad': bool(tensor.requires_grad),
                'in_optimizer': (
                    None if not optimizer_checked else bool(id(tensor) in optimizer_ids)
                ),
            })
            if include_tensors:
                public['tensor'] = tensor.detach().cpu().clone()
            public_entries.append(public)
        all_frozen = all(
            not entry['is_parameter']
            and not entry['requires_grad']
            and not bool(entry.get('in_optimizer', False))
            for entry in public_entries
        )
        return {
            'task_id': int(self.task_id),
            'all_frozen': bool(all_frozen),
            'entries': public_entries,
        }

    @torch.no_grad()
    def check_history_core_state(
        self,
        optimizer=None,
        reference_state: Optional[Dict[str, object]] = None,
        atol: float = 0.0,
    ) -> Dict[str, object]:
        if reference_state is None:
            reference_state = getattr(self, '_last_history_core_reference_state', None)
        elif isinstance(reference_state, dict):
            self._last_history_core_reference_state = reference_state
        state = self.history_core_state(include_tensors=True, optimizer=optimizer)
        references = {}
        if isinstance(reference_state, dict):
            for entry in reference_state.get('entries', []):  # type: ignore[union-attr]
                if isinstance(entry, dict) and 'name' in entry:
                    references[str(entry['name'])] = entry
        errors: List[str] = []
        for entry in state['entries']:  # type: ignore[index]
            name = str(entry['name'])
            if bool(entry['is_parameter']):
                errors.append(f'{name}: historical core is registered as Parameter')
            if bool(entry['requires_grad']):
                errors.append(f'{name}: historical core requires gradients')
            if bool(entry.get('in_optimizer', False)):
                errors.append(f'{name}: historical core is present in optimizer')
            reference = references.get(name)
            if isinstance(reference, dict) and isinstance(reference.get('tensor'), torch.Tensor):
                tensor: Tensor = entry['tensor']
                reference_tensor: Tensor = reference['tensor']
                if tensor.shape != reference_tensor.shape:
                    errors.append(f'{name}: historical core shape changed')
                elif tensor.numel():
                    drift = float((tensor.cpu() - reference_tensor.cpu()).abs().max().item())
                    if drift > float(atol):
                        errors.append(f'{name}: historical core changed, max drift={drift:.3e}')
        return {
            'ok': len(errors) == 0,
            'errors': errors,
            'state': self.history_core_state(include_tensors=False, optimizer=optimizer),
        }

    def assert_history_core_state(self, *args, **kwargs) -> Dict[str, object]:
        report = self.check_history_core_state(*args, **kwargs)
        self._last_history_core_audit = report
        if not report['ok']:
            raise AssertionError('Historical MPO core invariant failed: ' + '; '.join(report['errors']))
        return report

    @torch.no_grad()
    def coefficient_state(self, include_tensors: bool = False, optimizer=None) -> Dict[str, object]:
        """Return a JSON-friendly coefficient snapshot; tensors may be included for comparisons."""
        optimizer_ids = set()
        optimizer_weight_decay_by_id: Dict[int, float] = {}
        optimizer_lr_by_id: Dict[int, float] = {}
        optimizer_checked = optimizer is not None
        if optimizer is not None:
            for group in getattr(optimizer, 'param_groups', []):
                group_weight_decay = float(group.get('weight_decay', 0.0) or 0.0)
                group_lr = float(group.get('lr', 0.0) or 0.0)
                for param in group.get('params', []):
                    optimizer_ids.add(id(param))
                    optimizer_weight_decay_by_id[id(param)] = group_weight_decay
                    optimizer_lr_by_id[id(param)] = group_lr
            self._last_optimizer_weight_decay_by_id = dict(optimizer_weight_decay_by_id)
            self._last_optimizer_lr_by_id = dict(optimizer_lr_by_id)
        elif hasattr(self, '_last_optimizer_parameter_ids'):
            optimizer_ids = set(self._last_optimizer_parameter_ids)
            optimizer_weight_decay_by_id = dict(
                getattr(self, '_last_optimizer_weight_decay_by_id', {})
            )
            optimizer_lr_by_id = dict(getattr(self, '_last_optimizer_lr_by_id', {}))
            optimizer_checked = True
        public_entries: List[Dict[str, object]] = []
        for entry in self._coefficient_entries():
            tensor: Tensor = entry['_tensor']  # type: ignore[assignment]
            parameter: Optional[nn.Parameter] = entry['_parameter']  # type: ignore[assignment]
            grad = None if parameter is None else parameter.grad
            public = {key: value for key, value in entry.items() if not key.startswith('_')}
            public.update({
                'numel': int(tensor.numel()),
                'values': [float(x) for x in tensor.detach().cpu().reshape(-1).tolist()],
                'requires_grad': bool(parameter is not None and parameter.requires_grad),
                'parameter_id': (None if parameter is None else int(id(parameter))),
                'in_optimizer': (
                    None if not optimizer_checked
                    else bool(parameter is not None and id(parameter) in optimizer_ids)
                ),
                'optimizer_weight_decay': (
                    None
                    if not optimizer_checked or parameter is None or id(parameter) not in optimizer_ids
                    else float(optimizer_weight_decay_by_id[id(parameter)])
                ),
                'optimizer_lr': (
                    None
                    if not optimizer_checked or parameter is None or id(parameter) not in optimizer_ids
                    else float(optimizer_lr_by_id[id(parameter)])
                ),
                'grad_is_none': bool(grad is None),
                'grad_max_abs': (
                    0.0 if grad is None or grad.numel() == 0
                    else float(grad.detach().abs().max().item())
                ),
            })
            if include_tensors:
                public['tensor'] = tensor.detach().cpu().clone()
            public_entries.append(public)
        alpha_values = [
            float(entry['values'][0])
            for entry in public_entries
            if entry['kind'] == 'alpha' and entry['values']
        ]
        b_values = [
            float(value)
            for entry in public_entries
            if entry['kind'] == 'B'
            for value in entry['values']
        ]
        if b_values:
            b_mean = sum(b_values) / len(b_values)
            b_variance = sum((value - b_mean) ** 2 for value in b_values) / len(b_values)
            b_statistics = {
                'count': int(len(b_values)),
                'mean': float(b_mean),
                'std': float(math.sqrt(b_variance)),
                'min': float(min(b_values)),
                'max': float(max(b_values)),
            }
        else:
            b_statistics = {'count': 0, 'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}
        return {
            'task_id': int(self.task_id),
            'use_task_coefficients': bool(self._use_task_alpha),
            'train_task_coefficients': self._train_task_coefficients,
            'use_bond_modulation': bool(self._use_bond_modulation),
            'train_bond_modulation': self._train_bond_modulation,
            'use_coefficient_anchoring': bool(self._use_coefficient_anchoring),
            'B_anchor_reference': str(self._beta_anchor_reference),
            'B_lr_scales': {
                'current': float(self._beta_curr_lr_scale),
                'previous': float(self._beta_prev_lr_scale),
            },
            'B_birth_provenance': {
                str(key): value for key, value in self._beta_birth_provenance.items()
            },
            'entries': public_entries,
            'alpha_values': alpha_values,
            'B_statistics': b_statistics,
            'optimizer_membership_checked': bool(optimizer_checked),
            'audit': getattr(self, '_last_coefficient_audit', None),
            'history_core_state': self.history_core_state(optimizer=optimizer),
            'history_core_audit': getattr(self, '_last_history_core_audit', None),
            'B_birth_reference_parameters': int(
                self.birth_reference_parameter_count()
            ),
            'stored_adapter_parameters': int(self.stored_adapter_parameter_count()),
        }

    @torch.no_grad()
    def check_coefficient_state(
        self,
        optimizer=None,
        reference_state: Optional[Dict[str, object]] = None,
        atol: float = 0.0,
        require_trainable_gradients: bool = False,
    ) -> Dict[str, object]:
        """Validate identity, freeze, gradient, optimizer-membership and value invariants."""
        errors: List[str] = []
        optimizer_ids = set(getattr(self, '_last_optimizer_parameter_ids', set()))
        if optimizer is not None:
            optimizer_ids = set()
            optimizer_weight_decay_by_id: Dict[int, float] = {}
            optimizer_lr_by_id: Dict[int, float] = {}
            for group in getattr(optimizer, 'param_groups', []):
                group_weight_decay = float(group.get('weight_decay', 0.0) or 0.0)
                group_lr = float(group.get('lr', 0.0) or 0.0)
                for param in group.get('params', []):
                    optimizer_ids.add(id(param))
                    optimizer_weight_decay_by_id[id(param)] = group_weight_decay
                    optimizer_lr_by_id[id(param)] = group_lr
            self._last_optimizer_parameter_ids = set(optimizer_ids)
            self._last_optimizer_weight_decay_by_id = dict(optimizer_weight_decay_by_id)
            self._last_optimizer_lr_by_id = dict(optimizer_lr_by_id)

        if reference_state is None:
            reference_state = getattr(self, '_last_coefficient_reference_state', None)
        elif isinstance(reference_state, dict):
            self._last_coefficient_reference_state = reference_state

        reference_entries = {}
        if isinstance(reference_state, dict):
            for entry in reference_state.get('entries', []):  # type: ignore[union-attr]
                if isinstance(entry, dict) and 'name' in entry:
                    reference_entries[str(entry['name'])] = entry

        state = self.coefficient_state(include_tensors=True, optimizer=optimizer)
        fixed_count = 0
        trainable_count = 0
        for entry in state['entries']:  # type: ignore[index]
            name = str(entry['name'])
            requires_grad = bool(entry['requires_grad'])
            parameter_id = entry.get('parameter_id')
            tensor: Tensor = entry['tensor']
            if requires_grad:
                trainable_count += int(entry['numel'])
                if entry.get('in_optimizer') is False:
                    errors.append(f'{name}: trainable coefficient is missing from optimizer')
                if require_trainable_gradients and bool(entry['grad_is_none']):
                    errors.append(f'{name}: trainable coefficient has no gradient')
                coefficient_weight_decay = entry.get('optimizer_weight_decay')
                if (
                    optimizer is not None
                    and bool(entry.get('in_optimizer', False))
                    and coefficient_weight_decay is not None
                    and float(coefficient_weight_decay) != 0.0
                ):
                    errors.append(
                        f'{name}: coefficient weight_decay must be 0, '
                        f'got {float(coefficient_weight_decay):.6g}'
                    )
                continue

            fixed_count += int(entry['numel'])
            if parameter_id is not None and int(parameter_id) in optimizer_ids:
                errors.append(f'{name}: fixed coefficient is present in optimizer')
            if not bool(entry['grad_is_none']) and float(entry['grad_max_abs']) > float(atol):
                errors.append(f'{name}: fixed coefficient has non-zero gradient')
            if bool(entry.get('expected_identity', False)):
                identity_error = float((tensor - 1.0).abs().max().item()) if tensor.numel() else 0.0
                if identity_error > float(atol):
                    errors.append(f'{name}: expected identity, max error={identity_error:.3e}')
            reference = reference_entries.get(name)
            if isinstance(reference, dict) and isinstance(reference.get('tensor'), torch.Tensor):
                reference_tensor: Tensor = reference['tensor']
                if tensor.shape != reference_tensor.shape:
                    errors.append(f'{name}: fixed coefficient shape changed')
                elif tensor.numel():
                    drift = float((tensor.cpu() - reference_tensor.cpu()).abs().max().item())
                    if drift > float(atol):
                        errors.append(f'{name}: fixed coefficient changed, max drift={drift:.3e}')

        if not self._use_task_alpha and (self.task_alpha_prev is not None or self.task_alpha_curr is not None):
            errors.append('alpha: disabled task coefficients are still registered')
        return {
            'ok': len(errors) == 0,
            'errors': errors,
            'fixed_parameter_count': int(fixed_count),
            'trainable_parameter_count': int(trainable_count),
        }

    def assert_coefficient_state(self, *args, **kwargs) -> Dict[str, object]:
        report = self.check_coefficient_state(*args, **kwargs)
        self._last_coefficient_audit = report
        if not report['ok']:
            raise AssertionError('H-NoTA coefficient invariant failed: ' + '; '.join(report['errors']))
        return report

    def component_state(self, *args, **kwargs) -> Dict[str, object]:
        return self.coefficient_state(*args, **kwargs)

    def assert_component_state(self, *args, **kwargs) -> Dict[str, object]:
        """Validate coefficient and historical-core invariants."""
        coefficient_report = self.assert_coefficient_state(*args, **kwargs)
        optimizer = kwargs.get('optimizer')
        history_report = self.assert_history_core_state(optimizer=optimizer)
        return {
            'ok': True,
            'coefficient_audit': coefficient_report,
            'history_core_audit': history_report,
            'state': self.coefficient_state(optimizer=optimizer),
        }

    def birth_reference_parameter_count(self) -> int:
        """Count persistent task-birth B values needed for future anchoring."""
        if not (
            self._beta_anchor_reference == 'task_birth'
            and self._use_bond_modulation
            and self._use_coefficient_anchoring
            and not self._force_identity_bond_modulation
        ):
            return 0
        tasks = int(self.task_id) + 1
        per_task = 0
        for blk in self.base_vit.blocks:
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrapper: _NoTA_qkv_timm = blk.attn.qkv
            per_task += sum(
                int(module.param.numel())
                for module in list(wrapper.beta_curr_per_core)[:max(0, wrapper.depth - 1)]
            )
        return int(tasks * per_task)

    def stored_adapter_parameter_count(self) -> int:
        """Count deployed adapters plus persistent coefficient anchor state."""
        total = 0
        for saved in (self.saved_q, self.saved_v):
            for cores in saved.values():
                total += sum(int(core.numel()) for core in cores)
        for blk in self.base_vit.blocks:
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrapper: _NoTA_qkv_timm = blk.attn.qkv
            total += sum(int(core.G.numel()) for core in wrapper.cores_q)
            total += sum(int(core.G.numel()) for core in wrapper.cores_v)
            if not self._use_bond_modulation:
                continue
            # The final rank is one and has no logical inter-core B matrix.
            for module in list(wrapper.beta_curr_per_core)[:max(0, wrapper.depth - 1)]:
                total += int(module.param.numel())
            for task_index in range(min(self.task_id, len(wrapper.betas_prev_per_core))):
                if wrapper.beta_prev_params is not None and task_index < len(wrapper.beta_prev_params):
                    for module in list(wrapper.beta_prev_params[task_index])[:max(0, wrapper.depth - 1)]:
                        total += int(module.param.numel())
                else:
                    saved = wrapper.betas_prev_per_core[task_index]
                    for core_index in range(min(max(0, wrapper.depth - 1), len(saved))):
                        value = _coerce_beta_entry(saved[core_index])
                        total += len(value) if isinstance(value, list) else 1
        if self._use_task_alpha:
            if self.task_alpha_prev is not None:
                total += sum(int(module.param.numel()) for module in self.task_alpha_prev)
            if self.task_alpha_curr is not None:
                total += int(self.task_alpha_curr.param.numel())
        total += self.birth_reference_parameter_count()
        return int(total)

    @torch.no_grad()
    def gate_effectives(self) -> Dict[int, Dict[str, List[Tensor]]]:
        """Collect effective gate values (sigmoid(gate)*mask) per layer/interface."""
        res: Dict[int, Dict[str, List[Tensor]]] = {}
        for idx, blk in enumerate(self.base_vit.blocks):
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrap: _NoTA_qkv_timm = blk.attn.qkv
            if not wrap.rank_gating:
                continue
            layer_state: Dict[str, List[Tensor]] = {'q': [], 'v': []}
            # q
            for j, gate in enumerate(wrap.gates_q):
                if gate is None:
                    continue
                mask = wrap.gate_masks_q[j] if j < len(wrap.gate_masks_q) else None
                eff = torch.sigmoid(gate)
                if mask is not None:
                    eff = eff * mask.to(eff.device)
                layer_state['q'].append(eff)
            # v
            for j, gate in enumerate(wrap.gates_v):
                if gate is None:
                    continue
                mask = wrap.gate_masks_v[j] if j < len(wrap.gate_masks_v) else None
                eff = torch.sigmoid(gate)
                if mask is not None:
                    eff = eff * mask.to(eff.device)
                layer_state['v'].append(eff)
            if len(layer_state['q']) > 0 or len(layer_state['v']) > 0:
                res[idx] = layer_state
        return res

    @torch.no_grad()
    def suggest_global_budget(self, tau: float = 0.5) -> Optional[int]:
        """Suggest a global rank budget K via median of counts(eff>=tau) across interfaces."""
        cand: List[int] = []
        stats = self.gate_effectives()
        if len(stats) == 0:
            return None
        for layer_state in stats.values():
            for eff in layer_state.get('q', []):
                cand.append(int((eff >= tau).sum().item()))
            for eff in layer_state.get('v', []):
                cand.append(int((eff >= tau).sum().item()))
        if len(cand) == 0:
            return None
        t = torch.tensor(cand, dtype=torch.float32)
        med = float(t.median().item())
        return int(round(med))

    def get_param_groups(self, base_lr: float, lr_scale: Optional[Dict[int, float]] = None):
        groups = []
        lr_scale = lr_scale or {}
        # Current-task and historical B can use separate scales.  Older configs
        # remain unified because _beta_curr_lr_scale falls back to the historical
        # scale in the constructor.
        beta_prev_lr_scale = getattr(self, '_beta_prev_lr_scale', 0.1)
        beta_curr_lr_scale = getattr(self, '_beta_curr_lr_scale', beta_prev_lr_scale)
        _LOGGER.debug(
            "H-NoTA B optimizer LR: current=%g (scale=%g), previous=%g (scale=%g), base=%g",
            base_lr * beta_curr_lr_scale,
            beta_curr_lr_scale,
            base_lr * beta_prev_lr_scale,
            beta_prev_lr_scale,
            base_lr,
        )
        # previous-task task-alpha lr scale
        task_alpha_prev_lr_scale = getattr(self, '_task_alpha_prev_lr_scale', 1.0)
        for blk in self.base_vit.blocks:
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            wrap: _NoTA_qkv_timm = blk.attn.qkv
            # per-core G params
            for i in range(wrap.depth):
                scale = float(lr_scale.get(i, 1.0))
                params = [wrap.cores_q[i].G, wrap.cores_v[i].G]
                groups.append({'params': params, 'lr': base_lr * scale})
            # beta params: split current vs previous; current betas often frozen by beta_schedule
            beta_curr_params = []
            if wrap.use_bond_modulation and not wrap.force_identity_bond_modulation:
                for b in wrap.beta_curr_per_core:
                    if b.param.requires_grad:
                        beta_curr_params.append(b.param)
            beta_prev_params = []
            if (
                wrap.use_bond_modulation
                and not wrap.force_identity_bond_modulation
                and wrap.beta_prev_params is not None
            ):
                for ml in wrap.beta_prev_params:
                    for b in ml:
                        if b.param.requires_grad:
                            beta_prev_params.append(b.param)
            gate_params = []
            for g in wrap.gates_q:
                if g is not None:
                    gate_params.append(g)
            for g in wrap.gates_v:
                if g is not None:
                    gate_params.append(g)
            # Current-task B controls task-birth plasticity.
            if len(beta_curr_params) > 0:
                groups.append({
                    'params': beta_curr_params,
                    'lr': base_lr * beta_curr_lr_scale,
                    'weight_decay': 0.0,
                    'group_name': 'B_current',
                })
            # Historical B uses a typically smaller LR and task-birth anchoring.
            if len(beta_prev_params) > 0:
                groups.append({
                    'params': beta_prev_params,
                    'lr': base_lr * beta_prev_lr_scale,
                    'weight_decay': 0.0,
                    'group_name': 'B_previous',
                })
            # gates use base lr
            if len(gate_params) > 0:
                groups.append({'params': gate_params, 'lr': base_lr})
        # Add task-level alpha parameter groups once (shared across layers)
        if (
            getattr(self, '_use_task_alpha', False)
            and not getattr(self, '_force_identity_task_coefficients', False)
        ):
            if self.task_alpha_curr is not None and self.task_alpha_curr.param.requires_grad:
                groups.append({
                    'params': [self.task_alpha_curr.param],
                    'lr': base_lr,
                    'weight_decay': 0.0,
                })
            if self.task_alpha_prev is not None and len(self.task_alpha_prev) > 0:
                prev_params = [m.param for m in self.task_alpha_prev if m.param.requires_grad]
                if len(prev_params) > 0:
                    groups.append({
                        'params': prev_params,
                        'lr': base_lr * task_alpha_prev_lr_scale,
                        'weight_decay': 0.0,
                    })
        return groups

    @torch.no_grad()
    def param_stats(self) -> Dict[str, object]:
        """Lightweight diagnostic for trainable vs frozen params,
        focusing on beta vectors and last core. Helps validate freeze flags.
        """
        total_all = 0
        total_trainable = 0
        num_layers = 0
        lastcore_trainable_total = 0
        lastcore_frozen_total = 0
        per_layer_lastcore: Dict[int, Dict[str, int]] = {}
        for idx, blk in enumerate(self.base_vit.blocks):
            if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                continue
            num_layers += 1
            wrap: _NoTA_qkv_timm = blk.attn.qkv
            # cores
            for i in range(wrap.depth):
                gq = wrap.cores_q[i].G
                gv = wrap.cores_v[i].G
                total_all += gq.numel() + gv.numel()
                if gq.requires_grad:
                    total_trainable += gq.numel()
                if gv.requires_grad:
                    total_trainable += gv.numel()
            # betas (current)
            for i, b in enumerate(wrap.beta_curr_per_core):
                p = getattr(b, 'param', None)
                if p is None:
                    continue
                total_all += p.numel()
                if p.requires_grad:
                    total_trainable += p.numel()
                # last core split
                if i == wrap.depth - 1:
                    if p.requires_grad:
                        lastcore_trainable_total += p.numel()
                    else:
                        lastcore_frozen_total += p.numel()
                    per_layer_lastcore[idx] = {
                        'numel': int(p.numel()),
                        'requires_grad': bool(p.requires_grad),
                        'mean': float(p.detach().float().mean().item()) if p.numel() > 0 else 0.0,
                    }
        return {
            'total_all': int(total_all),
            'total_trainable': int(total_trainable),
            'num_layers': int(num_layers),
            'lastcore_trainable_total': int(lastcore_trainable_total),
            'lastcore_frozen_total': int(lastcore_frozen_total),
            'per_layer_lastcore': per_layer_lastcore,
        }

    def beta_l1_loss(self) -> torch.Tensor:
        """Sum L1 over current-task trainable beta vectors (exclude last core constant)."""
        if not self._use_bond_modulation or self._force_identity_bond_modulation:
            try:
                return torch.zeros((), device=next(self.base_vit.parameters()).device)
            except StopIteration:
                return torch.zeros(())
        total: Optional[torch.Tensor] = None
        try:
            for blk in self.base_vit.blocks:
                if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                    continue
                wrap: _NoTA_qkv_timm = blk.attn.qkv
                for i, b in enumerate(wrap.beta_curr_per_core):
                    if i == wrap.depth - 1:
                        continue  # skip fixed last core
                    if isinstance(b, ParameterVector):
                        v = b.param.view(-1)
                        total = v.abs().sum() if total is None else total + v.abs().sum()
            if total is None:
                return torch.zeros(())
            return total
        except Exception:
            return torch.zeros(())

    def beta_stats(self, eps: float = 1e-4) -> Dict[str, float]:
        """Compute aggregate statistics over current-task beta vectors (excluding fixed last core).
        Returns keys: l1_sum, count, mean_abs, nonzero_count, nonzero_ratio.
        """
        l1_sum = 0.0
        count = 0
        nonzero = 0
        try:
            for blk in self.base_vit.blocks:
                if not isinstance(blk.attn.qkv, _NoTA_qkv_timm):
                    continue
                wrap: _NoTA_qkv_timm = blk.attn.qkv
                for i, b in enumerate(wrap.beta_curr_per_core):
                    if i == wrap.depth - 1:
                        continue
                    try:
                        v_tensor = b.param if hasattr(b, 'param') else torch.as_tensor(b)
                        flat = v_tensor.detach().float().view(-1)
                        l1_sum += float(flat.abs().sum().item())
                        count += flat.numel()
                        nonzero += int((flat.abs() > eps).sum().item())
                    except Exception:
                        continue
        except Exception:
            pass
        mean_abs = (l1_sum / count) if count > 0 else 0.0
        nonzero_ratio = (nonzero / count) if count > 0 else 0.0
        return {
            'l1_sum': l1_sum,
            'count': float(count),
            'mean_abs': mean_abs,
            'nonzero_count': float(nonzero),
            'nonzero_ratio': nonzero_ratio,
        }
