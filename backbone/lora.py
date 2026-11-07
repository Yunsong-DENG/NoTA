import copy
import logging
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer as timm_ViT
from torch import Tensor

from backbone.linears import SimpleLinear


def _weight_tensor(module_or_tensor):
    """Return an adapter weight without registering loaded historical modules."""
    if isinstance(module_or_tensor, torch.Tensor):
        return module_or_tensor
    weight = getattr(module_or_tensor, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Expected a tensor or module with .weight, got {type(module_or_tensor)!r}")
    return weight


def _coefficient_tensor(value, *, device, dtype):
    if hasattr(value, "param"):
        value = value.param
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].to(device=device, dtype=dtype)
    return torch.tensor(float(value), device=device, dtype=dtype)


def _task_adapter_matrix(
    adapter_a,
    adapter_b,
    coefficient,
    *,
    device,
    task_matrix_norm_rescale,
    task_matrix_norm_floor,
    is_previous_task,
    detach_factors=False,
):
    """Build one SD-LoRA task contribution.

    Historical task factors use ||B||_F ||A||_F direction
    normalization.  The current task is unnormalized.  When matrix TaskNorm is
    enabled, both use the matrix Frobenius norm instead.
    """
    a_weight = _weight_tensor(adapter_a).to(device=device)
    b_weight = _weight_tensor(adapter_b).to(device=device)
    if detach_factors:
        a_weight = a_weight.detach()
        b_weight = b_weight.detach()
    raw = torch.matmul(b_weight, a_weight)
    coeff = _coefficient_tensor(coefficient, device=device, dtype=raw.dtype)

    if task_matrix_norm_rescale:
        denom = torch.clamp(raw.norm(p="fro"), min=float(task_matrix_norm_floor))
        raw = raw / denom
    elif is_previous_task:
        # SD-LoRA normalizes historical factors separately.
        raw = raw / (b_weight.norm() * a_weight.norm())
    return raw * coeff


def _global_normalize_matrix(matrix, enabled, tau, epsilon):
    if not enabled:
        return matrix
    denom = torch.clamp(matrix.norm(p="fro"), min=float(epsilon))
    normalized = matrix * (float(tau) / denom)
    # In exact arithmetic the requested formula is already bounded by tau.
    # Large float32 Frobenius reductions can round a value a few ulps above
    # tau, so apply a numerically-no-op projection to make the logged/runtime
    # invariant literal as well.  Three passes cover reduction rounding after
    # the corrective multiplication itself.
    target = torch.nextafter(
        torch.as_tensor(float(tau), device=matrix.device, dtype=matrix.dtype),
        torch.zeros((), device=matrix.device, dtype=matrix.dtype),
    )
    for _ in range(3):
        observed = torch.clamp(normalized.norm(p="fro"), min=float(epsilon))
        normalized = normalized * torch.clamp(target / observed, max=1.0)
    return normalized


def _saved_layer_pair(saved_a, saved_b, layer_index):
    q_index = int(layer_index) * 2
    v_index = q_index + 1
    return (
        (saved_a[q_index], saved_b[q_index]),
        (saved_a[v_index], saved_b[v_index]),
    )


class _LoRA_qkv_timm_train(nn.Module):
    def __init__(self, qkv, linear_a_q, linear_b_q, linear_a_v, linear_b_v, #linear_a_q1, linear_b_q1, linear_a_v1, linear_b_v1,
        task_id, saved_A, saved_B, t_layer_i, rank, scaling_factor, scaling_factor_prev, eval1=False,
        total_norm_rescale=False, total_norm_alpha=1.0, total_norm_floor=1e-12,
        task_matrix_norm_rescale=False, task_matrix_norm_floor=1e-12):
        super().__init__()
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v

        self.scaling_factor = scaling_factor
        self.scaling_factor_prev = scaling_factor_prev

        self.task_id = task_id
        self.qkv = qkv
        self.dim = qkv.in_features
        self.saved_A = saved_A
        self.saved_B = saved_B
        self.t_layer_i = t_layer_i
        self.rank = rank
        self.eval = eval1
        self.total_norm_rescale = bool(total_norm_rescale)
        self.total_norm_alpha = float(total_norm_alpha)
        self.total_norm_floor = float(total_norm_floor)
        self.task_matrix_norm_rescale = bool(task_matrix_norm_rescale)
        self.task_matrix_norm_floor = float(task_matrix_norm_floor)

    def adapter_matrices(self, device=None):
        if device is None:
            device = self.linear_a_q.weight.device
        total_q = None
        total_v = None
        for i in range(self.task_id):
            saved_A_i, saved_B_i = self.saved_A['saved_A_'+str(i)], self.saved_B['saved_B_'+str(i)]
            (a_q, b_q), (a_v, b_v) = _saved_layer_pair(saved_A_i, saved_B_i, self.t_layer_i)
            task_q = _task_adapter_matrix(
                a_q, b_q, self.scaling_factor_prev[i], device=device,
                task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                task_matrix_norm_floor=self.task_matrix_norm_floor,
                is_previous_task=True,
                detach_factors=True,
            )
            task_v = _task_adapter_matrix(
                a_v, b_v, self.scaling_factor_prev[i], device=device,
                task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                task_matrix_norm_floor=self.task_matrix_norm_floor,
                is_previous_task=True,
                detach_factors=True,
            )
            total_q = task_q if total_q is None else total_q + task_q
            total_v = task_v if total_v is None else total_v + task_v

        current_q = _task_adapter_matrix(
            self.linear_a_q, self.linear_b_q, self.scaling_factor[0], device=device,
            task_matrix_norm_rescale=self.task_matrix_norm_rescale,
            task_matrix_norm_floor=self.task_matrix_norm_floor,
            is_previous_task=False,
        )
        current_v = _task_adapter_matrix(
            self.linear_a_v, self.linear_b_v, self.scaling_factor[0], device=device,
            task_matrix_norm_rescale=self.task_matrix_norm_rescale,
            task_matrix_norm_floor=self.task_matrix_norm_floor,
            is_previous_task=False,
        )
        total_q = current_q if total_q is None else total_q + current_q
        total_v = current_v if total_v is None else total_v + current_v
        return total_q, total_v

    def normalized_adapter_matrices(self, device=None):
        raw_q, raw_v = self.adapter_matrices(device=device)
        return (
            _global_normalize_matrix(raw_q, self.total_norm_rescale, self.total_norm_alpha, self.total_norm_floor),
            _global_normalize_matrix(raw_v, self.total_norm_rescale, self.total_norm_alpha, self.total_norm_floor),
        )

    @torch.no_grad()
    def adapter_magnitude_stats(self):
        raw_q, raw_v = self.adapter_matrices()
        norm_q, norm_v = self.normalized_adapter_matrices()
        return {
            "q": {"raw_fro": float(raw_q.norm(p="fro").item()), "normalized_fro": float(norm_q.norm(p="fro").item())},
            "v": {"raw_fro": float(raw_v.norm(p="fro").item()), "normalized_fro": float(norm_v.norm(p="fro").item())},
        }

    def adapter_factor_parameter_count(self):
        count = sum(p.numel() for p in (
            self.linear_a_q.weight, self.linear_b_q.weight,
            self.linear_a_v.weight, self.linear_b_v.weight,
        ))
        for i in range(self.task_id):
            saved_a = self.saved_A['saved_A_'+str(i)]
            saved_b = self.saved_B['saved_B_'+str(i)]
            (a_q, b_q), (a_v, b_v) = _saved_layer_pair(saved_a, saved_b, self.t_layer_i)
            count += sum(_weight_tensor(item).numel() for item in (a_q, b_q, a_v, b_v))
        return int(count)

    def forward(self, x):
        matrix_q, matrix_v = self.normalized_adapter_matrices(device=x.device)
        new_q = F.linear(x, matrix_q)
        new_v = F.linear(x, matrix_v)
        qkv = self.qkv(x) 
        qkv[:, :, : self.dim] += new_q
        qkv[:, :, -self.dim :] += new_v
        return qkv

class _LoRA_qkv_timm_eval(nn.Module):
    """
    In timm it is implemented as
    self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    """
    def __init__(self, task_id, qkv: nn.Module, saved_A, saved_B, t_layer_i, rank, scaling_factor,  scaling_factor_prev, save_file,
        total_norm_rescale=False, total_norm_alpha=1.0, total_norm_floor=1e-12,
        task_matrix_norm_rescale=False, task_matrix_norm_floor=1e-12):
        super().__init__()
        self.task_id = task_id
        self.qkv = qkv
        self.dim = qkv.in_features
        self.saved_A = saved_A
        self.saved_B = saved_B
        self.t_layer_i = t_layer_i
        self.rank = rank

        self.save_file = save_file
        self.total_norm_rescale = bool(total_norm_rescale)
        self.total_norm_alpha = float(total_norm_alpha)
        self.total_norm_floor = float(total_norm_floor)
        self.task_matrix_norm_rescale = bool(task_matrix_norm_rescale)
        self.task_matrix_norm_floor = float(task_matrix_norm_floor)

        fallback = []
        for i in range(self.task_id):
            source = scaling_factor_prev[i] if i < len(scaling_factor_prev) else 0.8
            fallback.append(float(_coefficient_tensor(source, device="cpu", dtype=torch.float32).item()))
        if self.task_id > 0 and len(scaling_factor) > 0:
            fallback[-1] = float(_coefficient_tensor(scaling_factor[0], device="cpu", dtype=torch.float32).item())

        coeffs = torch.tensor(fallback, dtype=torch.float32)
        coeff_path = self.save_file + 'scaling_factor' + str(self.task_id - 1) + '.pt'
        if self.task_id > 0 and os.path.exists(coeff_path):
            loaded = torch.load(coeff_path, map_location="cpu", weights_only=True)
            if isinstance(loaded, torch.Tensor):
                if loaded.dim() == 2 and loaded.shape[0] >= self.task_id and loaded.shape[1] >= self.task_id:
                    coeffs = loaded[self.task_id - 1, :self.task_id].detach().float().clone()
                elif loaded.dim() == 1 and loaded.numel() >= self.task_id:
                    coeffs = loaded[:self.task_id].detach().float().clone()
        self.register_buffer("saved_coefficients", coeffs, persistent=False)

    def adapter_matrices(self, device=None):
        if device is None:
            device = self.qkv.weight.device
        total_q = None
        total_v = None
        for i in range(self.task_id):
            saved_a = self.saved_A['saved_A_'+str(i)]
            saved_b = self.saved_B['saved_B_'+str(i)]
            (a_q, b_q), (a_v, b_v) = _saved_layer_pair(saved_a, saved_b, self.t_layer_i)
            coefficient = self.saved_coefficients[i]
            is_previous = i < self.task_id - 1
            task_q = _task_adapter_matrix(
                a_q, b_q, coefficient, device=device,
                task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                task_matrix_norm_floor=self.task_matrix_norm_floor,
                is_previous_task=is_previous,
                detach_factors=True,
            )
            task_v = _task_adapter_matrix(
                a_v, b_v, coefficient, device=device,
                task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                task_matrix_norm_floor=self.task_matrix_norm_floor,
                is_previous_task=is_previous,
                detach_factors=True,
            )
            total_q = task_q if total_q is None else total_q + task_q
            total_v = task_v if total_v is None else total_v + task_v
        if total_q is None:
            dtype = self.qkv.weight.dtype
            total_q = torch.zeros(self.dim, self.dim, device=device, dtype=dtype)
            total_v = torch.zeros_like(total_q)
        return total_q, total_v

    def normalized_adapter_matrices(self, device=None):
        raw_q, raw_v = self.adapter_matrices(device=device)
        return (
            _global_normalize_matrix(raw_q, self.total_norm_rescale, self.total_norm_alpha, self.total_norm_floor),
            _global_normalize_matrix(raw_v, self.total_norm_rescale, self.total_norm_alpha, self.total_norm_floor),
        )

    @torch.no_grad()
    def adapter_magnitude_stats(self):
        raw_q, raw_v = self.adapter_matrices()
        norm_q, norm_v = self.normalized_adapter_matrices()
        return {
            "q": {"raw_fro": float(raw_q.norm(p="fro").item()), "normalized_fro": float(norm_q.norm(p="fro").item())},
            "v": {"raw_fro": float(raw_v.norm(p="fro").item()), "normalized_fro": float(norm_v.norm(p="fro").item())},
        }

    def adapter_factor_parameter_count(self):
        count = 0
        for i in range(self.task_id):
            saved_a = self.saved_A['saved_A_'+str(i)]
            saved_b = self.saved_B['saved_B_'+str(i)]
            (a_q, b_q), (a_v, b_v) = _saved_layer_pair(saved_a, saved_b, self.t_layer_i)
            count += sum(_weight_tensor(item).numel() for item in (a_q, b_q, a_v, b_v))
        return int(count)

    def forward(self, x):
        matrix_q, matrix_v = self.normalized_adapter_matrices(device=x.device)
        new_q = F.linear(x, matrix_q)
        new_v = F.linear(x, matrix_v)
        qkv = self.qkv(x) 
        qkv[:, :, : self.dim] += new_q
        qkv[:, :, -self.dim :] += new_v
        return qkv
    


class ParameterWrapper(nn.Module):
    def __init__(self, param):
        super(ParameterWrapper, self).__init__()
        self.param = param
    
    def forward(self, x):
        return x * self.param


class LoRA_ViT_timm(nn.Module):
    def __init__(self, vit_model: timm_ViT, r: int, num_classes: int = 0, increment=10, filepath = './', lora_layer=None, eval=False, index=True, cur_task_index=None,
        total_norm_rescale=False, total_norm_alpha=1.0, total_norm_floor=1e-12,
        task_matrix_norm_rescale=False, task_matrix_norm_floor=1e-12,
        use_global_norm=None, global_norm_tau=None, global_norm_epsilon=None,
        inherit_task_coefficients=False, train_history_task_coefficients=True,
        history_coefficient_lr_scale=1.0, coefficient_anchor_lambda=0.0,
        coefficient_weight_decay=0.0, task_coefficient_init=0.8):
        super(LoRA_ViT_timm, self).__init__()

        assert r > 0
        self.rank =r
        self.base_vit = copy.deepcopy(vit_model)
        self.total_norm_rescale = bool(total_norm_rescale if use_global_norm is None else use_global_norm)
        self.total_norm_alpha = float(total_norm_alpha if global_norm_tau is None else global_norm_tau)
        self.total_norm_floor = float(total_norm_floor if global_norm_epsilon is None else global_norm_epsilon)
        if self.total_norm_alpha < 0:
            raise ValueError("global_norm_tau must be non-negative")
        if self.total_norm_floor <= 0:
            raise ValueError("global_norm_epsilon must be positive")
        # Shared flags for adapter configuration and diagnostics.
        self.use_global_norm = self.total_norm_rescale
        self.global_norm_tau = self.total_norm_alpha
        self.global_norm_epsilon = self.total_norm_floor
        self.task_matrix_norm_rescale = bool(task_matrix_norm_rescale)
        self.task_matrix_norm_floor = float(task_matrix_norm_floor)
        self.inherit_task_coefficients = bool(inherit_task_coefficients)
        self.train_history_task_coefficients = bool(train_history_task_coefficients)
        self.history_coefficient_lr_scale = float(history_coefficient_lr_scale)
        self.coefficient_anchor_lambda = float(coefficient_anchor_lambda)
        self.coefficient_weight_decay = float(coefficient_weight_decay)
        self.task_coefficient_init = float(task_coefficient_init)
        if self.history_coefficient_lr_scale < 0:
            raise ValueError("sdlora_history_coefficient_lr_scale must be non-negative")
        if self.coefficient_anchor_lambda < 0:
            raise ValueError("sdlora_coefficient_anchor_lambda must be non-negative")
        if self.coefficient_weight_decay < 0:
            raise ValueError("sdlora_coefficient_weight_decay must be non-negative")
        if self.coefficient_anchor_lambda > 0 and not self.inherit_task_coefficients:
            raise ValueError(
                "sdlora_coefficient_anchor_lambda requires "
                "sdlora_inherit_task_coefficients=true"
            )
        self.save_file = filepath
        self.increment = increment
        if lora_layer:
            self.lora_layer = lora_layer
        else:
            self.lora_layer = list(range(len(vit_model.blocks)))


        self.w_As, self.w_Bs = [], []  # These are linear layers

        
        self.task_id, self.cur_id = 0, 0
        if cur_task_index is not None:
            self.task_id = cur_task_index

        # freeze the saved part
        for param in self.base_vit.parameters():
            param.requires_grad = False


        for param in vit_model.parameters():
            param.requires_grad = False

        saved_lora_A, saved_lora_B = {}, {}
        for i in range(self.task_id):
            file_path = self.save_file+'lora_w_a_'+str(i)+'.pt'
            saved_lora_A['saved_A_'+str(i)] = torch.load(file_path, map_location="cpu", weights_only=False)
            file_path = self.save_file+'lora_w_b_'+str(i)+'.pt'
            saved_lora_B['saved_B_'+str(i)] = torch.load(file_path, map_location="cpu", weights_only=False)

        self._history_task_count = int(self.task_id)
        self._history_coefficient_reference = []
        self._history_coefficient_source = None
        self._last_coefficient_optimizer_ids = set()
        self._last_coefficient_optimizer_weight_decay = {}

        scaling_factor = nn.Parameter(torch.tensor([self.task_coefficient_init], dtype=torch.float32))
        self.wrapped_param = nn.ModuleList([ParameterWrapper(scaling_factor)])
        coefficient_capacity = max(20, self._history_task_count)
        self.wrapped_param_prev = nn.ModuleList([
            ParameterWrapper(
                nn.Parameter(torch.tensor([self.task_coefficient_init], dtype=torch.float32))
            )
            for _ in range(coefficient_capacity)
        ])
        self._initialize_historical_task_coefficients(eval_mode=bool(eval))

        # Do the surgery 
        for t_layer_i, blk in enumerate(vit_model.blocks):
            # If we only want few lora layer instead of all
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)

            self.w_As.append(w_a_linear_q)
            self.w_Bs.append(w_b_linear_q)
            self.w_As.append(w_a_linear_v)
            self.w_Bs.append(w_b_linear_v)

            if not eval:
                blk.attn.qkv = _LoRA_qkv_timm_train(
                    w_qkv_linear, w_a_linear_q, w_b_linear_q, w_a_linear_v, w_b_linear_v, 
                    self.task_id, saved_lora_A, saved_lora_B, t_layer_i, self.rank , self.wrapped_param, self.wrapped_param_prev, eval1=False,
                    total_norm_rescale=self.total_norm_rescale,
                    total_norm_alpha=self.total_norm_alpha,
                    total_norm_floor=self.total_norm_floor,
                    task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                    task_matrix_norm_floor=self.task_matrix_norm_floor,
                )
            else:
                blk.attn.qkv = _LoRA_qkv_timm_eval(
                    self.task_id, w_qkv_linear, saved_lora_A, saved_lora_B, t_layer_i, self.rank,
                    self.wrapped_param, self.wrapped_param_prev, self.save_file,
                    total_norm_rescale=self.total_norm_rescale,
                    total_norm_alpha=self.total_norm_alpha,
                    total_norm_floor=self.total_norm_floor,
                    task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                    task_matrix_norm_floor=self.task_matrix_norm_floor,
                ) 

        self.reset_parameters()
        self.lora_vit = vit_model
        if not eval:
            self.lora_vit.head = torch.nn.Identity()
        else:
            self.reset_lora_vit_head()



    def reset_lora_vit_head(self):
        task_incremental = self.increment
        device = next(self.lora_vit.parameters()).device
        self.lora_vit.head = self.generate_fc(self.dim, self.task_id * task_incremental).to(device)
        temp_weights = torch.load(
            self.save_file+'CLs_weight'+str(self.task_id-1)+'.pt', map_location=device, weights_only=True
        )
        temp_bias = torch.load(
            self.save_file+'CLs_bias'+str(self.task_id-1)+'.pt', map_location=device, weights_only=True
        )
        with torch.no_grad():
            self.lora_vit.head.weight.copy_(temp_weights)
            self.lora_vit.head.bias.copy_(temp_bias)


    # This part is only used during the evaluation
    def reset(self, eval=False):
        self.__init__(
            self.base_vit,
            self.rank,
            increment=self.increment,
            filepath=self.save_file,
            lora_layer=self.lora_layer,
            eval=eval,
            index=False,
            cur_task_index=self.task_id,
            task_matrix_norm_rescale=self.task_matrix_norm_rescale,
            task_matrix_norm_floor=self.task_matrix_norm_floor,
            use_global_norm=self.use_global_norm,
            global_norm_tau=self.global_norm_tau,
            global_norm_epsilon=self.global_norm_epsilon,
            inherit_task_coefficients=self.inherit_task_coefficients,
            train_history_task_coefficients=self.train_history_task_coefficients,
            history_coefficient_lr_scale=self.history_coefficient_lr_scale,
            coefficient_anchor_lambda=self.coefficient_anchor_lambda,
            coefficient_weight_decay=self.coefficient_weight_decay,
            task_coefficient_init=self.task_coefficient_init,
        )

    def _initialize_historical_task_coefficients(self, eval_mode=False):
        """Restore the previous stage's coefficient row for optional continuity."""
        history_count = self._history_task_count
        values = [self.task_coefficient_init] * history_count
        source = None
        if self.inherit_task_coefficients and history_count > 0:
            source = os.path.join(
                self.save_file, f"scaling_factor{history_count - 1}.pt"
            )
            if not os.path.isfile(source):
                raise FileNotFoundError(
                    "SD-LoRA coefficient continuity requires the previous-stage "
                    f"checkpoint: {source}"
                )
            saved = torch.load(source, map_location="cpu", weights_only=True)
            if not isinstance(saved, torch.Tensor):
                raise TypeError(f"Expected a tensor coefficient checkpoint, got {type(saved)!r}")
            if saved.dim() == 2:
                if saved.shape[0] < history_count or saved.shape[1] < history_count:
                    raise ValueError(
                        f"{source} has shape {tuple(saved.shape)}, but stage "
                        f"{history_count} requires at least ({history_count}, {history_count})"
                    )
                row = saved[history_count - 1, :history_count]
            elif saved.dim() == 1:
                if saved.numel() < history_count:
                    raise ValueError(
                        f"{source} has {saved.numel()} values, but stage "
                        f"{history_count} requires {history_count}"
                    )
                row = saved[:history_count]
            else:
                raise ValueError(
                    f"{source} must contain a 1D/2D coefficient tensor, got "
                    f"shape {tuple(saved.shape)}"
                )
            row = row.detach().to(dtype=torch.float32, device="cpu")
            if not torch.isfinite(row).all():
                raise ValueError(f"{source} contains non-finite task coefficients")
            values = [float(value) for value in row.tolist()]
            self._history_coefficient_source = source

        with torch.no_grad():
            for index, value in enumerate(values):
                self.wrapped_param_prev[index].param.fill_(float(value))
        self._history_coefficient_reference = list(values)

        for index, wrapper in enumerate(self.wrapped_param_prev):
            active = index < history_count
            if not self.inherit_task_coefficients and not eval_mode:
                # Without coefficient inheritance, inactive slots remain in
                # the optimizer but receive no gradient.
                wrapper.param.requires_grad = True
            else:
                wrapper.param.requires_grad = bool(
                    active and self.train_history_task_coefficients and not eval_mode
                )
        self.wrapped_param[0].param.requires_grad = not eval_mode

        if source is not None:
            logging.info(
                "Restored %d SD-LoRA historical task coefficients from %s: %s",
                history_count,
                source,
                [round(value, 6) for value in values],
            )

    def coefficient_parameters(self):
        """Return current/history coefficient parameters without inactive slots."""
        current = [self.wrapped_param[0].param]
        history = [
            self.wrapped_param_prev[index].param
            for index in range(self._history_task_count)
        ]
        return {"current": current, "history": history}

    def coefficient_anchor_loss(self):
        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        total = torch.zeros((), device=device)
        if self.coefficient_anchor_lambda <= 0:
            return total
        for index in range(self._history_task_count):
            param = self.wrapped_param_prev[index].param
            if not param.requires_grad:
                continue
            reference = torch.full_like(
                param, float(self._history_coefficient_reference[index])
            )
            total = total + self.coefficient_anchor_lambda * torch.sum(
                (param - reference) ** 2
            )
        return total

    def record_coefficient_optimizer(self, optimizer):
        optimizer_ids = set()
        weight_decay_by_id = {}
        for group in getattr(optimizer, "param_groups", []):
            weight_decay = float(group.get("weight_decay", 0.0))
            for param in group.get("params", []):
                optimizer_ids.add(id(param))
                weight_decay_by_id[id(param)] = weight_decay
        self._last_coefficient_optimizer_ids = optimizer_ids
        self._last_coefficient_optimizer_weight_decay = weight_decay_by_id
        self.assert_coefficient_state()

    def coefficient_state(self):
        parameters = self.coefficient_parameters()
        entries = []
        for kind, params in parameters.items():
            for index, param in enumerate(params):
                entries.append({
                    "name": f"{kind}_{index}",
                    "kind": kind,
                    "value": float(param.detach().reshape(-1)[0].cpu().item()),
                    "requires_grad": bool(param.requires_grad),
                    "in_optimizer": (
                        None
                        if not self._last_coefficient_optimizer_ids
                        else id(param) in self._last_coefficient_optimizer_ids
                    ),
                    "weight_decay": self._last_coefficient_optimizer_weight_decay.get(
                        id(param)
                    ),
                    "anchor_reference": (
                        float(self._history_coefficient_reference[index])
                        if kind == "history"
                        else None
                    ),
                })
        return {
            "alpha_values": [
                entry["value"] for entry in entries if entry["kind"] == "history"
            ] + [entries[0]["value"]],
            "entries": entries,
            "inherit_task_coefficients": self.inherit_task_coefficients,
            "history_coefficient_source": self._history_coefficient_source,
            "coefficient_anchor_lambda": self.coefficient_anchor_lambda,
        }

    def assert_coefficient_state(self):
        errors = []
        state = self.coefficient_state()
        for entry in state["entries"]:
            if not math.isfinite(entry["value"]):
                errors.append(f"{entry['name']} is non-finite")
            if entry["kind"] == "history":
                # ``train_history_task_coefficients`` belongs to the opt-in
                # continuity mode.  With continuity disabled, retain and audit
                # the upstream behavior in which all coefficient slots are
                # optimizer-visible (inactive slots simply receive no grad).
                expected_trainable = (
                    self.train_history_task_coefficients
                    if self.inherit_task_coefficients
                    else True
                )
                if entry["requires_grad"] != expected_trainable:
                    errors.append(
                        f"{entry['name']} requires_grad={entry['requires_grad']}, "
                        f"expected {expected_trainable}"
                    )
            if entry["requires_grad"] and entry["in_optimizer"] is False:
                errors.append(f"{entry['name']} is missing from optimizer")
            if entry["requires_grad"] and entry["weight_decay"] is not None:
                if float(entry["weight_decay"]) != self.coefficient_weight_decay:
                    errors.append(
                        f"{entry['name']} weight_decay={entry['weight_decay']}, "
                        f"expected {self.coefficient_weight_decay}"
                    )
        if (
            self.inherit_task_coefficients
            and self._history_task_count > 0
            and self._history_coefficient_source is None
        ):
            errors.append("historical coefficient checkpoint was not restored")
        if errors:
            raise RuntimeError("SD-LoRA coefficient state check failed: " + "; ".join(errors))
        return {"ok": True, **state}

    def reset_parameters(self) -> None:
        # if self.task_id ==0: 
            for w_A in self.w_As:
                nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
                # nn.init.kaiming_uniform_(w_A.linear_b_q.weight, a=math.sqrt(5) )
            for w_B in self.w_Bs:
                nn.init.zeros_(w_B.weight)


    def save_wrap_param(self, filename):
        if not os.path.exists(filename):
            os.makedirs(filename)

        cur_idx = self.task_id - 1
        prev_path = filename + 'scaling_factor' + str(cur_idx - 1) + '.pt'
        if self.task_id == 1 or not os.path.exists(prev_path):
            size = max(20, self.task_id)
            scaling_param = torch.zeros(size, size)
        else:
            scaling_param = torch.load(prev_path, map_location="cpu", weights_only=True)
            if scaling_param.dim() != 2:
                size = max(20, self.task_id)
                scaling_param = torch.zeros(size, size)
            elif scaling_param.shape[0] < self.task_id or scaling_param.shape[1] < self.task_id:
                new_size = max(int(scaling_param.shape[0]), int(scaling_param.shape[1]), self.task_id)
                expanded = torch.zeros(new_size, new_size, dtype=scaling_param.dtype)
                expanded[:scaling_param.shape[0], :scaling_param.shape[1]] = scaling_param
                scaling_param = expanded
        i = self.task_id-1
        scaling_param = scaling_param.detach().clone().to(dtype=torch.float32)
        with torch.no_grad():
            for j in range(i+1):
                if j == i:
                    val = float(self.wrapped_param[0].param.detach().view(-1)[0].cpu().item())
                else:
                    val = float(self.wrapped_param_prev[j].param.detach().view(-1)[0].cpu().item())
                scaling_param[i, j] = val
        torch.save(scaling_param, filename + 'scaling_factor'+str(self.task_id-1)+'.pt')
        
    def save_lora_parameters(self, filename: str, task_id) -> None:
        self.task_id += 1
        if not os.path.exists(filename):
           os.makedirs(filename)
        torch.save(self.w_As, filename + 'lora_w_a_'+str(task_id)+'.pt')
        torch.save(self.w_Bs, filename + 'lora_w_b_'+str(task_id)+'.pt')

    def generate_fc(self, in_dim, out_dim):
        fc = SimpleLinear(in_dim, out_dim)
        return fc

    def load_eval_vit(self):
        self.lora_vit = copy.deepcopy(self.base_vit)
        saved_lora_A, saved_lora_B = {}, {}
        for i in range(self.task_id):
            file_path = self.save_file+'lora_w_a_'+str(i)+'.pt'
            saved_lora_A['saved_A_'+str(i)] = torch.load(file_path, map_location="cpu", weights_only=False)
            file_path = self.save_file+'lora_w_b_'+str(i)+'.pt'
            saved_lora_B['saved_B_'+str(i)] = torch.load(file_path, map_location="cpu", weights_only=False)

        # for param in self.eval_vit.parameters():
        for param in self.lora_vit.parameters():
            param.requires_grad = False
        
        # for t_layer_i, blk in enumerate(self.eval_vit.blocks):
        for t_layer_i, blk in enumerate(self.lora_vit.blocks):
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            blk.attn.qkv = _LoRA_qkv_timm_eval(
                self.task_id, w_qkv_linear, saved_lora_A, saved_lora_B, t_layer_i, self.rank,
                self.wrapped_param, self.wrapped_param_prev, self.save_file,
                total_norm_rescale=self.total_norm_rescale,
                total_norm_alpha=self.total_norm_alpha,
                total_norm_floor=self.total_norm_floor,
                task_matrix_norm_rescale=self.task_matrix_norm_rescale,
                task_matrix_norm_floor=self.task_matrix_norm_floor,
            )    
        self.reset_lora_vit_head()

    @torch.no_grad()
    def adapter_magnitude_stats(self):
        modules = {}
        raw_sq = 0.0
        normalized_sq = 0.0
        for layer_index, block in enumerate(self.lora_vit.blocks):
            wrapper = block.attn.qkv
            if not hasattr(wrapper, "adapter_magnitude_stats"):
                continue
            layer_stats = wrapper.adapter_magnitude_stats()
            for branch in ("q", "v"):
                values = dict(layer_stats[branch])
                modules[f"block_{layer_index}.{branch}"] = values
                raw_sq += values["raw_fro"] ** 2
                normalized_sq += values["normalized_fro"] ** 2
        phi_raw = math.sqrt(raw_sq)
        phi_normalized = math.sqrt(normalized_sq)
        return {
            "modules": modules,
            "phi_raw": phi_raw,
            "phi_normalized": phi_normalized,
            "global_norm_enabled": self.use_global_norm,
            "global_norm_tau": self.global_norm_tau,
            "global_norm_epsilon": self.global_norm_epsilon,
        }

    def stored_adapter_parameter_count(self):
        """Count represented A/B factors and the effective coefficient vector."""
        wrappers = []
        for block in self.lora_vit.blocks:
            wrapper = block.attn.qkv
            if hasattr(wrapper, "adapter_factor_parameter_count"):
                wrappers.append(wrapper)
        if not wrappers:
            return 0
        factor_count = sum(wrapper.adapter_factor_parameter_count() for wrapper in wrappers)
        first = wrappers[0]
        coefficient_count = first.task_id + (1 if isinstance(first, _LoRA_qkv_timm_train) else 0)
        return int(factor_count + coefficient_count)

    def compute_ortho_loss(self):
        device = self.w_As[0].weight.device if self.w_As else next(self.parameters()).device
        loss = torch.tensor(0.0, device=device)
        for i in range(self.task_id):
            file_path = self.save_file+'lora_w_a_'+str(i)+'.pt'
            if os.path.exists(file_path):
                w_As = torch.load(file_path, map_location=device, weights_only=False)
                num_layer = len(self.w_As)
                for j in range(num_layer):
                    temp = torch.matmul(w_As[j].weight.to(self.w_As[j].weight.device), self.w_As[j].weight.t())
                    temp = torch.sum(torch.square(temp))
                    loss = loss.to(self.w_As[j].weight.device)
                    loss += temp
        return loss
    
    def forward(self, x: Tensor, loss= False, eval=False) -> Tensor:
        if eval:
            self.reset(eval=True)
            return self.lora_vit(x)
        elif loss:
            loss = self.compute_ortho_loss()
            return self.lora_vit(x), loss
        else:
            return self.lora_vit(x)
