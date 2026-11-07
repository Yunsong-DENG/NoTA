from __future__ import annotations

import copy
import os

import timm
import torch
from torch import nn

from backbone.NoTA import H_MPO_ViT_timm
from backbone.linears import SimpleLinear
from backbone.lora import LoRA_ViT_timm


def get_backbone(args: dict, pretrained: bool = False) -> nn.Module:
    """Build the configured frozen ViT with an H-NoTA or SD-LoRA adapter."""
    name = str(args["backbone_type"]).lower()
    use_dino_pretrain = bool(args.get("use_dino_pretrain", False))
    load_pretrained = bool(args.get("pretrained", pretrained))

    if name in {"pretrained_vit_b16_224", "vit_base_patch16_224"}:
        timm_name = (
            "vit_base_patch16_224_dino"
            if use_dino_pretrain
            else "vit_base_patch16_224"
        )
        base = timm.create_model(timm_name, pretrained=load_pretrained, num_classes=0)
        rank = int(args.get("sdlora_rank", args.get("rank", 10)))
        model = LoRA_ViT_timm(
            vit_model=base.eval(),
            r=rank,
            num_classes=10,
            increment=int(args["increment"]),
            filepath=str(args["filepath"]),
            task_matrix_norm_rescale=bool(
                args.get("sdlora_task_matrix_norm_rescale", False)
            ),
            task_matrix_norm_floor=float(
                args.get("sdlora_task_matrix_norm_floor", 1e-12)
            ),
            use_global_norm=bool(
                args.get(
                    "use_global_norm",
                    args.get("sdlora_total_norm_rescale", False),
                )
            ),
            global_norm_tau=float(
                args.get("global_norm_tau", args.get("sdlora_total_norm_alpha", 1.0))
            ),
            global_norm_epsilon=float(
                args.get(
                    "global_norm_epsilon",
                    args.get("sdlora_total_norm_floor", 1e-12),
                )
            ),
            inherit_task_coefficients=bool(
                args.get("sdlora_inherit_task_coefficients", False)
            ),
            train_history_task_coefficients=bool(
                args.get("sdlora_train_history_task_coefficients", True)
            ),
            history_coefficient_lr_scale=float(
                args.get("sdlora_history_coefficient_lr_scale", 1.0)
            ),
            coefficient_anchor_lambda=float(
                args.get("sdlora_coefficient_anchor_lambda", 0.0)
            ),
            coefficient_weight_decay=float(
                args.get("sdlora_coefficient_weight_decay", 0.0)
            ),
            task_coefficient_init=float(
                args.get("sdlora_task_coefficient_init", 0.8)
            ),
        )
        model.out_dim = int(getattr(base, "num_features", 768))
        return model

    if name in {"vit_base_patch16_224_nota", "vit_large_patch16_224_nota"}:
        if use_dino_pretrain:
            if name == "vit_large_patch16_224_nota":
                raise NotImplementedError(
                    "DINO pretraining is configured only for ViT-Base."
                )
            timm_name = "vit_base_patch16_224_dino"
        else:
            timm_name = (
                "vit_large_patch16_224"
                if name == "vit_large_patch16_224_nota"
                else "vit_base_patch16_224"
            )
        base = timm.create_model(timm_name, pretrained=load_pretrained, num_classes=0)

        legacy_norm = bool(args.get("NoTA_norm_rescale", False))
        task_norm = bool(args.get("NoTA_task_norm_rescale", legacy_norm))
        global_norm = bool(
            args.get(
                "use_global_norm",
                args.get("NoTA_total_norm_rescale", legacy_norm),
            )
        )
        alpha_norm_floor = float(args.get("NoTA_alpha_norm_floor", 0.0))
        coefficient_weight_decay = float(
            args.get("NoTA_coefficient_weight_decay", 0.0)
        )
        if coefficient_weight_decay != 0.0:
            raise ValueError("H-NoTA alpha/B coefficients must use zero weight decay.")

        beta_curr_scale = args.get("NoTA_beta_curr_lr_scale")
        task_alpha_init_t0 = args.get("NoTA_task_alpha_init_t0")
        return H_MPO_ViT_timm(
            vit_model=base.eval(),
            mpo_rank=int(args.get("NoTA_rank", 4)),
            mpo_depth=int(args.get("NoTA_depth", 3)),
            dims=args.get("NoTA_dims"),
            increment=int(args["increment"]),
            filepath=str(args["filepath"]),
            num_classes=0,
            cur_task_index=int(args.get("cur_task_index", 0)),
            eval=False,
            policy=args.get("NoTA_policy", "all"),
            k_freeze=int(args.get("NoTA_k_freeze", 0)),
            task_norm_rescale=task_norm,
            total_norm_rescale=global_norm,
            alpha=float(args.get("global_norm_tau", args.get("NoTA_alpha", 1.0))),
            alpha_norm_floor=alpha_norm_floor,
            global_norm_epsilon=float(
                args.get("global_norm_epsilon", alpha_norm_floor)
            ),
            coarse_cores=args.get("NoTA_coarse_cores"),
            fine_cores=args.get("NoTA_fine_cores"),
            beta_prev_trainable=bool(args.get("NoTA_beta_prev_trainable", False)),
            beta_prev_lambda=float(args.get("NoTA_beta_prev_lambda", 0.0)),
            beta_prev_lr_scale=float(args.get("NoTA_beta_prev_lr_scale", 0.1)),
            beta_curr_lr_scale=(
                None if beta_curr_scale is None else float(beta_curr_scale)
            ),
            beta_anchor_reference=str(
                args.get("NoTA_beta_anchor_reference", "previous_stage")
            ),
            rank_gating=bool(args.get("NoTA_rank_gating", False)),
            gate_reg=float(args.get("NoTA_gate_reg", 0.0)),
            global_rank_budget=args.get("NoTA_global_rank_budget"),
            coarse_first=bool(args.get("NoTA_coarse_first", False)),
            current_task_boost=float(args.get("NoTA_current_task_boost", 1.0)),
            zero_last_core_init=bool(args.get("NoTA_zero_last_core_init", False)),
            beta_use_norm=bool(args.get("NoTA_beta_use_norm", False)),
            zero_last_core_init_t0_only=bool(
                args.get("NoTA_zero_last_core_init_t0_only", False)
            ),
            init_last_core_from_prev=bool(
                args.get("NoTA_init_last_core_from_prev", False)
            ),
            freeze_current_beta=bool(args.get("NoTA_freeze_current_beta", False)),
            freeze_current_beta_t0_only=bool(
                args.get("NoTA_freeze_current_beta_t0_only", False)
            ),
            freeze_last_core_beta=bool(args.get("NoTA_freeze_last_core_beta", True)),
            freeze_current_alpha=bool(args.get("NoTA_freeze_current_alpha", False)),
            finalize_current_beta_after_task=bool(
                args.get("NoTA_finalize_current_beta_after_task", False)
            ),
            task_alpha=bool(args.get("NoTA_task_alpha", False)),
            task_alpha_init=float(args.get("NoTA_task_alpha_init", 0.8)),
            task_alpha_init_t0=(
                None if task_alpha_init_t0 is None else float(task_alpha_init_t0)
            ),
            task_alpha_prev_trainable=bool(
                args.get("NoTA_task_alpha_prev_trainable", True)
            ),
            task_alpha_prev_lr_scale=float(
                args.get("NoTA_task_alpha_prev_lr_scale", 1.0)
            ),
            task_alpha_prev_lambda=float(
                args.get("NoTA_task_alpha_prev_lambda", 0.0)
            ),
            task_alpha_curr_lambda=float(
                args.get("NoTA_task_alpha_curr_lambda", 0.0)
            ),
            reset_prev_coeff_each_task=bool(
                args.get("NoTA_reset_prev_coeff_each_task", False)
            ),
            reset_prev_coeff_value=float(args.get("NoTA_reset_prev_coeff_value", 1.0)),
            use_task_coefficients=args.get("use_task_coefficients"),
            train_task_coefficients=args.get("train_task_coefficients"),
            use_bond_modulation=args.get("use_bond_modulation"),
            train_bond_modulation=args.get("train_bond_modulation"),
            use_coefficient_anchoring=args.get("use_coefficient_anchoring"),
            after_t0_mode=str(args.get("NoTA_after_t0_mode", "normal")),
            task_norm_mode=args.get("NoTA_task_norm_mode"),
            factor_norm_epsilon=float(args.get("NoTA_factor_norm_epsilon", 1e-12)),
        )

    raise NotImplementedError(
        f"Unsupported backbone {args['backbone_type']!r}; this release includes only "
        "SD-LoRA ViT-Base and H-NoTA ViT-Base/Large."
    )


class BaseNet(nn.Module):
    def __init__(self, args: dict, pretrained: bool):
        super().__init__()
        self.backbone = get_backbone(args, pretrained)
        self.fc: nn.Module | None = None

    @property
    def feature_dim(self) -> int:
        return int(self.backbone.out_dim)

    def extract_vector(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> dict:
        features = self.backbone(x)
        if self.fc is None:
            raise RuntimeError("Classifier has not been initialized; call update_fc first.")
        output = self.fc(features)
        output["features"] = features
        return output

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for parameter in self.parameters():
            parameter.requires_grad = False
        return self.eval()


class IncrementalNet(BaseNet):
    def save_fc(self, directory: str, task_id: int) -> None:
        if self.fc is None:
            raise RuntimeError("Cannot save an uninitialized classifier.")
        os.makedirs(directory, exist_ok=True)
        torch.save(
            self.fc.weight.detach(),
            os.path.join(directory, f"CLs_weight{task_id}.pt"),
        )
        torch.save(
            self.fc.bias.detach(),
            os.path.join(directory, f"CLs_bias{task_id}.pt"),
        )

    def update_fc(self, nb_classes: int) -> None:
        new_fc = self.generate_fc(self.feature_dim, int(nb_classes))
        if self.fc is not None:
            old_outputs = int(self.fc.out_features)
            with torch.no_grad():
                new_fc.weight[:old_outputs].copy_(self.fc.weight)
                new_fc.bias[:old_outputs].copy_(self.fc.bias)
        self.fc = new_fc

    @staticmethod
    def generate_fc(in_dim: int, out_dim: int) -> SimpleLinear:
        return SimpleLinear(in_dim, out_dim)
