import logging
import os
from typing import Optional

import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from utils.inc_net import IncrementalNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from utils.logger import create_logger

import timm
from backbone.NoTA import H_MPO_ViT_timm

_LOGGER = logging.getLogger(__name__)

num_workers = 8


class Learner(BaseLearner):
    """H-NoTA learner with configurable MPO rank, depth, and freezing policy."""

    def __init__(self, args):
        super().__init__(args)
        self._network = IncrementalNet(args, True)

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_classes)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes), source="train", mode="train",
        )
        loader_workers = max(0, int(self.args.get("num_workers", num_workers)))
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.args["batch_size"],
            shuffle=True,
            num_workers=loader_workers,
        )
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.args["batch_size"],
            shuffle=False,
            num_workers=loader_workers,
        )

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._train(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def update_network(self, index=True):
        # Keep unmanaged runs in separate prefix directories.
        def _resolve_save_dir(args):
            base = str(args.get('filepath', './'))
            prefix = str(args.get('prefix', 'exp'))
            if bool(args.get('managed_run', False)):
                return base
            path = base.replace('{prefix}', prefix)
            try:
                if '{prefix}' not in base:
                    bn = os.path.basename(os.path.normpath(path))
                    if bn != prefix:
                        path = os.path.join(path, prefix)
            except Exception:
                path = os.path.join(base, prefix)
            return path

        save_dir = _resolve_save_dir(self.args)
        # Choose base or large ViT according to args["backbone_type"]
        bb = str(self.args.get('backbone_type', 'vit_base_patch16_224_NoTA')).lower()
        use_dino_pretrain = bool(self.args.get('use_dino_pretrain', False))
        if use_dino_pretrain:
            if bb == "vit_large_patch16_224_nota":
                raise NotImplementedError("DINO pretrain is only configured for ViT-Base in NoTA. Please use vit_base_patch16_224_NoTA.")
            timm_name = "vit_base_patch16_224_dino"
        else:
            timm_name = "vit_large_patch16_224" if bb == "vit_large_patch16_224_nota" else "vit_base_patch16_224"
        base_vit = timm.create_model(
            timm_name,
            pretrained=bool(self.args.get('pretrained', True)),
            num_classes=0,
        )

        policy = self.args.get('NoTA_policy', 'all')
        k_freeze = self.args.get('NoTA_k_freeze', 0)
        legacy_norm_rescale = bool(self.args.get('NoTA_norm_rescale', False))
        task_norm_rescale = bool(self.args.get('NoTA_task_norm_rescale', legacy_norm_rescale))
        task_norm_mode = self.args.get('NoTA_task_norm_mode')
        factor_norm_epsilon = float(
            self.args.get('NoTA_factor_norm_epsilon', 1e-12)
        )
        total_norm_rescale = bool(
            self.args.get(
                'use_global_norm',
                self.args.get('NoTA_total_norm_rescale', legacy_norm_rescale),
            )
        )
        alpha = float(self.args.get('global_norm_tau', self.args.get('NoTA_alpha', 1.0)))
        alpha_norm_floor = float(self.args.get('NoTA_alpha_norm_floor', 0.0))
        global_norm_epsilon = float(
            self.args.get('global_norm_epsilon', alpha_norm_floor)
        )
        coarse_cores = self.args.get('NoTA_coarse_cores')
        fine_cores = self.args.get('NoTA_fine_cores')
        beta_prev_trainable = self.args.get('NoTA_beta_prev_trainable', False)
        beta_prev_lambda = self.args.get('NoTA_beta_prev_lambda', 0.0)
        beta_prev_lr_scale = float(self.args.get('NoTA_beta_prev_lr_scale', 0.1))
        beta_curr_lr_scale_arg = self.args.get('NoTA_beta_curr_lr_scale')
        beta_curr_lr_scale = (
            None if beta_curr_lr_scale_arg is None else float(beta_curr_lr_scale_arg)
        )
        coefficient_weight_decay = float(
            self.args.get('NoTA_coefficient_weight_decay', 0.0)
        )
        if coefficient_weight_decay != 0.0:
            raise ValueError(
                "H-NoTA alpha/B coefficients must use "
                "NoTA_coefficient_weight_decay=0.0"
            )
        beta_anchor_reference = str(
            self.args.get('NoTA_beta_anchor_reference', 'previous_stage')
        )
        rank_gating = self.args.get('NoTA_rank_gating', False)
        gate_reg = self.args.get('NoTA_gate_reg', 0.0)
        global_rank_budget = self.args.get('NoTA_global_rank_budget')
        coarse_first = self.args.get('NoTA_coarse_first', False)
        current_task_boost = float(self.args.get('NoTA_current_task_boost', 1.0))
        dims = self.args.get('NoTA_dims')
        beta_use_norm = bool(self.args.get('NoTA_beta_use_norm', False))
        freeze_last_core_beta = bool(self.args.get('NoTA_freeze_last_core_beta', True))
        task_alpha = bool(self.args.get('NoTA_task_alpha', False))
        task_alpha_init = float(self.args.get('NoTA_task_alpha_init', 0.8))
        task_alpha_init_t0 = self.args.get('NoTA_task_alpha_init_t0')
        task_alpha_prev_trainable = bool(self.args.get('NoTA_task_alpha_prev_trainable', True))
        task_alpha_prev_lr_scale = float(self.args.get('NoTA_task_alpha_prev_lr_scale', 1.0))
        task_alpha_prev_lambda = float(self.args.get('NoTA_task_alpha_prev_lambda', 0.0))
        task_alpha_curr_lambda = float(self.args.get('NoTA_task_alpha_curr_lambda', 0.0))
        reset_prev_coeff_each_task = bool(self.args.get('NoTA_reset_prev_coeff_each_task', False))
        reset_prev_coeff_value = float(self.args.get('NoTA_reset_prev_coeff_value', 0.8))
        # Coefficient freezing and post-task finalization.
        freeze_current_beta = bool(self.args.get('NoTA_freeze_current_beta', False))
        freeze_current_beta_t0_only = bool(self.args.get('NoTA_freeze_current_beta_t0_only', False))
        freeze_current_alpha = bool(self.args.get('NoTA_freeze_current_alpha', False))
        finalize_current_beta_after_task = bool(self.args.get('NoTA_finalize_current_beta_after_task', False))
        use_task_coefficients = self.args.get('use_task_coefficients')
        train_task_coefficients = self.args.get('train_task_coefficients')
        use_bond_modulation = self.args.get('use_bond_modulation')
        train_bond_modulation = self.args.get('train_bond_modulation')
        use_coefficient_anchoring = self.args.get('use_coefficient_anchoring')

        NoTA_model = H_MPO_ViT_timm(
            vit_model=base_vit.eval(),
            mpo_rank=self.args.get('NoTA_rank', 4),
            mpo_depth=self.args.get('NoTA_depth', 3),
            dims=dims,
            increment=self.args['increment'],
            filepath=save_dir,
            num_classes=0,
            cur_task_index=self._cur_task,
            eval=False,
            policy=policy,
            k_freeze=k_freeze,
            task_norm_rescale=task_norm_rescale,
            total_norm_rescale=total_norm_rescale,
            alpha=alpha,
            alpha_norm_floor=alpha_norm_floor,
            global_norm_epsilon=global_norm_epsilon,
            coarse_cores=coarse_cores,
            fine_cores=fine_cores,
            beta_prev_trainable=beta_prev_trainable,
            beta_prev_lambda=beta_prev_lambda,
            beta_prev_lr_scale=beta_prev_lr_scale,
            beta_curr_lr_scale=beta_curr_lr_scale,
            beta_anchor_reference=beta_anchor_reference,
            rank_gating=rank_gating,
            gate_reg=gate_reg,
            global_rank_budget=global_rank_budget,
            coarse_first=coarse_first,
            current_task_boost=current_task_boost,
            zero_last_core_init=bool(self.args.get('NoTA_zero_last_core_init', False)),
            zero_last_core_init_t0_only=bool(
                self.args.get('NoTA_zero_last_core_init_t0_only', False)
            ),
            init_last_core_from_prev=bool(
                self.args.get('NoTA_init_last_core_from_prev', False)
            ),
            beta_use_norm=beta_use_norm,
            freeze_current_beta=freeze_current_beta,
            freeze_current_beta_t0_only=freeze_current_beta_t0_only,
            freeze_last_core_beta=freeze_last_core_beta,
            freeze_current_alpha=freeze_current_alpha,
            finalize_current_beta_after_task=finalize_current_beta_after_task,
            task_alpha=task_alpha,
            task_alpha_init=task_alpha_init,
            task_alpha_init_t0=(None if task_alpha_init_t0 is None else float(task_alpha_init_t0)),
            task_alpha_prev_trainable=task_alpha_prev_trainable,
            task_alpha_prev_lr_scale=task_alpha_prev_lr_scale,
            task_alpha_prev_lambda=task_alpha_prev_lambda,
            task_alpha_curr_lambda=task_alpha_curr_lambda,
            reset_prev_coeff_each_task=reset_prev_coeff_each_task,
            reset_prev_coeff_value=reset_prev_coeff_value,
            use_task_coefficients=use_task_coefficients,
            train_task_coefficients=train_task_coefficients,
            use_bond_modulation=use_bond_modulation,
            train_bond_modulation=train_bond_modulation,
            use_coefficient_anchoring=use_coefficient_anchoring,
            # Ablation mode for tasks after task 0.
            after_t0_mode=str(self.args.get('NoTA_after_t0_mode', 'normal')),
            task_norm_mode=task_norm_mode,
            factor_norm_epsilon=factor_norm_epsilon,
        )

        # Pass beta_use_norm through to control whether to use norm-based betas (default False)
        NoTA_model._beta_use_norm = beta_use_norm
        return NoTA_model

    def _build_optimizer(self, params, stage: str = 'update'):
        """Construct optimizer and scheduler according to configuration."""
        opt_name = str(self.args.get('optimizer', 'sgd')).lower()
        if stage == 'init':
            base_lr = float(self.args.get('init_lr', 0.0))
            default_wd = float(self.args.get('init_weight_decay', 0.0))
            total_epochs = int(self.args.get('init_epoch', 1))
            milestones = self.args.get('init_milestones', [])
            decay = float(self.args.get('init_lr_decay', 0.1))
        else:
            base_lr = float(self.args.get('lrate', 0.0))
            default_wd = float(self.args.get('weight_decay', 0.0))
            total_epochs = int(self.args.get('epochs', 1))
            milestones = self.args.get('milestones', [])
            decay = float(self.args.get('lrate_decay', 0.1))

        momentum = float(self.args.get('momentum', 0.9))
        betas_raw = self.args.get('adam_betas', (0.9, 0.999))
        if not isinstance(betas_raw, (list, tuple)) or len(betas_raw) != 2:
            betas = (0.9, 0.999)
        else:
            betas = (float(betas_raw[0]), float(betas_raw[1]))
        adam_eps = float(self.args.get('adam_eps', 1e-8))

        def _normalize_param_groups(raw_groups):
            normalized = []
            skipped = 0
            for entry in raw_groups:
                if not isinstance(entry, dict):
                    continue
                group = dict(entry)
                params_obj = group.get('params')
                if params_obj is None:
                    continue
                if isinstance(params_obj, torch.nn.Parameter):
                    params_list = [params_obj]
                else:
                    params_list = list(params_obj)
                params_list = [p for p in params_list if getattr(p, 'requires_grad', True)]
                if len(params_list) == 0:
                    skipped += 1
                    continue
                group['params'] = params_list
                group.setdefault('lr', base_lr)
                group.setdefault('weight_decay', default_wd)
                normalized.append(group)
            if skipped > 0:
                logging.debug(f"Optimizer param-groups skipped (no trainable params): {skipped}")
            return normalized

        if isinstance(params, (list, tuple)) and len(params) > 0 and isinstance(params[0], dict):
            param_groups = _normalize_param_groups(params)
        else:
            params_list = list(params) if not isinstance(params, list) else params
            params_list = [p for p in params_list if getattr(p, 'requires_grad', True)]
            if len(params_list) == 0:
                raise ValueError("No trainable parameters provided to optimizer builder.")
            param_groups = [{
                'params': params_list,
                'lr': base_lr,
                'weight_decay': default_wd,
            }]

        if len(param_groups) == 0:
            raise ValueError("Optimizer param groups empty after filtering trainable parameters.")

        logging.debug(
            f"Building optimizer '{opt_name}' with {len(param_groups)} groups (stage={stage}, base_lr={base_lr})"
        )

        if opt_name == 'adam':
            optimizer = optim.Adam(param_groups, lr=base_lr, betas=betas, eps=adam_eps)
        elif opt_name == 'adamw':
            optimizer = optim.AdamW(param_groups, lr=base_lr, betas=betas, eps=adam_eps)
        else:
            optimizer = optim.SGD(param_groups, lr=base_lr, momentum=momentum)

        sched_kind = str(self.args.get('scheduler', 'constant')).lower()
        scheduler = None
        if sched_kind == 'cosine':
            min_lr = float(self.args.get('min_lr', 1e-8))
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer, T_max=max(1, total_epochs), eta_min=min_lr
            )
        elif sched_kind in {'steplr', 'multistep', 'step'}:
            if not isinstance(milestones, (list, tuple)):
                milestones = []
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=list(milestones), gamma=decay
            )
        else:
            scheduler = optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lambda _: 1.0)

        return optimizer, scheduler

    def _log_optimizer_lrs(self, optimizer, stage: str, logger: Optional[object] = None, global_step: Optional[int] = None):
        if logger is None or optimizer is None:
            return
        try:
            gstep = int(global_step) if global_step is not None else 0
            lr_values = []
            for idx, group in enumerate(optimizer.param_groups):
                lr_val = float(group.get('lr', 0.0))
                lr_values.append(lr_val)
                logger.add_scalar(f'NoTA/lr/{stage}/group_{idx}', lr_val, gstep)
            if lr_values:
                logger.add_scalar(f'NoTA/lr/{stage}/max', max(lr_values), gstep)
                logger.add_scalar(f'NoTA/lr/{stage}/min', min(lr_values), gstep)
                logger.add_scalar(f'NoTA/lr/{stage}/mean', sum(lr_values) / len(lr_values), gstep)
        except Exception:
            pass

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        # Optional TensorBoard and W&B logging.
        logger = None
        if self.args.get('tensorboard', False) or self.args.get('wandb', False):
            seed_val = self.args.get('seed', 0)
            if isinstance(seed_val, (list, tuple)) and len(seed_val) > 0:
                seed_val = seed_val[0]
            prefix = self.args.get('prefix', 'NoTA')
            tb_logdir = None
            if self.args.get('tensorboard', False):
                tb_logdir = f"runs/{prefix}_seed{seed_val}"
            logger = create_logger(
                self.args,
                tb_logdir=tb_logdir,
                enable_tb=self.args.get('tensorboard', False),
                enable_wandb=self.args.get('wandb', False),
            )
            # expose to trainer summary hooks
            self._logger = logger
        if self._cur_task == 0:
            self._init_train(train_loader, test_loader, logger)

        else:
            if len(self._multiple_gpus) > 1:
                self._network = self._network.module
            self._network.backbone = self.update_network(index=False)
            if len(self._multiple_gpus) > 1:
                self._network = nn.DataParallel(self._network, self._multiple_gpus)
            self._network.to(self._device)
            self._update_representation(train_loader, test_loader, logger)

        # Use resolved save dir for persistence
        def _resolve_save_dir(args):
            base = str(args.get('filepath', './'))
            prefix = str(args.get('prefix', 'exp'))
            if bool(args.get('managed_run', False)):
                return base
            path = base.replace('{prefix}', prefix)
            try:
                if '{prefix}' not in base:
                    bn = os.path.basename(os.path.normpath(path))
                    if bn != prefix:
                        path = os.path.join(path, prefix)
            except Exception:
                path = os.path.join(base, prefix)
            return path
        save_name = _resolve_save_dir(self.args)
        full_output = bool(self.args.get('full_output', False))
        if len(self._multiple_gpus) > 1:
            self._network.module.backbone.save_NoTA_parameters(
                save_name, self._cur_task, full_output=full_output
            )
            self._network.module.save_fc(save_name, self._cur_task)
        else:
            self._network.backbone.save_NoTA_parameters(
                save_name, self._cur_task, full_output=full_output
            )
            self._network.save_fc(save_name, self._cur_task)

    def _init_train(self, train_loader, test_loader, logger=None):
        # Rebuild optimizer with H-NoTA param groups for task 0 as well
        base_lr = self.args.get("init_lr", 0.0)
        lr_scale = self.args.get("NoTA_lr_scale")
        if isinstance(lr_scale, list):
            lr_scale = {i: float(v) for i, v in enumerate(lr_scale)}
        # optional phase-2 per-core lr scales (if absent and phase-1 is list, default to reversed)
        lr_scale_phase2 = self.args.get("NoTA_lr_scale_phase2")
        if isinstance(lr_scale_phase2, list):
            lr_scale_phase2 = {i: float(v) for i, v in enumerate(lr_scale_phase2)}
        elif lr_scale_phase2 is None:
            # if phase1 provided as list originally in args, reverse order as a reasonable default
            orig = self.args.get("NoTA_lr_scale")
            if isinstance(orig, list):
                rev = list(orig)[::-1]
                lr_scale_phase2 = {i: float(v) for i, v in enumerate(rev)}

        param_groups = None
        if hasattr(self._network.backbone, 'get_param_groups'):
            groups = self._network.backbone.get_param_groups(base_lr=base_lr, lr_scale=lr_scale)
            try:
                summary = self._network.backbone.param_groups_summary(base_lr=base_lr, lr_scale=lr_scale)
                logging.info(f"H-NoTA param groups (init): {summary}")
            except Exception:
                pass
            fc_wd = float(self.args.get('init_fc_weight_decay', self.args.get('init_weight_decay', 0.0)))
            groups.append({'params': list(self._network.fc.parameters()), 'lr': base_lr, 'weight_decay': fc_wd})
            param_groups = groups

        optimizer, scheduler = self._build_optimizer(param_groups or self._network.parameters(), stage='init')
        bb_for_checks = self._network.module.backbone if hasattr(self._network, 'module') else self._network.backbone
        coefficient_reference = None
        history_core_reference = None
        if hasattr(bb_for_checks, 'coefficient_state'):
            coefficient_reference = bb_for_checks.coefficient_state(include_tensors=True)
            report = bb_for_checks.assert_coefficient_state(
                optimizer=optimizer, reference_state=coefficient_reference
            )
            _LOGGER.debug(f"H-NoTA coefficient state (init optimizer): {report}")
        if hasattr(bb_for_checks, 'history_core_state'):
            history_core_reference = bb_for_checks.history_core_state(include_tensors=True)
            report = bb_for_checks.assert_history_core_state(
                optimizer=optimizer, reference_state=history_core_reference
            )
            _LOGGER.debug(f"H-NoTA history core state (init optimizer): {report['ok']}")
        self._log_optimizer_lrs(optimizer, stage='init', logger=logger, global_step=0)
        prog_bar = tqdm(range(self.args["init_epoch"]))
        coarse_open_epochs = int(self.args.get('NoTA_coarse_open_epochs', 0) or 0)
        want_policy = self.args.get('NoTA_policy', 'all')
        coarse_first = bool(self.args.get('NoTA_coarse_first', False))
        half_ep = max(1, int(self.args["init_epoch"] // 2))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            # switch per-core LR scales at mid training if configured
            if epoch == half_ep and lr_scale_phase2 is not None:
                try:
                    bb = self._network.module.backbone if hasattr(self._network, 'module') else self._network.backbone
                    if hasattr(bb, 'apply_core_lr_scale_to_optimizer'):
                        bb.apply_core_lr_scale_to_optimizer(optimizer, base_lr=base_lr, lr_scale=lr_scale_phase2)
                        logging.info(f"H-NoTA init phase2 core LR scales applied at epoch {epoch}: {lr_scale_phase2}")
                        # if using cosine, update scheduler base_lrs so cosine continues from new scaled peaks
                        try:
                            from torch.optim.lr_scheduler import CosineAnnealingLR
                            if isinstance(scheduler, CosineAnnealingLR):
                                for gi, group in enumerate(optimizer.param_groups):
                                    scheduler.base_lrs[gi] = group.get('lr', scheduler.base_lrs[gi])
                        except Exception:
                            pass
                except Exception as e:
                    logging.warning(f"apply_core_lr_scale_to_optimizer failed (init): {e}")
            if want_policy == 'coarse_to_fine' and coarse_open_epochs > 0 and epoch >= coarse_open_epochs:
                if coarse_first:
                    # open fine cores after warmup when training coarse-first
                    if hasattr(self._network.backbone, 'set_fine_enabled'):
                        self._network.backbone.set_fine_enabled(True)
                else:
                    # default: open coarse cores after warmup (fine-first schedule)
                    if hasattr(self._network.backbone, 'set_coarse_enabled'):
                        self._network.backbone.set_coarse_enabled(True)
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]
                loss_cls = F.cross_entropy(logits, targets)
                reg = 0.0
                if hasattr(self._network.backbone, 'reg_loss'):
                    reg = self._network.backbone.reg_loss()
                loss = loss_cls + reg
                optimizer.zero_grad()
                loss.backward()
                if epoch == 0 and i == 0 and hasattr(bb_for_checks, 'assert_coefficient_state'):
                    report = bb_for_checks.assert_coefficient_state(
                        optimizer=optimizer,
                        reference_state=coefficient_reference,
                        require_trainable_gradients=True,
                    )
                    _LOGGER.debug(f"H-NoTA coefficient state (init backward): {report}")
                    if hasattr(bb_for_checks, 'assert_history_core_state'):
                        bb_for_checks.assert_history_core_state(
                            optimizer=optimizer, reference_state=history_core_reference
                        )
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            if hasattr(self._network.backbone, 'prune_to_budget'):
                self._network.backbone.prune_to_budget()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            # Global step 0-based: task 0 starts from 0
            gstep = epoch
            self._log_optimizer_lrs(optimizer, stage='init', logger=logger, global_step=gstep)
            # log gate distributions periodically to help choose K (requires gstep)
            if logger is not None and hasattr(self._network.backbone, 'gate_effectives'):
                if epoch % 5 == 0 or epoch == self.args["init_epoch"] - 1:
                    stats = self._network.backbone.gate_effectives()
                    for layer_idx, layer_state in stats.items():
                        for name in ['q', 'v']:
                            seq = layer_state.get(name, [])
                            for j, eff in enumerate(seq):
                                try:
                                    logger.add_histogram(f'NoTA/gate_{name}/layer{layer_idx}/iface{j}', eff.detach().cpu().numpy(), gstep)
                                except Exception:
                                    pass
            if logger is not None:
                logger.add_scalar('task/id', 0, gstep)
                logger.add_scalar('epoch/in_task', epoch, gstep)
                logger.add_scalar('epoch/global', gstep, gstep)
                logger.add_scalar('train/loss', losses / max(1, len(train_loader)), gstep)
                logger.add_scalar('train/acc', train_acc, gstep)
                # Log current per-core learning rates.
                if hasattr(self._network.backbone, 'get_core_lr_from_optimizer'):
                    try:
                        bb = self._network.module.backbone if hasattr(self._network, 'module') else self._network.backbone
                        lr_map = bb.get_core_lr_from_optimizer(optimizer)
                        for core_idx, lr_val in sorted(lr_map.items()):
                            logger.add_scalar(f'NoTA/lr/init/core_{core_idx}', lr_val, gstep)
                    except Exception:
                        pass
            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                if logger is not None:
                    logger.add_scalar('test/acc', test_acc, gstep)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task, epoch + 1, self.args["init_epoch"], losses / len(train_loader), train_acc, test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task, epoch + 1, self.args["init_epoch"], losses / len(train_loader), train_acc,
                )
            prog_bar.set_description(info)
            # One-off lightweight diagnostic at first epoch: W_prev/W_curr norms
            if epoch == 0 and hasattr(self._network.backbone, 'delta_norm_split'):
                try:
                    split = self._network.backbone.delta_norm_split()
                    # aggregate means across layers
                    prev_q = sum(v['prev_q'] for v in split.values()) / max(1, len(split))
                    curr_q = sum(v['curr_q'] for v in split.values()) / max(1, len(split))
                    prev_v = sum(v['prev_v'] for v in split.values()) / max(1, len(split))
                    curr_v = sum(v['curr_v'] for v in split.values()) / max(1, len(split))
                    logging.info(f"H-NoTA delta split (init epoch0 avg): prev_q={prev_q:.4f}, curr_q={curr_q:.4f}, prev_v={prev_v:.4f}, curr_v={curr_v:.4f}")
                    if logger is not None:
                        logger.add_scalar('NoTA/delta_norm_avg/init/prev_q', prev_q, gstep)
                        logger.add_scalar('NoTA/delta_norm_avg/init/curr_q', curr_q, gstep)
                        logger.add_scalar('NoTA/delta_norm_avg/init/prev_v', prev_v, gstep)
                        logger.add_scalar('NoTA/delta_norm_avg/init/curr_v', curr_v, gstep)
                except Exception:
                    pass
            if epoch == 0 and hasattr(self._network.backbone, 'beta_prev_grad_stats'):
                try:
                    stats = self._network.backbone.beta_prev_grad_stats()
                    logging.info(f"H-NoTA beta_prev grad stats (init epoch0): {stats}")
                    if logger is not None:
                        logger.add_scalar('NoTA/beta_prev_grad/init/avg', stats.get('avg', 0.0), gstep)
                        logger.add_scalar('NoTA/beta_prev_grad/init/max', stats.get('max', 0.0), gstep)
                except Exception:
                    pass
        if hasattr(bb_for_checks, 'assert_coefficient_state'):
            report = bb_for_checks.assert_coefficient_state(
                optimizer=optimizer, reference_state=coefficient_reference
            )
            _LOGGER.debug(f"H-NoTA coefficient state (init final): {report}")
        if hasattr(bb_for_checks, 'assert_history_core_state'):
            report = bb_for_checks.assert_history_core_state(
                optimizer=optimizer, reference_state=history_core_reference
            )
            _LOGGER.debug(f"H-NoTA history core state (init final): {report['ok']}")
        logging.info(info)
        # Print and log suggested K at several thresholds
        if hasattr(self._network.backbone, 'suggest_global_budget'):
            for tau in [0.3, 0.5, 0.7]:
                k_sug = self._network.backbone.suggest_global_budget(tau=tau)
                if k_sug is not None:
                    _LOGGER.debug(f"H-NoTA suggested K at tau={tau}: {k_sug}")
                if logger is not None and k_sug is not None:
                    logger.add_scalar(f'NoTA/suggested_budget_tau{tau}', int(k_sug), gstep)
        # Do not close logger here; trainer will handle final flush/close after summaries

    def _update_representation(self, train_loader, test_loader, logger=None):
        prog_bar = tqdm(range(self.args["epochs"]))
        # Rebuild optimizer with H-NoTA param groups (per-core lr + betas/gates) when available
        base_lr = self.args.get("lrate", 0.0)
        lr_scale = self.args.get("NoTA_lr_scale")
        # normalize lr_scale to dict[int,float] if list provided
        if isinstance(lr_scale, list):
            lr_scale = {i: float(v) for i, v in enumerate(lr_scale)}
        # optional phase-2 per-core lr scales (if absent and phase-1 is list, default to reversed)
        lr_scale_phase2 = self.args.get("NoTA_lr_scale_phase2")
        if isinstance(lr_scale_phase2, list):
            lr_scale_phase2 = {i: float(v) for i, v in enumerate(lr_scale_phase2)}
        elif lr_scale_phase2 is None:
            orig = self.args.get("NoTA_lr_scale")
            if isinstance(orig, list):
                rev = list(orig)[::-1]
                lr_scale_phase2 = {i: float(v) for i, v in enumerate(rev)}

        param_groups = None
        if hasattr(self._network.backbone, 'get_param_groups'):
            groups = self._network.backbone.get_param_groups(base_lr=base_lr, lr_scale=lr_scale)
            try:
                summary = self._network.backbone.param_groups_summary(base_lr=base_lr, lr_scale=lr_scale)
                logging.info(f"H-NoTA param groups (update): {summary}")
            except Exception:
                pass
            # append classifier head params
            fc_wd = float(self.args.get('fc_weight_decay', 0.0))
            groups.append({'params': list(self._network.fc.parameters()), 'lr': base_lr, 'weight_decay': fc_wd})
            param_groups = groups

        optimizer, scheduler = self._build_optimizer(param_groups or self._network.parameters(), stage='update')
        bb_for_checks = self._network.module.backbone if hasattr(self._network, 'module') else self._network.backbone
        coefficient_reference = None
        history_core_reference = None
        if hasattr(bb_for_checks, 'coefficient_state'):
            coefficient_reference = bb_for_checks.coefficient_state(include_tensors=True)
            report = bb_for_checks.assert_coefficient_state(
                optimizer=optimizer, reference_state=coefficient_reference
            )
            _LOGGER.debug(f"H-NoTA coefficient state (update optimizer): {report}")
        if hasattr(bb_for_checks, 'history_core_state'):
            history_core_reference = bb_for_checks.history_core_state(include_tensors=True)
            report = bb_for_checks.assert_history_core_state(
                optimizer=optimizer, reference_state=history_core_reference
            )
            _LOGGER.debug(f"H-NoTA history core state (update optimizer): {report['ok']}")
        # Immediately log LR snapshot for sanity at start of phase
        base_offset = int(self.args.get("init_epoch", 0)) + max(0, self._cur_task - 1) * int(self.args.get("epochs", 0))
        self._log_optimizer_lrs(optimizer, stage='update', logger=logger, global_step=base_offset)

        coarse_open_epochs = int(self.args.get('NoTA_coarse_open_epochs', 0) or 0)
        want_policy = self.args.get('NoTA_policy', 'all')
        coarse_first = bool(self.args.get('NoTA_coarse_first', False))
        half_ep = max(1, int(self.args["epochs"] // 2))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            # switch per-core LR scales at mid training if configured
            if epoch == half_ep and lr_scale_phase2 is not None:
                try:
                    bb = self._network.module.backbone if hasattr(self._network, 'module') else self._network.backbone
                    if hasattr(bb, 'apply_core_lr_scale_to_optimizer'):
                        bb.apply_core_lr_scale_to_optimizer(optimizer, base_lr=base_lr, lr_scale=lr_scale_phase2)
                        logging.info(f"H-NoTA update phase2 core LR scales applied at epoch {epoch}: {lr_scale_phase2}")
                        # if using cosine, update scheduler base_lrs so cosine continues from new scaled peaks
                        try:
                            from torch.optim.lr_scheduler import CosineAnnealingLR
                            if isinstance(scheduler, CosineAnnealingLR):
                                for gi, group in enumerate(optimizer.param_groups):
                                    scheduler.base_lrs[gi] = group.get('lr', scheduler.base_lrs[gi])
                        except Exception:
                            pass
                except Exception as e:
                    logging.warning(f"apply_core_lr_scale_to_optimizer failed (update): {e}")
            # optionally open coarse cores after a warmup window for coarse_to_fine policy
            if want_policy == 'coarse_to_fine' and coarse_open_epochs > 0 and epoch >= coarse_open_epochs:
                if coarse_first:
                    if hasattr(self._network.backbone, 'set_fine_enabled'):
                        self._network.backbone.set_fine_enabled(True)
                else:
                    if hasattr(self._network.backbone, 'set_coarse_enabled'):
                        self._network.backbone.set_coarse_enabled(True)
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]
                fake_targets = targets - self._known_classes
                loss_clf = F.cross_entropy(logits[:, self._known_classes :], fake_targets)
                # add H-NoTA regularization (beta_prev L2 + gate L1) if any
                reg = 0.0
                if hasattr(self._network.backbone, 'reg_loss'):
                    reg = self._network.backbone.reg_loss()
                loss = loss_clf + reg

                optimizer.zero_grad()
                loss.backward()
                if epoch == 0 and i == 0 and hasattr(bb_for_checks, 'assert_coefficient_state'):
                    report = bb_for_checks.assert_coefficient_state(
                        optimizer=optimizer,
                        reference_state=coefficient_reference,
                        require_trainable_gradients=True,
                    )
                    _LOGGER.debug(f"H-NoTA coefficient state (update backward): {report}")
                    if hasattr(bb_for_checks, 'assert_history_core_state'):
                        bb_for_checks.assert_history_core_state(
                            optimizer=optimizer, reference_state=history_core_reference
                        )
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            # prune rank channels to global budget if enabled
            if hasattr(self._network.backbone, 'prune_to_budget'):
                self._network.backbone.prune_to_budget()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            # Global step offset accumulates previous tasks' epochs
            base = self.args["init_epoch"] + (self._cur_task - 1) * self.args["epochs"]
            gstep = base + epoch
            self._log_optimizer_lrs(optimizer, stage='update', logger=logger, global_step=gstep)
            # log gate distributions periodically to help choose K (requires gstep)
            if logger is not None and hasattr(self._network.backbone, 'gate_effectives'):
                if epoch % 5 == 0 or epoch == self.args["epochs"] - 1:
                    stats = self._network.backbone.gate_effectives()
                    for layer_idx, layer_state in stats.items():
                        for name in ['q', 'v']:
                            seq = layer_state.get(name, [])
                            for j, eff in enumerate(seq):
                                try:
                                    logger.add_histogram(f'NoTA/gate_{name}/layer{layer_idx}/iface{j}', eff.detach().cpu().numpy(), gstep)
                                except Exception:
                                    pass
            if logger is not None:
                logger.add_scalar('task/id', self._cur_task, gstep)
                logger.add_scalar('epoch/in_task', epoch, gstep)
                logger.add_scalar('epoch/global', gstep, gstep)
                logger.add_scalar('train/loss', losses / max(1, len(train_loader)), gstep)
                logger.add_scalar('train/acc', train_acc, gstep)
                # Log current per-core learning rates.
                if hasattr(self._network.backbone, 'get_core_lr_from_optimizer'):
                    try:
                        bb = self._network.module.backbone if hasattr(self._network, 'module') else self._network.backbone
                        lr_map = bb.get_core_lr_from_optimizer(optimizer)
                        for core_idx, lr_val in sorted(lr_map.items()):
                            logger.add_scalar(f'NoTA/lr/update/core_{core_idx}', lr_val, gstep)
                    except Exception:
                        pass
            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                if logger is not None:
                    logger.add_scalar('test/acc', test_acc, gstep)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task, epoch + 1, self.args["epochs"], losses / len(train_loader), train_acc, test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task, epoch + 1, self.args["epochs"], losses / len(train_loader), train_acc,
                )
            prog_bar.set_description(info)
            # One-off lightweight diagnostic at first epoch of update
            if epoch == 0 and hasattr(self._network.backbone, 'delta_norm_split'):
                try:
                    split = self._network.backbone.delta_norm_split()
                    prev_q = sum(v['prev_q'] for v in split.values()) / max(1, len(split))
                    curr_q = sum(v['curr_q'] for v in split.values()) / max(1, len(split))
                    prev_v = sum(v['prev_v'] for v in split.values()) / max(1, len(split))
                    curr_v = sum(v['curr_v'] for v in split.values()) / max(1, len(split))
                    logging.info(f"H-NoTA delta split (update epoch0 avg): prev_q={prev_q:.4f}, curr_q={curr_q:.4f}, prev_v={prev_v:.4f}, curr_v={curr_v:.4f}")
                    if logger is not None:
                        logger.add_scalar('NoTA/delta_norm_avg/update/prev_q', prev_q, gstep)
                        logger.add_scalar('NoTA/delta_norm_avg/update/curr_q', curr_q, gstep)
                        logger.add_scalar('NoTA/delta_norm_avg/update/prev_v', prev_v, gstep)
                        logger.add_scalar('NoTA/delta_norm_avg/update/curr_v', curr_v, gstep)
                except Exception:
                    pass
            if epoch == 0 and hasattr(self._network.backbone, 'beta_prev_grad_stats'):
                try:
                    stats = self._network.backbone.beta_prev_grad_stats()
                    logging.info(f"H-NoTA beta_prev grad stats (update epoch0): {stats}")
                    if logger is not None:
                        logger.add_scalar('NoTA/beta_prev_grad/update/avg', stats.get('avg', 0.0), gstep)
                        logger.add_scalar('NoTA/beta_prev_grad/update/max', stats.get('max', 0.0), gstep)
                except Exception:
                    pass
        if hasattr(bb_for_checks, 'assert_coefficient_state'):
            report = bb_for_checks.assert_coefficient_state(
                optimizer=optimizer, reference_state=coefficient_reference
            )
            _LOGGER.debug(f"H-NoTA coefficient state (update final): {report}")
        if hasattr(bb_for_checks, 'assert_history_core_state'):
            report = bb_for_checks.assert_history_core_state(
                optimizer=optimizer, reference_state=history_core_reference
            )
            _LOGGER.debug(f"H-NoTA history core state (update final): {report['ok']}")
        logging.info(info)
        # Print and log suggested K at several thresholds
        if hasattr(self._network.backbone, 'suggest_global_budget'):
            for tau in [0.3, 0.5, 0.7]:
                k_sug = self._network.backbone.suggest_global_budget(tau=tau)
                if k_sug is not None:
                    _LOGGER.debug(f"H-NoTA suggested K at tau={tau}: {k_sug}")
                if logger is not None and k_sug is not None:
                    logger.add_scalar(f'NoTA/suggested_budget_tau{tau}', int(k_sug), gstep)
        # Do not close logger here; trainer will handle final flush/close after summaries
