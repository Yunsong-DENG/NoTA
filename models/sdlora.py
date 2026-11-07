import logging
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
import time

import timm
from backbone.lora import LoRA_ViT_timm

UPSTREAM_SDLORA_PROTOCOL = "upstream_original_sgd_multistep_v1"
CONFIGURABLE_SDLORA_PROTOCOL = "configurable_v1"


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._validate_protocol()
        self._network = IncrementalNet(args, True)
        # Construct the task-0 wrapper once to preserve seeded initialization.
        self._last_classifier_state_audit = {
            "ok": True,
            "checked": False,
            "historical_rows": 0,
            "max_weight_drift": 0.0,
            "max_bias_drift": 0.0,
        }

    def _protocol(self):
        # Upstream's JSON mentioned Adam/constant, but the actual training path
        # always used SGD + MultiStepLR.  Preserve those effective semantics by
        # default; configurable_v1 is an explicit opt-in for other studies.
        return str(
            self.args.get("sdlora_protocol", UPSTREAM_SDLORA_PROTOCOL)
        ).lower()

    def _validate_protocol(self):
        protocol = self._protocol()
        if protocol not in {UPSTREAM_SDLORA_PROTOCOL, CONFIGURABLE_SDLORA_PROTOCOL}:
            raise ValueError(
                f"Unsupported sdlora_protocol={protocol!r}; expected "
                f"{UPSTREAM_SDLORA_PROTOCOL!r} or {CONFIGURABLE_SDLORA_PROTOCOL!r}."
            )
        if protocol != UPSTREAM_SDLORA_PROTOCOL or "sdlora_protocol" not in self.args:
            return

        expected = {
            "optimizer": "sgd",
            "scheduler": "multistep",
            "momentum": 0.9,
            "init_lr": 0.01,
            "lrate": 0.005,
            "init_weight_decay": 0.0,
            "weight_decay": 0.0,
            "sdlora_rank": 10,
            "sdlora_task_matrix_norm_rescale": False,
        }
        mismatches = []
        for key, expected_value in expected.items():
            actual = self.args.get(key)
            if isinstance(expected_value, str):
                matches = str(actual).lower() == expected_value
            elif isinstance(expected_value, float):
                try:
                    matches = float(actual) == expected_value
                except (TypeError, ValueError):
                    matches = False
            else:
                matches = actual == expected_value
            if not matches:
                mismatches.append(f"{key}={actual!r} (expected {expected_value!r})")
        if mismatches:
            raise ValueError(
                "The declared upstream SD-LoRA protocol has incompatible settings: "
                + ", ".join(mismatches)
            )

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(
            self._cur_task
        )
        self._network.update_fc(self._total_classes)
        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
            mode="train",
        )
        num_workers = int(self.args.get("num_workers", 8))
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.args["batch_size"], shuffle=True, num_workers=num_workers
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.args["batch_size"], shuffle=False, num_workers=num_workers
        )

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
            # model = nn.parallel.DistributedDataParallel(model, device_ids=[self._device], output_device=self._device, find_unused_parameters=True)
        # if len(self._multiple_gpus) > 1:
        #     self._network = self._network.module

        self._train(self.train_loader, self.test_loader)

        # to test
        # self._network.to(self._device)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def update_network(self, index=True, base_model=None, task_id=None):
        if base_model is None:
            use_dino_pretrain = bool(self.args.get('use_dino_pretrain', False))
            timm_name = "vit_base_patch16_224_dino" if use_dino_pretrain else "vit_base_patch16_224"
            base_model = timm.create_model(
                timm_name,
                pretrained=bool(self.args.get('pretrained', True)),
                num_classes=0,
            )

        use_global_norm = bool(self.args.get(
            'use_global_norm', self.args.get('sdlora_total_norm_rescale', False)
        ))
        global_norm_tau = float(self.args.get(
            'global_norm_tau', self.args.get('sdlora_total_norm_alpha', 1.0)
        ))
        global_norm_epsilon = float(self.args.get(
            'global_norm_epsilon', self.args.get('sdlora_total_norm_floor', 1e-12)
        ))
        task_matrix_norm_rescale = bool(self.args.get('sdlora_task_matrix_norm_rescale', False))
        task_matrix_norm_floor = float(self.args.get('sdlora_task_matrix_norm_floor', 1e-12))
        inherit_task_coefficients = bool(
            self.args.get('sdlora_inherit_task_coefficients', False)
        )
        train_history_task_coefficients = bool(
            self.args.get('sdlora_train_history_task_coefficients', True)
        )
        history_coefficient_lr_scale = float(
            self.args.get('sdlora_history_coefficient_lr_scale', 1.0)
        )
        coefficient_anchor_lambda = float(
            self.args.get('sdlora_coefficient_anchor_lambda', 0.0)
        )
        coefficient_weight_decay = float(
            self.args.get('sdlora_coefficient_weight_decay', 0.0)
        )
        task_coefficient_init = float(
            self.args.get('sdlora_task_coefficient_init', 0.8)
        )
        rank = int(self.args.get('sdlora_rank', self.args.get('rank', 10)))
        current_task = max(0, self._cur_task) if task_id is None else int(task_id)
        model = LoRA_ViT_timm(
            vit_model=base_model.eval(),
            r=rank,
            num_classes=10,
            index=index,
            increment=self.args['increment'],
            filepath=self.args['filepath'],
            cur_task_index=current_task,
            task_matrix_norm_rescale=task_matrix_norm_rescale,
            task_matrix_norm_floor=task_matrix_norm_floor,
            use_global_norm=use_global_norm,
            global_norm_tau=global_norm_tau,
            global_norm_epsilon=global_norm_epsilon,
            inherit_task_coefficients=inherit_task_coefficients,
            train_history_task_coefficients=train_history_task_coefficients,
            history_coefficient_lr_scale=history_coefficient_lr_scale,
            coefficient_anchor_lambda=coefficient_anchor_lambda,
            coefficient_weight_decay=coefficient_weight_decay,
            task_coefficient_init=task_coefficient_init,
        )
        model.out_dim = int(getattr(model, 'dim', 768))
        return model

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        # Optional TensorBoard and W&B logging.
        logger = None
        if self.args.get('tensorboard', False) or self.args.get('wandb', False):
            seed_val = self.args.get('seed', 0)
            if isinstance(seed_val, (list, tuple)) and len(seed_val) > 0:
                seed_val = seed_val[0]
            prefix = self.args.get('prefix', 'sdlora')
            tb_logdir = None
            if self.args.get('tensorboard', False):
                tb_logdir = f"runs/{prefix}_seed{seed_val}"
            logger = create_logger(
                self.args,
                tb_logdir=tb_logdir,
                enable_tb=self.args.get('tensorboard', False),
                enable_wandb=self.args.get('wandb', False),
            )
            self._logger = logger
        if self._cur_task == 0:
            optimizer = self.get_optimizer(initial=True)
            scheduler = self.get_scheduler(optimizer, initial=True)
            self._init_train(train_loader, test_loader, optimizer, scheduler, logger)

        else:
            if len(self._multiple_gpus) > 1:
                self._network = self._network.module
            classifier_reference = self._historical_classifier_reference()
            self._network.backbone = self.update_network(index=False)
            if len(self._multiple_gpus) > 1:
                self._network = nn.DataParallel(self._network, self._multiple_gpus)
            self._network.to(self._device)

            optimizer = self.get_optimizer(initial=False)
            scheduler = self.get_scheduler(optimizer, initial=False)
            self._update_representation(train_loader, test_loader, optimizer, scheduler, logger)
            self._assert_historical_classifier_unchanged(classifier_reference)

        save_lora_name = self.args['filepath']

        if len(self._multiple_gpus) > 1:
            self._network.module.backbone.save_lora_parameters(save_lora_name, self._cur_task)
            self._network.module.backbone.save_wrap_param(save_lora_name)
            self._network.module.save_fc(save_lora_name, self._cur_task)
        else:
            self._network.backbone.save_lora_parameters(save_lora_name, self._cur_task)
            self._network.backbone.save_wrap_param(save_lora_name)
            self._network.save_fc(save_lora_name, self._cur_task)

    def get_optimizer(self, initial=False):
        lr = float(self.args['init_lr'] if initial else self.args['lrate'])
        parameters = [p for p in self._network.parameters() if p.requires_grad]
        if not parameters:
            raise RuntimeError("SD-LoRA has no trainable parameters")
        default_weight_decay = float(self.args.get(
            'init_weight_decay' if initial else 'weight_decay', 0.0
        ))
        optimizer_parameters = parameters
        coefficient_backbone = None
        if bool(self.args.get('sdlora_inherit_task_coefficients', False)):
            network = self._network_module()
            coefficient_backbone = getattr(network, 'backbone', None)
            if coefficient_backbone is None or not hasattr(
                coefficient_backbone, 'coefficient_parameters'
            ):
                raise RuntimeError(
                    "SD-LoRA coefficient continuity is enabled, but the backbone "
                    "does not expose coefficient parameters"
                )
            coefficients = coefficient_backbone.coefficient_parameters()
            current_coefficients = [
                param for param in coefficients.get('current', [])
                if param.requires_grad
            ]
            history_coefficients = [
                param for param in coefficients.get('history', [])
                if param.requires_grad
            ]
            coefficient_ids = {
                id(param) for param in current_coefficients + history_coefficients
            }
            base_parameters = [
                param for param in parameters if id(param) not in coefficient_ids
            ]
            coefficient_weight_decay = float(
                self.args.get('sdlora_coefficient_weight_decay', 0.0)
            )
            history_lr_scale = float(
                self.args.get('sdlora_history_coefficient_lr_scale', 1.0)
            )
            optimizer_parameters = []
            if base_parameters:
                optimizer_parameters.append({
                    'params': base_parameters,
                    'lr': lr,
                    'weight_decay': default_weight_decay,
                    'group_name': 'base',
                })
            if current_coefficients:
                optimizer_parameters.append({
                    'params': current_coefficients,
                    'lr': lr,
                    'weight_decay': coefficient_weight_decay,
                    'group_name': 'alpha_current',
                })
            if history_coefficients:
                optimizer_parameters.append({
                    'params': history_coefficients,
                    'lr': lr * history_lr_scale,
                    'weight_decay': coefficient_weight_decay,
                    'group_name': 'alpha_history',
                })

        if self._protocol() == UPSTREAM_SDLORA_PROTOCOL:
            # This is the optimizer that origin/main actually executes.  In
            # particular, no weight decay may touch the cumulative classifier.
            optimizer = optim.SGD(
                optimizer_parameters,
                momentum=0.9,
                lr=lr,
                weight_decay=0.0,
            )
        else:
            name = str(self.args.get('optimizer', 'sgd')).lower()
            if name == 'sgd':
                optimizer = optim.SGD(
                    optimizer_parameters,
                    momentum=float(self.args.get('momentum', 0.9)),
                    lr=lr,
                    weight_decay=default_weight_decay,
                )
            elif name == 'adam':
                optimizer = optim.Adam(
                    optimizer_parameters, lr=lr,
                    weight_decay=default_weight_decay, betas=(0.9, 0.999)
                )
            elif name == 'adamw':
                optimizer = optim.AdamW(
                    optimizer_parameters, lr=lr,
                    weight_decay=default_weight_decay, betas=(0.9, 0.999)
                )
            else:
                raise ValueError(f"Unsupported optimizer: {name}")
        if coefficient_backbone is not None:
            coefficient_backbone.record_coefficient_optimizer(optimizer)
            logging.info(
                "SD-LoRA coefficient optimizer: current_lr=%g history_lr=%g "
                "coefficient_wd=%g",
                lr,
                lr * float(self.args.get('sdlora_history_coefficient_lr_scale', 1.0)),
                float(self.args.get('sdlora_coefficient_weight_decay', 0.0)),
            )
        return optimizer

    def get_scheduler(self, optimizer, initial=False):
        if self._protocol() == UPSTREAM_SDLORA_PROTOCOL:
            milestones_key = 'init_milestones' if initial else 'milestones'
            decay_key = 'init_lr_decay' if initial else 'lrate_decay'
            return optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer,
                milestones=self.args.get(milestones_key, []),
                gamma=float(self.args.get(decay_key, 1.0)),
            )

        name = str(self.args.get('scheduler', 'constant')).lower()
        if name in ('constant', 'none'):
            return None
        if name == 'cosine':
            epochs = int(self.args['init_epoch'] if initial else self.args['epochs'])
            t_max = int(self.args.get('tuned_epoch', epochs))
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer,
                T_max=max(1, t_max),
                eta_min=float(self.args.get('min_lr', 0.0)),
            )
        if name in ('steplr', 'multistep', 'multisteplr'):
            milestones_key = 'init_milestones' if initial else 'milestones'
            decay_key = 'init_lr_decay' if initial else 'lrate_decay'
            return optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer,
                milestones=self.args.get(milestones_key, []),
                gamma=float(self.args.get(decay_key, 1.0)),
            )
        raise ValueError(f"Unsupported scheduler: {name}")

    def _network_module(self):
        return self._network.module if isinstance(self._network, nn.DataParallel) else self._network

    def _historical_classifier_reference(self):
        network = self._network_module()
        rows = int(self._known_classes)
        if rows <= 0 or network.fc is None:
            return None
        return {
            "rows": rows,
            "weight": network.fc.weight[:rows].detach().clone(),
            "bias": network.fc.bias[:rows].detach().clone(),
        }

    def _assert_historical_classifier_unchanged(self, reference):
        if reference is None:
            return self._last_classifier_state_audit
        network = self._network_module()
        rows = int(reference["rows"])
        weight = network.fc.weight[:rows].detach()
        bias = network.fc.bias[:rows].detach()
        weight_drift = float((weight - reference["weight"]).abs().max().item())
        bias_drift = float((bias - reference["bias"]).abs().max().item())
        ok = torch.equal(weight, reference["weight"]) and torch.equal(
            bias, reference["bias"]
        )
        self._last_classifier_state_audit = {
            "ok": bool(ok),
            "checked": True,
            "historical_rows": rows,
            "max_weight_drift": weight_drift,
            "max_bias_drift": bias_drift,
        }
        if not ok:
            raise RuntimeError(
                "SD-LoRA historical classifier changed while learning the current task: "
                f"weight drift={weight_drift:.6g}, bias drift={bias_drift:.6g}."
            )
        logging.info(
            "Historical classifier audit passed for %d rows (bitwise unchanged).",
            rows,
        )
        return dict(self._last_classifier_state_audit)

    def classifier_state_audit(self):
        return dict(self._last_classifier_state_audit)

    def _coefficient_anchor_loss(self):
        network = self._network_module()
        backbone = getattr(network, 'backbone', None)
        if backbone is None or not hasattr(backbone, 'coefficient_anchor_loss'):
            return torch.zeros((), device=self._device)
        return backbone.coefficient_anchor_loss()


    def _init_train(self, train_loader, test_loader, optimizer, scheduler, logger=None):
        prog_bar = tqdm(range(self.args["init_epoch"]))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]
                loss = F.cross_entropy(logits, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            if scheduler is not None:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            # Global step for task 0: starts at 0
            gstep = epoch
            wall = time.time()
            if logger is not None:
                logger.add_scalar('task/id', 0, gstep, walltime=wall)
                logger.add_scalar('epoch/in_task', epoch, gstep, walltime=wall)
                logger.add_scalar('epoch/global', gstep, gstep, walltime=wall)
                logger.add_scalar('train/loss', losses / max(1, len(train_loader)), gstep, walltime=wall)
                logger.add_scalar('train/acc', train_acc, gstep, walltime=wall)

            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                if logger is not None:
                    logger.add_scalar('test/acc', test_acc, gstep, walltime=wall)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args["init_epoch"],
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args["init_epoch"],
                    losses / len(train_loader),
                    train_acc,
                )

            prog_bar.set_description(info)

        logging.info(info)
        # Do not close logger here; trainer will handle final flush/close after summaries

    def _update_representation(self, train_loader, test_loader, optimizer, scheduler, logger=None):
        prog_bar = tqdm(range(self.args["epochs"]))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            anchor_losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]

                fake_targets = targets - self._known_classes
                loss_clf = F.cross_entropy(
                    logits[:, self._known_classes :], fake_targets
                )
                # loss = loss_clf + 10* torch.mean(ortho_loss)
                anchor_loss = self._coefficient_anchor_loss()
                loss = loss_clf + anchor_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()
                anchor_losses += float(anchor_loss.detach().item())

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            if scheduler is not None:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            # Global step includes previous tasks epochs
            base = self.args["init_epoch"] + (self._cur_task - 1) * self.args["epochs"]
            gstep = base + epoch
            wall = time.time()
            if logger is not None:
                logger.add_scalar('task/id', self._cur_task, gstep, walltime=wall)
                logger.add_scalar('epoch/in_task', epoch, gstep, walltime=wall)
                logger.add_scalar('epoch/global', gstep, gstep, walltime=wall)
                logger.add_scalar('train/loss', losses / max(1, len(train_loader)), gstep, walltime=wall)
                logger.add_scalar(
                    'train/coefficient_anchor_loss',
                    anchor_losses / max(1, len(train_loader)),
                    gstep,
                    walltime=wall,
                )
                logger.add_scalar('train/acc', train_acc, gstep, walltime=wall)
            if epoch % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                if logger is not None:
                    logger.add_scalar('test/acc', test_acc, gstep, walltime=wall)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args["epochs"],
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args["epochs"],
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)
        logging.info(info)
        # Do not close logger here; trainer will handle final flush/close after summaries
