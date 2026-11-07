from __future__ import annotations

import numpy as np
import torch
from torch import nn

from utils.toolkit import accuracy, tensor2numpy


class BaseLearner:
    """Shared bookkeeping and classifier evaluation.

    Rehearsal-memory, NME and visualization utilities from the larger training
    framework are intentionally omitted because H-NoTA and SD-LoRA do not use
    them in the released experiments.
    """

    def __init__(self, args: dict):
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self._network: nn.Module | None = None
        self._old_network: nn.Module | None = None
        self._data_memory = np.array([])
        self._targets_memory = np.array([])
        self.topk = 5

        self._memory_size = int(args.get("memory_size", 0))
        self._memory_per_class = args.get("memory_per_class")
        self._fixed_memory = bool(args.get("fixed_memory", False))
        self._device = args["device"][0]
        self._multiple_gpus = args["device"]
        self.args = args

    @property
    def exemplar_size(self) -> int:
        if len(self._data_memory) != len(self._targets_memory):
            raise RuntimeError("Exemplar data and target lengths differ.")
        return len(self._targets_memory)

    @property
    def feature_dim(self) -> int:
        if isinstance(self._network, nn.DataParallel):
            return int(self._network.module.feature_dim)
        return int(self._network.feature_dim)

    def after_task(self) -> None:
        pass

    def eval_task(self):
        y_pred, y_true = self._eval_cnn(self.test_loader)
        return self._evaluate(y_pred, y_true), None

    def _evaluate(self, y_pred: np.ndarray, y_true: np.ndarray) -> dict:
        grouped = accuracy(
            y_pred.T[0], y_true, self._known_classes, int(self.args["increment"])
        )
        topk = min(self.topk, y_pred.shape[1])
        return {
            "grouped": grouped,
            "top1": grouped["total"],
            f"top{self.topk}": np.around(
                (y_pred[:, :topk].T == np.tile(y_true, (topk, 1))).sum()
                * 100
                / len(y_true),
                decimals=2,
            ),
        }

    def _get_memory(self):
        if len(self._data_memory) == 0:
            return None
        return self._data_memory, self._targets_memory

    def _compute_accuracy(self, model: nn.Module, loader) -> float:
        model.eval()
        correct = 0
        total = 0
        for _, inputs, targets in loader:
            inputs = inputs.to(self._device)
            with torch.no_grad():
                logits = model(inputs)["logits"]
            predictions = torch.argmax(logits, dim=1)
            correct += int((predictions.cpu() == targets).sum().item())
            total += int(targets.numel())
        if total == 0:
            raise ValueError("Cannot evaluate an empty data loader.")
        return float(np.around(correct * 100.0 / total, decimals=2))

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred = []
        y_true = []
        for _, inputs, targets in loader:
            inputs = inputs.to(self._device)
            with torch.no_grad():
                logits = self._network(inputs)["logits"]
            k = min(self.topk, int(logits.shape[1]))
            predictions = torch.topk(logits, k=k, dim=1, largest=True, sorted=True)[1]
            y_pred.append(tensor2numpy(predictions))
            y_true.append(tensor2numpy(targets))
        if not y_true:
            raise ValueError("Cannot evaluate an empty data loader.")
        return np.concatenate(y_pred), np.concatenate(y_true)
