from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import numpy as np
from torchvision import datasets, transforms

from utils.toolkit import split_images_labels


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class iData:
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None
    use_path = True


def build_transform(is_train, args=None):
    """Return the transforms used in the reported experiments."""
    input_size = 224
    if is_train:
        return [
            transforms.RandomResizedCrop(
                input_size,
                scale=(0.05, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]

    size = int((256 / 224) * input_size)
    return [
        transforms.Resize(size, interpolation=3),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
    ]


def _resolve_data_root(args: Mapping | None) -> Path:
    raw_root = str((args or {}).get("data_root", "./data"))
    path = Path(os.path.expandvars(raw_root)).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path.resolve()


def _load_imagefolder_splits(
    dataset_root: Path,
    *,
    dataset_name: str,
    expected_classes: int,
):
    train_dir = dataset_root / "train"
    test_dir = dataset_root / "test"
    for split_name, split_dir in (("train", train_dir), ("test", test_dir)):
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"{dataset_name} {split_name} directory does not exist: {split_dir}"
            )

    try:
        train_dataset = datasets.ImageFolder(str(train_dir))
        test_dataset = datasets.ImageFolder(str(test_dir))
    except (FileNotFoundError, RuntimeError) as error:
        raise RuntimeError(
            f"{dataset_name} must contain non-empty ImageFolder splits under "
            f"{dataset_root}/{{train,test}}/<class_name>/"
        ) from error

    if not train_dataset.samples or not test_dataset.samples:
        raise ValueError(
            f"{dataset_name} has an empty train or test split under {dataset_root}."
        )
    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        train_classes = set(train_dataset.class_to_idx)
        test_classes = set(test_dataset.class_to_idx)
        raise ValueError(
            f"{dataset_name} train/test class mappings differ. "
            f"Only in train: {sorted(train_classes - test_classes)}; "
            f"only in test: {sorted(test_classes - train_classes)}."
        )
    if len(train_dataset.classes) != expected_classes:
        raise ValueError(
            f"{dataset_name} must contain exactly {expected_classes} classes, "
            f"but found {len(train_dataset.classes)} under {dataset_root}."
        )

    return train_dataset, test_dataset


class _ImageFolderData(iData):
    dataset_directory: str
    dataset_label: str
    num_classes: int

    def __init__(self, args):
        super().__init__()
        self.args = args or {}
        self.train_trsf = build_transform(True, self.args)
        self.test_trsf = build_transform(False, self.args)
        self.common_trsf = []
        self.class_order = np.arange(self.num_classes).tolist()

    def _dataset_root(self) -> Path:
        return _resolve_data_root(self.args) / self.dataset_directory

    def download_data(self):
        train_dataset, test_dataset = _load_imagefolder_splits(
            self._dataset_root(),
            dataset_name=self.dataset_label,
            expected_classes=self.num_classes,
        )
        self.train_data, self.train_targets = split_images_labels(train_dataset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dataset.imgs)


class iImageNetA(_ImageFolderData):
    dataset_directory = "imagenet-a"
    dataset_label = "ImageNet-A"
    num_classes = 200


class iImageNetR(_ImageFolderData):
    dataset_directory = "imagenet-r"
    dataset_label = "ImageNet-R"
    num_classes = 200


class iDomainNet(_ImageFolderData):
    """Load one pre-built DomainNet domain in ImageFolder format.

    ``domainnet_domain='all'`` is deliberately literal: it loads
    ``<data_root>/domainnet/all``. It does not merge domains at runtime. The
    reported pooled-domain experiment used a pre-built ``all`` directory that
    combines the official train/test splits of all six domains.
    """

    dataset_directory = "domainnet"
    dataset_label = "DomainNet"
    num_classes = 345

    def __init__(self, args):
        super().__init__(args)
        domain = str(self.args.get("domainnet_domain", "real")).strip()
        if not domain or Path(domain).name != domain:
            raise ValueError(
                "domainnet_domain must be a single directory name such as "
                "'real' or 'all'."
            )
        self.domain = domain
        self.dataset_label = f"DomainNet ({domain})"

    def _dataset_root(self) -> Path:
        return _resolve_data_root(self.args) / self.dataset_directory / self.domain
