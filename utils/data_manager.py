import logging

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from utils.data import iDomainNet, iImageNetA, iImageNetR


class DataManager(object):
    def __init__(self, dataset_name, shuffle, seed, init_cls, increment, args):
        self.args = args
        self.dataset_name = dataset_name
        self._setup_data(dataset_name, shuffle, seed)
        num_classes = len(self._class_order)
        custom_increments = self.args.get("increments", None) if isinstance(self.args, dict) else None

        if custom_increments is not None:
            if not isinstance(custom_increments, (list, tuple)) or len(custom_increments) == 0:
                raise ValueError("'increments' must be a non-empty list when provided.")
            parsed = [int(x) for x in custom_increments]
            if any(x <= 0 for x in parsed):
                raise ValueError("All values in 'increments' must be positive.")
            total = sum(parsed)
            if total > num_classes:
                raise ValueError(
                    f"Sum of 'increments' ({total}) exceeds number of classes ({num_classes})."
                )
            self._increments = parsed
            if total < num_classes:
                self._increments.append(num_classes - total)
        else:
            if init_cls <= 0 or increment <= 0:
                raise ValueError("init_cls and increment must both be positive.")
            if init_cls > num_classes:
                raise ValueError(
                    f"init_cls ({init_cls}) exceeds number of classes ({num_classes})."
                )
            self._increments = [init_cls]
            while sum(self._increments) + increment < num_classes:
                self._increments.append(increment)
            offset = num_classes - sum(self._increments)
            if offset > 0:
                self._increments.append(offset)

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, task):
        return self._increments[task]

    @property
    def nb_classes(self):
        return len(self._class_order)

    def get_dataset(
        self, indices, source, mode, appendent=None, ret_data=False, m_rate=None
    ):
        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError("Unknown data source {}.".format(source))

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "flip":
            trsf = transforms.Compose(
                [
                    *self._test_trsf,
                    transforms.RandomHorizontalFlip(p=1.0),
                    *self._common_trsf,
                ]
            )
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError("Unknown mode {}.".format(mode))

        data, targets = [], []
        cap_key = "max_train_samples_per_class" if source == "train" else "max_test_samples_per_class"
        sample_cap = self.args.get(cap_key, self.args.get("samples_per_class"))
        if sample_cap is not None:
            sample_cap = int(sample_cap)
            if sample_cap <= 0:
                raise ValueError(f"{cap_key}/samples_per_class must be positive when provided.")
        for idx in indices:
            if m_rate is None:
                class_data, class_targets = self._select(
                    x, y, low_range=idx, high_range=idx + 1
                )
            else:
                class_data, class_targets = self._select_rmm(
                    x, y, low_range=idx, high_range=idx + 1, m_rate=m_rate
                )
            if sample_cap is not None:
                class_data = class_data[:sample_cap]
                class_targets = class_targets[:sample_cap]
            data.append(class_data)
            targets.append(class_targets)

        if appendent is not None and len(appendent) != 0:
            appendent_data, appendent_targets = appendent
            data.append(appendent_data)
            targets.append(appendent_targets)

        data, targets = np.concatenate(data), np.concatenate(targets)
        dataset = DummyDataset(data, targets, trsf, self.use_path)
        if ret_data:
            return data, targets, dataset
        return dataset

    def _setup_data(self, dataset_name, shuffle, seed):
        idata = _get_idata(dataset_name, self.args)
        idata.download_data()

        self._train_data, self._train_targets = idata.train_data, idata.train_targets
        self._test_data, self._test_targets = idata.test_data, idata.test_targets
        self.use_path = idata.use_path
        self._train_trsf = idata.train_trsf
        self._test_trsf = idata.test_trsf
        self._common_trsf = idata.common_trsf

        natural_order = list(range(len(np.unique(self._train_targets))))
        configured_order = self.args.get("class_order") if isinstance(self.args, dict) else None
        if configured_order is not None:
            configured_order = [int(x) for x in configured_order]
            if sorted(configured_order) != natural_order:
                raise ValueError(
                    "Configured class_order must be a permutation of all dataset class indices."
                )
            order = configured_order
        elif shuffle:
            # Seed the class-order permutation independently of model setup.
            np.random.seed(seed)
            order = np.random.permutation(len(natural_order)).tolist()
        else:
            order = idata.class_order
            if len(order) != len(natural_order):
                logging.warning(
                    "class_order length mismatch (%d vs %d), fallback to natural order.",
                    len(order),
                    len(natural_order),
                )
                order = natural_order
        self._class_order = order
        logging.info("Class order: %s", self._class_order)

        self._train_targets = _map_new_class_index(
            self._train_targets, self._class_order
        )
        self._test_targets = _map_new_class_index(self._test_targets, self._class_order)

    @staticmethod
    def _select(x, y, low_range, high_range):
        idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        return x[idxes], y[idxes]

    @staticmethod
    def _select_rmm(x, y, low_range, high_range, m_rate):
        if m_rate is None:
            raise ValueError("m_rate must be provided.")
        if m_rate != 0:
            idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
            selected_idxes = np.random.randint(
                0, len(idxes), size=int((1 - m_rate) * len(idxes))
            )
            new_idxes = np.sort(idxes[selected_idxes])
        else:
            new_idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        return x[new_idxes], y[new_idxes]


class DummyDataset(Dataset):
    def __init__(self, images, labels, trsf, use_path=True):
        if len(images) != len(labels):
            raise ValueError("Data and label counts differ.")
        self.images = images
        self.labels = labels
        self.trsf = trsf
        self.use_path = use_path

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.use_path:
            image = self.trsf(pil_loader(self.images[idx]))
        else:
            image = self.trsf(Image.fromarray(self.images[idx]))
        return idx, image, self.labels[idx]


def _map_new_class_index(y, order):
    return np.array([order.index(value) for value in y])


def _get_idata(dataset_name, args=None):
    name = dataset_name.lower()
    if name == "imageneta":
        return iImageNetA(args)
    if name == "imagenetr":
        return iImageNetR(args)
    if name == "domainnet":
        return iDomainNet(args)
    raise NotImplementedError(
        f"Unknown dataset {dataset_name!r}. Supported datasets: "
        "imageneta, imagenetr, domainnet."
    )


def pil_loader(path):
    with open(path, "rb") as file_handle:
        return Image.open(file_handle).convert("RGB")
