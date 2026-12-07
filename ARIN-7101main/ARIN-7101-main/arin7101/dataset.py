"""Dataset wrapper that loads CIFAR-10-LT from a frozen rho split."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

from arin7101.protocol import (
    CLASS_NAMES,
    NUM_CLASSES,
    TEST_SIZE,
    assert_indices_match_labels,
    default_repo_root,
    load_split,
    split_path,
)


def load_official_cifar10(root: str | Path, download: bool = False):
    """Load the official CIFAR-10 train and test sets in torchvision order."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    train_set = CIFAR10(root=str(root_path), train=True, download=download)
    test_set = CIFAR10(root=str(root_path), train=False, download=download)
    train_targets = np.asarray(train_set.targets, dtype=np.int64)
    test_targets = np.asarray(test_set.targets, dtype=np.int64)
    return train_set, test_set, train_targets, test_targets


class CIFAR10LT(Dataset):
    """CIFAR-10 with a frozen long-tail training split.

    ``train=True`` yields only the indices in ``data/splits/cifar10_lt_rho{rho}.json``.
    Iteration order is class-major (class 0 first) and indices are ascending inside
    each class. A training ``DataLoader`` should shuffle.

    ``train=False`` yields the official 10,000-image test set in its original order.
    Those images do not depend on ``rho``. ``rho`` still selects the split file so
    the test object carries the same Head/Mid/Tail groups and training counts.

    Attributes that later Baseline / Augmentation code can use:

    - ``class_counts``: images in this object, per class
    - ``train_class_counts``: frozen long-tail training counts
    - ``groups``: ``head`` / ``mid`` / ``tail`` class indices
    - ``indices``: official CIFAR-10 positions, in iteration order
    - ``cifar``: the underlying full official split (not subsampled)
    """

    def __init__(
        self,
        root: str | Path | None = None,
        rho: int = 10,
        train: bool = True,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        download: bool = False,
        splits_dir: str | Path | None = None,
    ) -> None:
        if isinstance(rho, bool) or not isinstance(rho, int):
            raise TypeError("rho must be an int, for example 10 or 100")
        if root is None:
            root = default_repo_root() / "data" / "raw"
        self.root = Path(root)
        self.rho = rho
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.class_names = CLASS_NAMES

        train_set, test_set, train_targets, test_targets = load_official_cifar10(
            self.root, download=download
        )
        payload = load_split(split_path(rho, splits_dir))
        if int(payload["rho"]) != rho:
            raise ValueError(f"split file rho={payload['rho']} does not match requested rho={rho}")

        assert_indices_match_labels(payload["train_indices_by_class"], train_targets, "train")
        assert_indices_match_labels(payload["test_indices_by_class"], test_targets, "test")

        self.seed = int(payload["seed"])
        self.n_max = int(payload["n_max"])
        self.train_class_counts = [int(count) for count in payload["class_counts"]]
        self.groups = {
            "head": [int(index) for index in payload["groups"]["head"]],
            "mid": [int(index) for index in payload["groups"]["mid"]],
            "tail": [int(index) for index in payload["groups"]["tail"]],
        }
        self.group_definition = str(payload["groups"]["definition"])
        self.imbalance_ratios = [float(value) for value in payload["imbalance_ratios"]]
        self.split_path = split_path(rho, splits_dir)

        if train:
            self.cifar = train_set
            self.indices_by_class = payload["train_indices_by_class"]
            self.indices = [index for row in self.indices_by_class for index in row]
            self.class_counts = list(self.train_class_counts)
        else:
            self.cifar = test_set
            self.indices_by_class = payload["test_indices_by_class"]
            covered = sorted(index for row in self.indices_by_class for index in row)
            if covered != list(range(TEST_SIZE)):
                raise ValueError("Test split is not the full official 10,000-image test set")
            # Official order. Do not regroup the test set by class.
            self.indices = list(range(test_targets.shape[0]))
            self.class_counts = [int(count) for count in payload["test_counts"]]

        self.targets = [int(self.cifar.targets[index]) for index in self.indices]
        observed = np.bincount(np.asarray(self.targets, dtype=np.int64), minlength=NUM_CLASSES)
        if observed.tolist() != self.class_counts:
            raise ValueError(
                f"Loaded class counts {observed.tolist()} do not match the split {self.class_counts}"
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        real_index = self.indices[index]
        image = self.cifar.data[real_index]
        # torchvision stores HWC uint8. Later transforms expect a PIL image.
        picture = Image.fromarray(image)
        target = self.targets[index]
        if self.transform is not None:
            picture = self.transform(picture)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return picture, target

    def __repr__(self) -> str:
        split = "train" if self.train else "test"
        return f"CIFAR10LT(split={split}, rho={self.rho}, len={len(self)})"
