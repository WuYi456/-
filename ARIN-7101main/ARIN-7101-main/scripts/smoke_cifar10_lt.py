#!/usr/bin/env python3
"""Import and shape check for CIFAR10LT. This does not train a model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arin7101 import CIFAR10LT
from arin7101.dataset import load_official_cifar10
from arin7101.image_stats import channel_mean_std
from arin7101.protocol import (
    assert_indices_match_labels,
    assert_resample_matches,
    exponential_class_counts,
    load_split,
    split_path,
)

# Published CIFAR-10 training-set channel means, pixels scaled to [0, 1].
REFERENCE_TRAIN_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float64)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    root = REPO_ROOT / "data" / "raw"
    try:
        train10 = CIFAR10LT(root=root, rho=10, train=True, download=False)
        test10 = CIFAR10LT(root=root, rho=10, train=False, download=False)
        train100 = CIFAR10LT(root=root, rho=100, train=True, download=False)
        test100 = CIFAR10LT(root=root, rho=100, train=False, download=False)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        print("Run python scripts/prepare_cifar10_lt.py first.", file=sys.stderr)
        return 1

    counts10 = exponential_class_counts(10)
    counts100 = exponential_class_counts(100)
    check(sum(counts10) == 20434, f"rho=10 total {sum(counts10)}")
    check(sum(counts100) == 12408, f"rho=100 total {sum(counts100)}")
    check(len(train10) == sum(counts10), f"len(train rho=10)={len(train10)}")
    check(len(train100) == sum(counts100), f"len(train rho=100)={len(train100)}")
    check(len(test10) == 10000 and len(test100) == 10000, "test length")
    check(train10.class_counts == counts10, "rho=10 class_counts")
    check(train100.class_counts == counts100, "rho=100 class_counts")
    check(np.bincount(train10.targets).tolist() == counts10, "rho=10 label bincount")
    check(np.bincount(test10.targets).tolist() == [1000] * 10, "test set is balanced")
    check(test10.indices == list(range(10000)), "test set keeps official order")
    check(train10.groups["head"] == [0, 1, 2], str(train10.groups))
    check(train10.groups["mid"] == [3, 4, 5, 6], str(train10.groups))
    check(train10.groups["tail"] == [7, 8, 9], str(train10.groups))
    check(test10.train_class_counts == train10.train_class_counts, "test object exposes train counts")
    check(train10.targets[0] == 0, "class-major order starts at airplane")

    for class_index in range(10):
        small = set(train100.indices_by_class[class_index])
        large = set(train10.indices_by_class[class_index])
        check(small <= large, f"class {class_index}: rho=100 is not a subset of rho=10")

    picture, label = train10[0]
    check(picture.size == (32, 32) and picture.mode == "RGB", f"{picture.size} {picture.mode}")
    check(label == train10.targets[0], "getitem label")

    from torchvision.transforms import ToTensor

    tensor_set = CIFAR10LT(root=root, rho=10, train=True, transform=ToTensor())
    tensor, tensor_label = tensor_set[0]
    check(tuple(tensor.shape) == (3, 32, 32), f"tensor shape {tuple(tensor.shape)}")
    check(tensor.dtype.is_floating_point, str(tensor.dtype))
    check(isinstance(tensor_label, int), type(tensor_label).__name__)

    official_train, official_test, train_targets, test_targets = load_official_cifar10(root, download=False)
    first_index = train10.indices[0]
    check(np.array_equal(np.asarray(train10[0][0]), official_train.data[first_index]), "train pixels")
    check(np.array_equal(np.asarray(test10[0][0]), official_test.data[0]), "test pixels")
    check(test10[0][1] == int(official_test.targets[0]), "test label")

    for rho in (10, 100):
        payload = load_split(split_path(rho))
        assert_resample_matches(payload, train_targets, test_targets)
        assert_indices_match_labels(payload["train_indices_by_class"], train_targets, f"train rho={rho}")
        assert_indices_match_labels(payload["test_indices_by_class"], test_targets, f"test rho={rho}")
        print(f"rho={rho} matches a fresh sample  sha256={payload['train_indices_sha256']}")

    mean, std = channel_mean_std(official_train.data)
    if float(np.max(np.abs(mean - REFERENCE_TRAIN_MEAN))) > 5e-4:
        raise AssertionError(f"unexpected CIFAR-10 channel mean {mean.tolist()}")
    print("official train mean", np.round(mean, 4).tolist(), "std", np.round(std, 4).tolist())
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
