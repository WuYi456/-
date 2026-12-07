"""Shared utilities for CIFAR-10-LT experiments under ARIN 7101."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from arin7101 import CIFAR10LT

# Official CIFAR-10 pixel statistics in [0, 1] from repository README.
CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


def repo_root() -> Path:
    """Return repository root directory containing data/, arin7101/, and experiments/."""
    return Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select GPU if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_eval_transform() -> transforms.Compose:
    """Deterministic evaluation transform for validation and official test set."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def build_train_transform(use_augmentation: bool) -> transforms.Compose:
    """Training transform: optional crop/flip augmentation followed by normalization."""
    step_list: list[Any] = []
    if use_augmentation:
        step_list.append(transforms.RandomCrop(32, padding=4))
        step_list.append(transforms.RandomHorizontalFlip())
    step_list.append(transforms.ToTensor())
    step_list.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    return transforms.Compose(step_list)


def create_dataloaders(
    rho: int,
    batch_size: int,
    num_workers: int,
    use_augmentation: bool,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, CIFAR10LT, CIFAR10LT]:
    """Create train and official test DataLoaders using frozen CIFAR10LT splits."""
    root_dir = repo_root() / "data" / "raw"
    train_tf = build_train_transform(use_augmentation=use_augmentation)
    eval_tf = build_eval_transform()

    train_dataset = CIFAR10LT(
        root=root_dir,
        rho=rho,
        train=True,
        transform=train_tf,
        download=False,
    )
    test_dataset = CIFAR10LT(
        root=root_dir,
        rho=rho,
        train=False,
        transform=eval_tf,
        download=False,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader, train_dataset, test_dataset


def compute_per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Compute per-class F1 scores without external dependencies."""
    f1_scores = np.zeros(num_classes, dtype=np.float64)
    for class_idx in range(num_classes):
        tp = float(np.sum((y_true == class_idx) & (y_pred == class_idx)))
        fp = float(np.sum((y_true != class_idx) & (y_pred == class_idx)))
        fn = float(np.sum((y_true == class_idx) & (y_pred != class_idx)))
        denom = 2.0 * tp + fp + fn
        if denom > 0.0:
            f1_scores[class_idx] = (2.0 * tp) / denom
        else:
            f1_scores[class_idx] = 0.0
    return f1_scores


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> list[list[int]]:
    """Compute num_classes x num_classes confusion matrix where rows=true and cols=pred."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_val, p_val in zip(y_true, y_pred):
        cm[int(t_val), int(p_val)] += 1
    return cm.tolist()


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    groups: dict[str, list[int]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate overall accuracy, macro F1, group F1s, and confusion matrix."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, targets in data_loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    overall_acc = float(np.mean(y_true == y_pred))
    per_class_f1 = compute_per_class_f1(y_true, y_pred, num_classes=10)
    macro_f1 = float(np.mean(per_class_f1))

    group_f1: dict[str, float] = {}
    for group_name in ("head", "mid", "tail"):
        indices = groups[group_name]
        group_f1[group_name] = float(np.mean(per_class_f1[indices]))

    return {
        "overall_acc": overall_acc,
        "macro_f1": macro_f1,
        "head_f1": group_f1["head"],
        "mid_f1": group_f1["mid"],
        "tail_f1": group_f1["tail"],
        "per_class_f1": [float(x) for x in per_class_f1],
        "confusion_matrix": compute_confusion_matrix(y_true, y_pred, num_classes=10),
    }


def save_experiment_result(result: dict[str, Any], run_name: str) -> Path:
    """Save full result dictionary as JSON and summary row as CSV under experiments/results/."""
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{run_name}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = out_dir / "summary.csv"
    final_metrics = result["final_test_metrics"]
    row = {
        "run_name": run_name,
        "experiment": result["experiment"],
        "rho": result["rho"],
        "seed": result["seed"],
        "epochs": result["epochs"],
        "overall_acc": round(final_metrics["overall_acc"], 6),
        "macro_f1": round(final_metrics["macro_f1"], 6),
        "head_f1": round(final_metrics["head_f1"], 6),
        "mid_f1": round(final_metrics["mid_f1"], 6),
        "tail_f1": round(final_metrics["tail_f1"], 6),
    }

    file_exists = csv_path.is_file()
    fieldnames = list(row.keys())
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return json_path