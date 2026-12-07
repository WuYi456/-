"""Member C experiments. Run python -m experiments.main_experiment --help."""
import argparse
import copy
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arin7101 import CIFAR10LT
from experiments import common
from experiments.common import evaluate_model, get_device, set_seed
from experiments.models import build_cifar_resnet18

METRICS = ("overall_acc", "macro_f1", "head_f1", "mid_f1", "tail_f1")


def stratified_folds(targets, k, seed):
    labels = np.asarray(targets)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) < k:
            raise ValueError("Each class must have at least as many samples as folds")
        for fold, chunk in zip(folds, np.array_split(indices, k)):
            fold.extend(chunk.tolist())
    return [np.asarray(sorted(fold)) for fold in folds]


class PairedHead(torch.nn.Module):
    """The classifier is the only stochastic layer in this ResNet."""
    def __init__(self, linear, probability):
        super().__init__()
        self.linear = linear
        self.dropout = torch.nn.Dropout(probability)

    def forward(self, features):
        first = self.linear(self.dropout(features))
        if self.training:
            return first, self.linear(self.dropout(features))
        return first


def paired_loss(first, second, labels, alpha):
    ce = (F.cross_entropy(first, labels) + F.cross_entropy(second, labels)) / 2
    if alpha == 0:
        return ce
    p, q = first.log_softmax(dim=1), second.log_softmax(dim=1)
    symmetric_kl = (F.kl_div(p, q, reduction="batchmean", log_target=True)
                    + F.kl_div(q, p, reduction="batchmean", log_target=True)) / 2
    return ce + alpha * symmetric_kl


def fit(train, evaluation, groups, epsilon, alpha, args, device, seed):
    set_seed(seed)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = build_cifar_resnet18().to(device)
    if alpha is not None:
        model.fc = PairedHead(model.fc, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=epsilon)
    for epoch in range(args.epochs):
        model.train()
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images.to(device))
            labels = labels.to(device)
            loss = (loss_fn(prediction, labels) if alpha is None
                    else paired_loss(*prediction, labels, alpha))
            loss.backward()
            optimizer.step()
        print(f"epsilon={epsilon:g}, alpha={alpha}, epoch {epoch + 1}/{args.epochs}", flush=True)
    return evaluate_model(model, DataLoader(evaluation, batch_size=args.batch_size), groups, device)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    # The GitHub version has separate builders; the local version takes a training flag.
    if hasattr(common, "build_train_transform"):
        train_transform = common.build_train_transform(use_augmentation=True)
        eval_transform = common.build_eval_transform()
    else:
        train_transform = common.build_image_transform(training=True)
        eval_transform = common.build_image_transform()
    train = CIFAR10LT(root=args.data, rho=args.rho, train=True,
                      transform=train_transform, download=args.download)
    device = get_device()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory: {out}")
    config = {**vars(args), "use_augmentation": True, "train_transform": repr(train.transform),
              "eval_transform": repr(eval_transform), "device": str(device), "torch": str(torch.__version__)}
    (out / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    rows = []
    if args.stage == "main":
        evaluation = CIFAR10LT(root=args.data, rho=args.rho, train=False, transform=eval_transform)
        splits = [(0, train, evaluation)]
    else:
        evaluation = copy.copy(train)
        evaluation.transform = eval_transform
        folds = stratified_folds(train.targets, args.folds, args.seed)
        splits = []
        for i, val in enumerate(folds):
            indices = folds[1] if args.stage == "pilot" else np.concatenate(folds[:i] + folds[i+1:])
            splits.append((i+1, Subset(train, np.sort(indices)), Subset(evaluation, val)))
            if args.stage in ("sensitivity", "pilot"):
                break
    epsilons = sorted(set(args.grid) | {0.0, args.epsilon}) if args.stage == "sensitivity" else [0.0, args.epsilon]
    alphas = sorted(set(args.alpha_grid) | {0.0, args.alpha}) if args.stage == "sensitivity" else [0.0, args.alpha]
    settings = [("label_smoothing" if e else "baseline_ce", e, None) for e in epsilons]
    settings += [("rdrop" if a else "dropout_ce", 0.0, a) for a in alphas]
    for fold, training, valid in splits:
        for method, eps, alpha in settings:
            metrics = fit(training, valid, train.groups, eps, alpha, args, device, args.seed + fold)
            rows.append(dict(fold=fold, method=method, use_augmentation=True, epsilon=eps, alpha=alpha,
                             dropout=args.dropout if alpha is not None else 0.0,
                             **{m: metrics[m] for m in METRICS}))
            write_csv(out / "scores.csv", rows)
            suffix = f"eps{eps}" if alpha is None else f"alpha{alpha}"
            (out / f"fold{fold}_{suffix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.stage == "sensitivity":
        subprocess.run([sys.executable, Path(__file__).with_name("plot_sensitivity.py"),
                        out / "scores.csv", out / "sensitivity.png"], check=True)
    if args.stage == "cv":
        summary = []
        for method, eps, alpha in settings:
            row = {"method": method, "epsilon": eps, "alpha": alpha, "folds": args.folds}
            for metric in METRICS:
                values = [r[metric] for r in rows if r["method"] == method]
                row[metric + "_mean"] = np.mean(values)
                row[metric + "_std"] = np.std(values, ddof=1)
            summary.append(row)
        write_csv(out / "cv_summary.csv", summary)
    if args.stage != "sensitivity":
        comparisons = []
        for reference in ("label_smoothing", "dropout_ce"):
            differences = []
            for fold, _, _ in splits:
                scores = {r["method"]: r for r in rows if r["fold"] == fold}
                differences.append([scores["rdrop"][m] - scores[reference][m] for m in METRICS])
            comparison = {"method": "rdrop", "reference": reference, "n_splits": len(splits)}
            for i, metric in enumerate(METRICS):
                values = [diff[i] for diff in differences]
                comparison[metric + "_delta"] = np.mean(values)
                if len(values) > 1:
                    comparison[metric + "_delta_std"] = np.std(values, ddof=1)
            comparisons.append(comparison)
        write_csv(out / "paired_comparison.csv", comparisons)
    print(out.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["main", "sensitivity", "cv", "pilot"])
    p.add_argument("--rho", type=int, choices=[10, 100], default=100)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--grid", nargs="+", type=float, default=[0, 0.05, 0.1, 0.2])
    p.add_argument("--alpha", type=float, default=1.0, help="R-Drop symmetric KL coefficient")
    p.add_argument("--alpha-grid", nargs="+", type=float, default=[0, 0.5, 1, 2])
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--data", type=Path, default=ROOT / "data/raw")
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not 0 < args.dropout < 1 or not math.isfinite(args.alpha) or args.alpha <= 0:
        p.error("dropout must be in (0,1) and alpha must be finite and positive")
    if not all(math.isfinite(a) and a >= 0 for a in args.alpha_grid):
        p.error("alpha grid values must be finite and nonnegative")
    if args.epochs < 1 or args.batch_size < 1 or args.folds < 2:
        p.error("epochs and batch size must be positive; folds must be at least 2")
    if not 0 < args.epsilon < 1 or not all(0 <= e < 1 for e in args.grid):
        p.error("epsilon must be in (0,1) and grid values in [0,1)")
    args.output = args.output or ROOT / "experiments" / "results" / "augmented" / args.stage
    run(args)


if __name__ == "__main__":
    main()
