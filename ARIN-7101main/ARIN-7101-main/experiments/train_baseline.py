"""Baseline training script (no data augmentation, standard cross-entropy loss)."""

from __future__ import annotations

import argparse

import torch
from torch import nn

from experiments.common import (
    create_dataloaders,
    evaluate_model,
    get_device,
    save_experiment_result,
    set_seed,
)
from experiments.models import build_cifar_resnet18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10-LT Baseline model.")
    parser.add_argument("--rho", type=int, default=100, choices=[10, 100])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    train_loader, test_loader, train_dataset, _ = create_dataloaders(
        rho=args.rho,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_augmentation=False,
        seed=args.seed,
    )

    model = build_cifar_resnet18(num_classes=10, dropout_p=0.0).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_len = targets.size(0)
            running_loss += float(loss.item()) * batch_len
            total_samples += batch_len

        avg_train_loss = running_loss / max(total_samples, 1)
        eval_metrics = evaluate_model(model, test_loader, train_dataset.groups, device=device)
        epoch_record = {
            "epoch": float(epoch),
            "train_loss": avg_train_loss,
            "test_acc": eval_metrics["overall_acc"],
            "test_macro_f1": eval_metrics["macro_f1"],
            "test_head_f1": eval_metrics["head_f1"],
            "test_mid_f1": eval_metrics["mid_f1"],
            "test_tail_f1": eval_metrics["tail_f1"],
        }
        history.append(epoch_record)
        print(
            f"[Baseline rho={args.rho} seed={args.seed}] "
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"loss={avg_train_loss:.4f} | "
            f"acc={eval_metrics['overall_acc']:.4f} | "
            f"macro_f1={eval_metrics['macro_f1']:.4f} | "
            f"tail_f1={eval_metrics['tail_f1']:.4f}"
        )

    final_metrics = evaluate_model(model, test_loader, train_dataset.groups, device=device)
    run_name = f"baseline_rho{args.rho}_seed{args.seed}_ep{args.epochs}"
    result_payload = {
        "run_name": run_name,
        "experiment": "baseline",
        "rho": args.rho,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "train_class_counts": train_dataset.train_class_counts,
        "groups": train_dataset.groups,
        "history": history,
        "final_test_metrics": final_metrics,
    }
    saved_path = save_experiment_result(result_payload, run_name=run_name)
    print(f"Saved result to {saved_path}")


if __name__ == "__main__":
    main()