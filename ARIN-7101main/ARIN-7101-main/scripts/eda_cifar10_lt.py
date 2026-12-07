#!/usr/bin/env python3
"""EDA figures for a frozen CIFAR-10-LT split.

Count histogram and the imbalance-ratio table are written from the split file.
Sample grids and pixel statistics also need the local CIFAR-10 download.

Examples
--------
python scripts/eda_cifar10_lt.py
python scripts/eda_cifar10_lt.py --rho 10 100
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arin7101.dataset import CIFAR10LT
from arin7101.image_stats import channel_mean_std, per_image_mean
from arin7101.protocol import (
    DEFAULT_SEED,
    GROUP_DEFINITION,
    NUM_CLASSES,
    fisher_yates_shuffle,
    format_count_markdown,
    group_name_by_class,
    iter_count_rows,
    load_split,
    split_path,
)

ORIGINAL_COLOR = "#d0d5dd"
GROUP_COLORS = {
    "head": "#0072b2",
    "mid": "#56b4e9",
    "tail": "#d55e00",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rho", type=int, nargs="+", default=[10], help="Default: 10.")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Separate stream for the sample grid.")
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download CIFAR-10 if the sample grid and pixel stats need it.",
    )
    parser.add_argument(
        "--counts-only",
        action="store_true",
        help="Write the histogram and count table, and skip figures that need images.",
    )
    return parser.parse_args(argv)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_class_histogram(payload: dict, path: Path) -> None:
    rows = list(iter_count_rows(payload))
    rho = payload["rho"]
    x = np.arange(len(rows))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11.2, 5.5), constrained_layout=True)
    ax.bar(
        x - width / 2,
        [row["original"] for row in rows],
        width,
        color=ORIGINAL_COLOR,
        label="Original train",
        zorder=2,
    )
    for index, row in enumerate(rows):
        ax.bar(
            x[index] + width / 2,
            row["kept"],
            width,
            color=GROUP_COLORS[row["group"]],
            zorder=2,
        )
        ax.annotate(
            str(row["kept"]),
            xy=(x[index] + width / 2, row["kept"]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#222222",
        )
    peak = max(row["original"] for row in rows)
    ax.set_ylim(0, peak * 1.18)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([row["class_name"] for row in rows], rotation=25, ha="right")
    for tick, row in zip(ax.get_xticklabels(), rows):
        tick.set_color(GROUP_COLORS[row["group"]])
    ax.set_ylabel("Number of images")
    ax.set_xlabel(f"Class    long-tail total {payload['n_train']}    original total 50000")
    ax.set_title(
        f"CIFAR-10 train: original vs long-tail (rho={rho}, seed {payload['seed']})\n"
        "Colored bars are the frozen long-tail subset"
    )
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Patch(facecolor=ORIGINAL_COLOR, label="Original train"),
            Patch(facecolor=GROUP_COLORS["head"], label="Head"),
            Patch(facecolor=GROUP_COLORS["mid"], label="Mid"),
            Patch(facecolor=GROUP_COLORS["tail"], label="Tail"),
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_count_table(payload: dict, fig_dir: Path) -> None:
    rho = payload["rho"]
    markdown_path = fig_dir / f"cifar10_lt_rho{rho}_count_table.md"
    csv_path = fig_dir / f"cifar10_lt_rho{rho}_count_table.csv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(format_count_markdown(payload), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "class_name", "group", "original", "raw", "kept", "share", "ir"],
        )
        writer.writeheader()
        for row in iter_count_rows(payload):
            writer.writerow(
                {
                    "index": row["index"],
                    "class_name": row["class_name"],
                    "group": row["group"],
                    "original": row["original"],
                    "raw": f"{row['raw']:.6f}",
                    "kept": row["kept"],
                    "share": f"{row['share']:.6f}",
                    "ir": f"{row['ir']:.6f}",
                }
            )
    print(f"Wrote {markdown_path}")
    print(f"Wrote {csv_path}")


def save_sample_grid(train_set: CIFAR10LT, path: Path, n_show: int, seed: int) -> None:
    rng = random.Random(seed)
    group_of = group_name_by_class(
        {"head": train_set.groups["head"], "mid": train_set.groups["mid"], "tail": train_set.groups["tail"]}
    )
    picks: list[list[int]] = []
    for indices in train_set.indices_by_class:
        pool = list(indices)
        fisher_yates_shuffle(pool, rng)
        picks.append(pool[: min(n_show, len(pool))])
    fig, axes = plt.subplots(
        NUM_CLASSES,
        n_show,
        figsize=(n_show * 1.05, NUM_CLASSES * 1.08),
        squeeze=False,
    )
    for row in range(NUM_CLASSES):
        for col in range(n_show):
            ax = axes[row][col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col >= len(picks[row]):
                ax.axis("off")
                continue
            ax.imshow(train_set.cifar.data[picks[row][col]], interpolation="nearest")
            for spine in ax.spines.values():
                spine.set_color(GROUP_COLORS[group_of[row]])
                spine.set_linewidth(0.8)
        axes[row][0].annotate(
            (
                f"{train_set.class_names[row]}\n"
                f"{group_of[row].capitalize()}  n={train_set.train_class_counts[row]}"
            ),
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            color=GROUP_COLORS[group_of[row]],
            annotation_clip=False,
        )
    fig.suptitle(
        f"CIFAR-10-LT training samples (rho={train_set.rho}, {n_show} per class)",
        fontsize=13,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white", pad_inches=0.35)
    plt.close(fig)


def _fmt_channels(values: np.ndarray) -> str:
    return " | ".join(f"{float(value):.4f}" for value in values)


def save_pixel_stats(train_set: CIFAR10LT, test_set: CIFAR10LT, path: Path) -> None:
    full_train = train_set.cifar.data
    full_test = test_set.cifar.data
    long_tail = full_train[np.asarray(train_set.indices, dtype=np.int64)]
    for name, images in ("official train", full_train), ("long-tail train", long_tail), ("official test", full_test):
        if images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8:
            raise ValueError(f"{name} is not uint8 32x32x3, got {images.shape} {images.dtype}")
    blocks = []
    for label, images in (
        ("官方训练集", full_train),
        (f"长尾训练集 rho={train_set.rho}", long_tail),
        ("官方测试集", full_test),
    ):
        mean, std = channel_mean_std(images)
        blocks.append((label, images.shape[0], mean, std))

    group_of = group_name_by_class(train_set.groups)
    per_class = []
    for class_index, indices in enumerate(train_set.indices_by_class):
        images = full_train[np.asarray(indices, dtype=np.int64)]
        mean, _std = channel_mean_std(images)
        per_class.append((class_index, mean))

    lines = [
        f"# CIFAR-10-LT 像素统计（rho={train_set.rho}）",
        "",
        "全部官方 CIFAR-10 图像都是 32×32×3 RGB，dtype uint8。",
        "下表在像素除以 255 之后计算。标准差是总体标准差（除以 N）。",
        "",
        "| 划分 | 图像数 | R 均值 | G 均值 | B 均值 | R 标准差 | G 标准差 | B 标准差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, count, mean, std in blocks:
        lines.append(
            f"| {label} | {count} | {_fmt_channels(mean)} | {_fmt_channels(std)} |"
        )
    lines.extend(
        [
            "",
            "## 长尾训练集各类通道均值",
            "",
            "| 下标 | 类别 | 分组 | 图像数 | R 均值 | G 均值 | B 均值 |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for class_index, mean in per_class:
        lines.append(
            f"| {class_index} | {train_set.class_names[class_index]} | "
            f"{group_of[class_index].capitalize()} | {train_set.train_class_counts[class_index]} | "
            f"{_fmt_channels(mean)} |"
        )
    lines.extend(["", GROUP_DEFINITION, ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def save_pixel_mean_hist(train_set: CIFAR10LT, path: Path) -> None:
    group_of = group_name_by_class(train_set.groups)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    for group in ("head", "mid", "tail"):
        parts = []
        for class_index, indices in enumerate(train_set.indices_by_class):
            if group_of[class_index] != group:
                continue
            images = train_set.cifar.data[np.asarray(indices, dtype=np.int64)]
            parts.append(per_image_mean(images))
        values = np.concatenate(parts)
        ax.hist(
            values,
            bins=40,
            range=(0.0, 1.0),
            density=True,
            histtype="stepfilled",
            alpha=0.45,
            color=GROUP_COLORS[group],
            label=f"{group.capitalize()} (n={values.size})",
        )
        ax.axvline(float(values.mean()), color=GROUP_COLORS[group], linestyle="--", linewidth=1.2)
    ax.set_xlabel("Per-image mean pixel value, scaled to [0, 1]")
    ax.set_ylabel("Density")
    ax.set_title(f"CIFAR-10-LT train brightness by group (rho={train_set.rho})")
    ax.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_image_figures(args: argparse.Namespace) -> None:
    for rho in args.rho:
        train_set = CIFAR10LT(
            root=args.data_root,
            rho=rho,
            train=True,
            download=args.download,
            splits_dir=args.splits_dir,
        )
        test_set = CIFAR10LT(
            root=args.data_root,
            rho=rho,
            train=False,
            download=False,
            splits_dir=args.splits_dir,
        )
        sample_path = args.fig_dir / f"cifar10_lt_rho{rho}_samples.png"
        pixel_md = args.fig_dir / f"cifar10_lt_rho{rho}_pixel_stats.md"
        pixel_png = args.fig_dir / f"cifar10_lt_rho{rho}_pixel_mean_hist.png"
        save_sample_grid(train_set, sample_path, args.samples_per_class, args.seed)
        save_pixel_stats(train_set, test_set, pixel_md)
        save_pixel_mean_hist(train_set, pixel_png)
        print(f"Wrote {sample_path}")
        print(f"Wrote {pixel_md}")
        print(f"Wrote {pixel_png}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _style()
    for rho in args.rho:
        payload = load_split(split_path(rho, args.splits_dir))
        histogram_path = args.fig_dir / f"cifar10_lt_rho{rho}_class_hist.png"
        save_class_histogram(payload, histogram_path)
        write_count_table(payload, args.fig_dir)
        print(f"Wrote {histogram_path}")
    if args.counts_only:
        return 0
    try:
        write_image_figures(args)
    except RuntimeError as exc:
        print(f"Count figures were written, but image figures were not: {exc}", file=sys.stderr)
        print("Run python scripts/prepare_cifar10_lt.py to download CIFAR-10.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
