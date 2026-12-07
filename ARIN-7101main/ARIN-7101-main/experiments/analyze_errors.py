"""Summarize saved confusion matrices and create error-analysis artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHOD_NAMES = {
    "fold0_eps0.0.json": "Baseline CE",
    "fold0_eps0.1.json": "Label smoothing (eps=0.1)",
    "fold0_alpha0.0.json": "Dropout CE (p=0.3)",
    "fold0_alpha1.0.json": "R-Drop (alpha=1, p=0.3)",
}


def load_matrix(path: Path, num_classes: int) -> np.ndarray:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if "confusion_matrix" not in payload:
        raise ValueError(f"{path} does not contain confusion_matrix")
    matrix = np.asarray(payload["confusion_matrix"], dtype=np.int64)
    if matrix.shape != (num_classes, num_classes) or np.any(matrix < 0):
        raise ValueError(
            f"{path} confusion_matrix must be a nonnegative "
            f"{num_classes}x{num_classes} matrix"
        )
    return matrix


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "experiments" / "results" / "augmented" / "main",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=ROOT / "data" / "splits" / "cifar10_lt_rho100.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    split = json.loads(args.split.read_text(encoding="utf-8"))
    class_names = split["class_names"]
    groups = {
        name: split["groups"][name]
        for name in ("head", "mid", "tail")
    }
    class_count = len(class_names)
    result_paths = [
        args.results_dir / filename
        for filename in METHOD_NAMES
        if (args.results_dir / filename).is_file()
    ]
    if not result_paths:
        raise FileNotFoundError(f"No supported main-experiment JSON files in {args.results_dir}")

    matrices = {
        METHOD_NAMES[path.name]: load_matrix(path, class_count)
        for path in result_paths
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rho = split["rho"]

    figure, axes = plt.subplots(2, 2, figsize=(16, 13), constrained_layout=True)
    image = None
    for axis, (method, matrix) in zip(axes.flat, matrices.items()):
        row_totals = matrix.sum(axis=1)
        if np.any(row_totals == 0):
            raise ValueError(f"{method} has a class with no true examples")
        normalized = matrix / row_totals[:, None]
        image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        axis.set_title(method)
        axis.set_xticks(range(class_count), class_names, rotation=45, ha="right")
        axis.set_yticks(range(class_count), class_names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks(np.arange(-0.5, class_count, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, class_count, 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=0.6)
        axis.tick_params(which="minor", bottom=False, left=False)
        for true_idx in range(class_count):
            for pred_idx in range(class_count):
                percentage = normalized[true_idx, pred_idx] * 100
                if percentage >= 5:
                    color = "white" if percentage > 50 else "black"
                    axis.text(
                        pred_idx,
                        true_idx,
                        f"{percentage:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color=color,
                    )

    if image is not None:
        figure.colorbar(image, ax=axes, label="Fraction of true-class examples")
    figure.suptitle(
        f"Row-normalized confusion matrices (rho={rho}; rows=true, columns=predicted)",
        fontsize=15,
    )
    figure_path = args.output_dir / f"confusion_matrix_rho{rho}_main.png"
    figure.savefig(figure_path, dpi=200)
    plt.close(figure)

    class_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    group_summaries: dict[str, dict[str, dict[str, float]]] = {}
    for method, matrix in matrices.items():
        supports = matrix.sum(axis=1)
        errors = supports - np.diag(matrix)
        predicted_counts = matrix.sum(axis=0)
        per_class_f1 = []
        for index in range(class_count):
            tp = int(matrix[index, index])
            denominator = int(supports[index] + predicted_counts[index])
            per_class_f1.append(2 * tp / denominator if denominator else 0.0)
            class_rows.append({
                "method": method,
                "class_index": index,
                "class_name": class_names[index],
                "group": next(name for name, ids in groups.items() if index in ids),
                "support": int(supports[index]),
                "errors": int(errors[index]),
                "error_rate": errors[index] / supports[index],
                "f1": per_class_f1[-1],
            })
            for predicted_idx in range(class_count):
                count = int(matrix[index, predicted_idx])
                if predicted_idx != index and count:
                    pair_rows.append({
                        "method": method,
                        "true_class": class_names[index],
                        "predicted_class": class_names[predicted_idx],
                        "errors": count,
                        "true_class_support": int(supports[index]),
                        "true_class_error_fraction": count / supports[index],
                    })

        group_summaries[method] = {}
        for group_name, class_ids in groups.items():
            group_support = int(supports[class_ids].sum())
            group_errors = int(errors[class_ids].sum())
            group_summaries[method][group_name] = {
                "macro_error_rate": float(np.mean(errors[class_ids] / supports[class_ids])),
                "weighted_error_rate": group_errors / group_support,
                "errors": group_errors,
                "error_share": group_errors / int(errors.sum()),
                "support": group_support,
                "macro_f1": float(np.mean(np.asarray(per_class_f1)[class_ids])),
            }

    class_csv = args.output_dir / f"class_error_rates_rho{rho}_main.csv"
    pairs_csv = args.output_dir / f"misclassification_pairs_rho{rho}_main.csv"
    write_csv(class_csv, class_rows)
    pair_rows.sort(key=lambda row: (row["method"], -row["errors"], row["true_class"]))
    write_csv(pairs_csv, pair_rows)

    report_path = args.output_dir / f"error_analysis_rho{rho}_main.md"
    report_lines = [
        f"# Error analysis (rho={rho}, main experiment)",
        "",
        "The matrices use true classes as rows and predicted classes as columns. "
        "Test support is taken directly from each matrix.",
        "",
        "| Method | Group | Support | Errors | Macro class error rate | Error share | Macro F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, summary in group_summaries.items():
        for group_name in ("head", "mid", "tail"):
            values = summary[group_name]
            report_lines.append(
                f"| {method} | {group_name.title()} | {values['support']} | "
                f"{values['errors']} | {values['macro_error_rate']:.1%} | "
                f"{values['error_share']:.1%} | {values['macro_f1']:.3f} |"
            )
    report_lines.extend([
        "",
        "## Largest directed confusions",
        "",
        "These are category-pair counts, not individual image examples.",
        "",
        "| Method | True class | Predicted class | Errors | Fraction of true class |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for method in matrices:
        top_pairs = sorted(
            (row for row in pair_rows if row["method"] == method),
            key=lambda row: (-row["errors"], row["true_class"]),
        )[:5]
        for row in top_pairs:
            report_lines.append(
                f"| {method} | {row['true_class']} | {row['predicted_class']} | "
                f"{row['errors']} | {row['true_class_error_fraction']:.1%} |"
            )
    report_lines.extend([
        "",
        "## Image-level limitation",
        "",
        "The saved experiment JSONs contain confusion matrices and class-level metrics, "
        "but no test-image IDs, per-image predictions, or model checkpoints. Therefore "
        "these results cannot identify or display real misclassified images. The pair "
        "counts above are the representative error evidence available from the saved data; "
        "image grids require rerunning evaluation while recording image IDs and predictions.",
        "",
    ])
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved {figure_path}")
    print(f"Saved {class_csv}")
    print(f"Saved {pairs_csv}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
