import argparse
import csv
from pathlib import Path

def plot_sensitivity(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("epsilon", "Label smoothing (epsilon)", [r for r in rows if not r.get("alpha")])]
    rdrop = [r for r in rows if r.get("alpha")]
    if rdrop:
        panels.append(("alpha", "R-Drop (KL weight)", rdrop))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False, sharey=True)
    for ax, (key, title, series) in zip(axes[0], panels):
        for metric in ("macro_f1", "head_f1", "tail_f1"):
            ax.plot([float(r[key]) for r in series], [float(r[metric]) for r in series], "o-", label=metric)
        ax.set(xlabel=title, ylabel="Validation F1", ylim=(0, 1))
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot sensitivity curves from scores.csv.")
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", nargs="?", type=Path, help="Default: sensitivity.png beside the CSV")
    args = parser.parse_args()
    with args.scores.open(encoding="utf-8-sig", newline="") as stream:
        plot_sensitivity(list(csv.DictReader(stream)), args.output or args.scores.with_name("sensitivity.png"))