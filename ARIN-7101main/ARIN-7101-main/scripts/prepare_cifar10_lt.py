#!/usr/bin/env python3
"""Download official CIFAR-10 and write frozen CIFAR-10-LT split files.

Raw images go to ``data/raw/`` and must not be committed. The JSON files under
``data/splits/`` are the source of truth for the training subset.

Examples
--------
python scripts/prepare_cifar10_lt.py
python scripts/prepare_cifar10_lt.py --check
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arin7101.dataset import load_official_cifar10
from arin7101.protocol import (
    DEFAULT_SEED,
    N_MAX,
    assert_indices_match_labels,
    assert_resample_matches,
    build_split_payload,
    exponential_class_counts,
    format_count_table,
    load_split,
    save_split,
    split_path,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Directory for the official CIFAR-10 download. This path is gitignored.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=REPO_ROOT / "data" / "splits",
        help="Where to write cifar10_lt_rho{rho}.json.",
    )
    parser.add_argument(
        "--rho",
        type=int,
        nargs="+",
        default=[10, 100],
        help="Imbalance factors to freeze. Default: 10 100.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-max", type=int, default=N_MAX)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild the splits in memory and compare them to the JSON files. Do not write.",
    )
    return parser.parse_args(argv)


def download_cifar10(root: Path, attempts: int = 3):
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return load_official_cifar10(root, download=True)
        except Exception as exc:
            last_error = exc
            print(f"CIFAR-10 download/load failed ({attempt}/{attempts}): {exc}", file=sys.stderr)
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise SystemExit(f"Could not load official CIFAR-10 into {root}: {last_error}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for rho in args.rho:
        counts = exponential_class_counts(rho, n_max=args.n_max)
        print(f"rho={rho} target counts={counts} total={sum(counts)}", flush=True)

    print(f"Loading official CIFAR-10 into {args.data_root} (gitignored).", flush=True)
    _, _, train_targets, test_targets = download_cifar10(args.data_root)

    for rho in args.rho:
        path = split_path(rho, args.splits_dir)
        if args.check:
            payload = load_split(path)
            if int(payload["seed"]) != args.seed or int(payload["n_max"]) != args.n_max:
                print(
                    f"{path} was built with seed={payload['seed']} n_max={payload['n_max']}, "
                    f"not seed={args.seed} n_max={args.n_max}.",
                    file=sys.stderr,
                )
                return 1
            assert_resample_matches(payload, train_targets, test_targets)
            assert_indices_match_labels(payload["train_indices_by_class"], train_targets, "train")
            assert_indices_match_labels(payload["test_indices_by_class"], test_targets, "test")
            print(format_count_table(payload))
            print(f"OK  {path}")
            print()
            continue

        payload = build_split_payload(
            train_targets,
            test_targets,
            rho=rho,
            seed=args.seed,
            n_max=args.n_max,
        )
        save_split(path, payload)
        reloaded = load_split(path)
        assert_resample_matches(reloaded, train_targets, test_targets)
        assert_indices_match_labels(reloaded["train_indices_by_class"], train_targets, "train")
        assert_indices_match_labels(reloaded["test_indices_by_class"], test_targets, "test")
        print(format_count_table(reloaded))
        print(f"Wrote {path}")
        print(f"train_indices_sha256={reloaded['train_indices_sha256']}")
        print()

    print("Raw CIFAR-10 stays under data/raw and is gitignored.")
    print("Commit data/splits only when you intend to change the frozen indices.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
