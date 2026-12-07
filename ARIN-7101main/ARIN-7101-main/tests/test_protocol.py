"""Protocol tests that do not need the CIFAR-10 image files."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arin7101.protocol import (
    CLASS_NAMES,
    NUM_CLASSES,
    assign_groups,
    build_split_payload,
    exponential_class_counts,
    fisher_yates_shuffle,
    format_count_markdown,
    format_count_table,
    load_split,
    round_half_up,
    save_split,
    select_train_indices,
    split_path,
)

RHO10_COUNTS = [5000, 3871, 2997, 2321, 1797, 1391, 1077, 834, 646, 500]
RHO100_COUNTS = [5000, 2997, 1797, 1077, 646, 387, 232, 139, 83, 50]
# Digests of data/splits/cifar10_lt_rho{10,100}.json. A missing file or a
# rewritten index list fails this test; CI does not download CIFAR-10.
COMMITTED_TRAIN_SHA256 = {
    10: "f7e4085397471be1a6f5eb6350d5ba8e47522806ee9c19a0c5bac23a8c6eeb91",
    100: "a778262d21fba1763b483217f30f3b17d1cff652fe2b9867192ffc3f37160fcc",
}


def balanced_targets(per_class: int) -> np.ndarray:
    return np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), per_class)


class ProtocolTests(unittest.TestCase):
    def test_round_half_up_is_not_bankers_rounding(self) -> None:
        self.assertEqual(round_half_up(1.5), 2)
        self.assertEqual(round_half_up(2.5), 3)
        self.assertEqual(round(2.5), 2)

    def test_rho10_and_rho100_counts(self) -> None:
        # 5000 * 10 ** (-3/9) = 2320.794... rounds to 2321, not the truncated 2320.
        self.assertEqual(exponential_class_counts(10), RHO10_COUNTS)
        self.assertEqual(exponential_class_counts(100), RHO100_COUNTS)
        self.assertEqual(exponential_class_counts(10)[0], 5000)
        self.assertEqual(exponential_class_counts(10)[9], 500)
        self.assertEqual(exponential_class_counts(100)[9], 50)
        self.assertEqual(sum(RHO10_COUNTS), 20434)
        self.assertEqual(sum(RHO100_COUNTS), 12408)

    def test_rho_must_divide_n_max(self) -> None:
        with self.assertRaises(ValueError):
            exponential_class_counts(3)

    def test_rho_one_is_balanced(self) -> None:
        self.assertEqual(exponential_class_counts(1), [5000] * 10)

    def test_groups_follow_sample_size(self) -> None:
        groups = assign_groups(RHO10_COUNTS)
        self.assertEqual(groups["head"], [0, 1, 2])
        self.assertEqual(groups["mid"], [3, 4, 5, 6])
        self.assertEqual(groups["tail"], [7, 8, 9])
        self.assertEqual(assign_groups(RHO100_COUNTS), groups)

    def test_tie_breaks_toward_smaller_class_index(self) -> None:
        groups = assign_groups([10] * 10)
        self.assertEqual(groups["head"], [0, 1, 2])
        self.assertEqual(groups["mid"], [3, 4, 5, 6])
        self.assertEqual(groups["tail"], [7, 8, 9])

    def test_shuffle_is_a_permutation_and_uses_only_random(self) -> None:
        items = list(range(100))
        fisher_yates_shuffle(items, random.Random(42))
        self.assertEqual(sorted(items), list(range(100)))

    def test_sampler_is_deterministic_and_stays_inside_each_class(self) -> None:
        targets = balanced_targets(5000)
        counts = exponential_class_counts(10)
        first = select_train_indices(targets, counts, seed=42)
        second = select_train_indices(targets, counts, seed=42)
        other = select_train_indices(targets, counts, seed=43)
        self.assertEqual(first, second)
        self.assertNotEqual(first[9], other[9])
        self.assertEqual(first[0], list(range(5000)))
        # Locks the Fisher–Yates stream on this class-blocked label vector.
        # Official CIFAR-10 indices are the committed data/splits JSON files.
        self.assertEqual(first[1][:8], [5001, 5002, 5003, 5004, 5005, 5006, 5008, 5010])
        self.assertEqual(first[9][:8], [45012, 45033, 45037, 45039, 45041, 45056, 45057, 45060])
        for class_index, indices in enumerate(first):
            start = class_index * 5000
            self.assertEqual(len(indices), counts[class_index])
            self.assertEqual(indices, sorted(set(indices)))
            self.assertTrue(all(start <= index < start + 5000 for index in indices))

    def test_smaller_rho_count_is_a_subset_at_the_same_seed(self) -> None:
        targets = balanced_targets(5000)
        mild = select_train_indices(targets, exponential_class_counts(10), seed=42)
        severe = select_train_indices(targets, exponential_class_counts(100), seed=42)
        for class_index in range(NUM_CLASSES):
            self.assertTrue(set(severe[class_index]) <= set(mild[class_index]))

    def test_synthetic_split_roundtrip_and_table(self) -> None:
        # Class-blocked labels are not the official CIFAR-10 order. They exercise
        # the writer, the validator, and the count table without the image files.
        payload = build_split_payload(
            balanced_targets(5000),
            balanced_targets(1000),
            rho=10,
            seed=42,
        )
        self.assertEqual(payload["class_counts"], RHO10_COUNTS)
        self.assertEqual(payload["class_names"], list(CLASS_NAMES))
        self.assertEqual(payload["n_train"], 20434)
        self.assertEqual(payload["n_test"], 10000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cifar10_lt_rho10.json"
            save_split(path, payload)
            loaded = load_split(path)
        self.assertEqual(loaded["train_indices_by_class"], payload["train_indices_by_class"])
        table = format_count_table(loaded)
        markdown = format_count_markdown(loaded)
        self.assertIn("20434", table)
        self.assertIn("2321", markdown)
        self.assertIn("Head", markdown)
        self.assertIn("airplane", markdown)

    def test_committed_splits_match_the_protocol(self) -> None:
        expected = {10: RHO10_COUNTS, 100: RHO100_COUNTS}
        for rho, counts in expected.items():
            path = split_path(rho)
            self.assertTrue(path.is_file(), f"missing committed split: {path}")
            payload = load_split(path)
            self.assertEqual(payload["class_counts"], counts)
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["rho"], rho)
            self.assertEqual(payload["n_train"], sum(counts))
            self.assertEqual(payload["train_indices_sha256"], COMMITTED_TRAIN_SHA256[rho])
            self.assertEqual(len(payload["train_indices_by_class"][0]), counts[0])
            self.assertEqual(len(payload["train_indices_by_class"][9]), counts[9])


if __name__ == "__main__":
    unittest.main()
