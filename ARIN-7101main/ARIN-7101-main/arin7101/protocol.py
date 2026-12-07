"""CIFAR-10-LT exponential long-tail counts and frozen split files.

Training-set size of class ``i`` follows

    n_i = n_max * rho ** (-i / (C - 1))

with ``C = 10`` and ``n_max = 5000``. Intermediate values use round-half-up
(``floor(x + 0.5)``). Endpoints are exact: ``n_0 = n_max`` and
``n_{C-1} = n_max / rho``.

The committed JSON files under ``data/splits/`` are the source of truth for
which training indices every teammate uses. ``random.Random.random`` drives a
Fisher–Yates shuffle so a fresh run of the prepare script reproduces those
indices; ``random.shuffle`` itself is not version-stable in CPython.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

CLASS_NAMES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
NUM_CLASSES = 10
N_MAX = 5000
DEFAULT_SEED = 42
OFFICIAL_TRAIN_PER_CLASS = 5000
OFFICIAL_TEST_PER_CLASS = 1000
TRAIN_SIZE = OFFICIAL_TRAIN_PER_CLASS * NUM_CLASSES
TEST_SIZE = OFFICIAL_TEST_PER_CLASS * NUM_CLASSES
FORMAT_VERSION = 1
PROTOCOL_NAME = "CIFAR-10-LT-exponential"
N_HEAD = 3
N_TAIL = 3

GROUP_DEFINITION = (
    "Head = the 3 classes with the most training samples; "
    "Tail = the 3 classes with the fewest; "
    "Mid = the remaining 4. "
    "Ties break toward the smaller class index (treated as more head-like)."
)
COUNT_RULE = {
    "formula": "n_i = n_max * rho ** (-i / (C - 1))",
    "C": NUM_CLASSES,
    "intermediate": "round-half-up, floor(x + 0.5)",
    "n_0": "n_max",
    "n_last": "n_max / rho",
}
SAMPLING_SPEC = {
    "generator": "random.Random",
    "algorithm": "fisher-yates-random-random",
    "class_order": "0..9",
    "pool": "all official training indices of that class",
    "keep": "first n_i after the shuffle, then store sorted ascending",
    "index_reference": "torchvision.datasets.CIFAR10 official order",
}

_REQUIRED_KEYS = (
    "format_version",
    "dataset",
    "protocol",
    "seed",
    "rho",
    "n_max",
    "num_classes",
    "class_names",
    "count_rule",
    "sampling",
    "class_counts",
    "class_counts_raw",
    "original_train_counts",
    "test_counts",
    "imbalance_ratios",
    "groups",
    "train_indices_by_class",
    "test_indices_by_class",
    "train_indices_sha256",
    "n_train",
    "n_test",
)


def default_repo_root() -> Path:
    """Repository root that contains ``scripts/prepare_cifar10_lt.py``."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "scripts" / "prepare_cifar10_lt.py").is_file():
            return candidate
    return here.parent


def split_path(rho: int, splits_dir: str | Path | None = None) -> Path:
    directory = Path(splits_dir) if splits_dir is not None else default_repo_root() / "data" / "splits"
    return directory / f"cifar10_lt_rho{int(rho)}.json"


def round_half_up(value: float) -> int:
    """Round a non-negative value to the nearest integer, with halves going up.

    This is not Python's built-in ``round``, which uses bankers' rounding.
    """
    if value < 0:
        raise ValueError(f"round_half_up expects a non-negative value, got {value}")
    return int(math.floor(value + 0.5))


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def exponential_raw_counts(rho: int, n_max: int = N_MAX) -> list[float]:
    """Formula values before the integer rule, including both endpoints."""
    rho = _require_positive_int(rho, "rho")
    n_max = _require_positive_int(n_max, "n_max")
    last = NUM_CLASSES - 1
    return [n_max * (rho ** (-i / last)) for i in range(NUM_CLASSES)]


def exponential_class_counts(rho: int, n_max: int = N_MAX) -> list[int]:
    """Integer CIFAR-10-LT class counts for one imbalance factor.

    ``n_0`` is ``n_max`` and ``n_9`` is exactly ``n_max / rho``. Intermediate
    classes use round-half-up of the exponential formula.
    """
    rho = _require_positive_int(rho, "rho")
    n_max = _require_positive_int(n_max, "n_max")
    if n_max % rho != 0:
        raise ValueError(
            f"n_max={n_max} is not divisible by rho={rho}; "
            "the tail count must be exactly n_max / rho"
        )
    raw = exponential_raw_counts(rho, n_max)
    last = NUM_CLASSES - 1
    counts: list[int] = []
    for class_index, value in enumerate(raw):
        if class_index == 0:
            counts.append(n_max)
        elif class_index == last:
            counts.append(n_max // rho)
        else:
            counts.append(round_half_up(value))
    if any(count <= 0 for count in counts):
        raise ValueError(f"class counts must be positive, got {counts}")
    if any(counts[i] < counts[i + 1] for i in range(last)):
        raise ValueError(
            "rounded counts are not in non-increasing class-index order: "
            f"{counts}"
        )
    return counts


def assign_groups(
    counts: list[int],
    n_head: int = N_HEAD,
    n_tail: int = N_TAIL,
) -> dict[str, list[int]]:
    """Head / Mid / Tail class indices from training counts.

    Head is the ``n_head`` classes with the most samples. Tail is the
    ``n_tail`` classes with the fewest. Mid is everyone else. A tie breaks
    toward the smaller class index, which is treated as more head-like.
    """
    if len(counts) != NUM_CLASSES:
        raise ValueError(f"expected {NUM_CLASSES} counts, got {len(counts)}")
    if n_head < 1 or n_tail < 1 or n_head + n_tail > NUM_CLASSES:
        raise ValueError(f"invalid head/tail sizes: head={n_head}, tail={n_tail}")
    order = sorted(range(NUM_CLASSES), key=lambda index: (-counts[index], index))
    head = sorted(order[:n_head])
    tail = sorted(order[-n_tail:])
    mid = sorted(set(range(NUM_CLASSES)) - set(head) - set(tail))
    return {"head": head, "mid": mid, "tail": tail}


def group_name_by_class(groups: dict) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for name in ("head", "mid", "tail"):
        for class_index in groups[name]:
            mapping[int(class_index)] = name
    if set(mapping) != set(range(NUM_CLASSES)) or len(mapping) != NUM_CLASSES:
        raise ValueError("Head/Mid/Tail must partition classes 0..9")
    return mapping


def imbalance_ratios(counts: list[int]) -> list[float]:
    """``n_max / n_i`` rounded to 6 decimal places. ``n_max`` is ``max(counts)``."""
    largest = max(counts)
    return [float(f"{largest / count:.6f}") for count in counts]


def fisher_yates_shuffle(items: list[int], rng: random.Random) -> None:
    """Shuffle ``items`` in place using only ``rng.random()``.

    CPython guarantees ``Random.random`` across versions. ``Random.shuffle``
    does not, so the permutation lives here.
    """
    for i in range(len(items) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        items[i], items[j] = items[j], items[i]


def select_train_indices(
    targets: np.ndarray,
    counts: list[int],
    seed: int,
) -> list[list[int]]:
    """Keep ``counts[c]`` official training indices for each class.

    One ``random.Random(seed)`` stream shuffles classes ``0`` through ``9`` in
    order. Each shuffle covers that class's full official pool, then the first
    ``n_i`` positions are kept. Stored indices are sorted ascending. Because
    ``n_i`` does not change the permutation, a smaller count at the same seed
    is a prefix of the same shuffle and therefore a subset of the larger count.
    """
    if len(counts) != NUM_CLASSES:
        raise ValueError(f"expected {NUM_CLASSES} class counts, got {len(counts)}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    labels = np.asarray(targets)
    rng = random.Random(seed)
    selected: list[list[int]] = []
    for class_index, n_keep in enumerate(counts):
        if isinstance(n_keep, bool) or not isinstance(n_keep, int) or n_keep < 0:
            raise ValueError(f"class {class_index} count must be a non-negative int")
        pool = [int(index) for index in np.flatnonzero(labels == class_index)]
        if n_keep > len(pool):
            raise ValueError(
                f"class {class_index} ({CLASS_NAMES[class_index]}) has {len(pool)} "
                f"training images, cannot keep {n_keep}"
            )
        fisher_yates_shuffle(pool, rng)
        selected.append(sorted(pool[:n_keep]))
    return selected


def official_test_indices_by_class(targets: np.ndarray) -> list[list[int]]:
    """Every official test index, grouped by class and sorted. Nothing is dropped."""
    labels = np.asarray(targets)
    return [
        [int(index) for index in np.flatnonzero(labels == class_index)]
        for class_index in range(NUM_CLASSES)
    ]


def train_indices_sha256(indices_by_class: list[list[int]]) -> str:
    hasher = hashlib.sha256()
    for class_indices in indices_by_class:
        hasher.update(len(class_indices).to_bytes(8, "little"))
        for index in class_indices:
            hasher.update(int(index).to_bytes(8, "little", signed=False))
    return hasher.hexdigest()


def _require_balanced_labels(targets: np.ndarray, per_class: int, split_name: str) -> np.ndarray:
    labels = np.asarray(targets)
    expected_size = per_class * NUM_CLASSES
    if labels.ndim != 1 or labels.shape[0] != expected_size:
        raise ValueError(
            f"{split_name} has shape {getattr(labels, 'shape', None)}, expected ({expected_size},)"
        )
    if int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES:
        raise ValueError(f"{split_name} labels must be in 0..{NUM_CLASSES - 1}")
    counts = np.bincount(labels.astype(np.int64), minlength=NUM_CLASSES)
    expected = np.full(NUM_CLASSES, per_class, dtype=int)
    if not np.array_equal(counts, expected):
        raise ValueError(f"{split_name} is not balanced; bincount={counts.tolist()}")
    return labels.astype(np.int64, copy=False)


def _as_int_list(values, name: str) -> list[int]:
    if not isinstance(values, list) or len(values) != NUM_CLASSES:
        raise ValueError(f"{name} must be a list of length {NUM_CLASSES}")
    converted: list[int] = []
    for class_index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name}[{class_index}] must be an int, got {value!r}")
        converted.append(value)
    return converted


def _as_int_matrix(value, name: str) -> list[list[int]]:
    if not isinstance(value, list) or len(value) != NUM_CLASSES:
        raise ValueError(f"{name} must be {NUM_CLASSES} lists")
    rows: list[list[int]] = []
    for class_index, row in enumerate(value):
        if not isinstance(row, list):
            raise ValueError(f"{name}[{class_index}] must be a list")
        converted: list[int] = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"{name}[{class_index}] contains a non-integer {item!r}")
            converted.append(int(item))
        rows.append(converted)
    return rows


def _validate_index_rows(
    rows: list[list[int]],
    expected_counts: list[int],
    upper_bound: int,
    *,
    name: str,
    cover_all: bool,
) -> None:
    seen: set[int] = set()
    for class_index, (indices, expected) in enumerate(zip(rows, expected_counts)):
        if len(indices) != expected:
            raise ValueError(
                f"{name} class {class_index} has {len(indices)} indices, expected {expected}"
            )
        previous = -1
        for index in indices:
            if index < 0 or index >= upper_bound:
                raise ValueError(f"{name} index {index} is outside 0..{upper_bound - 1}")
            if index <= previous:
                raise ValueError(f"{name} class {class_index} indices must be strictly increasing")
            if index in seen:
                raise ValueError(f"duplicate {name} index {index}")
            seen.add(index)
            previous = index
    if cover_all and seen != set(range(upper_bound)):
        raise ValueError(f"{name} indices must be exactly 0..{upper_bound - 1} once")


def _clean_raw(values: list[float]) -> list[str]:
    return [f"{value:.6f}" for value in values]


def build_split_payload(
    train_targets: np.ndarray,
    test_targets: np.ndarray,
    rho: int,
    seed: int = DEFAULT_SEED,
    n_max: int = N_MAX,
) -> dict:
    """Build the frozen-split document from official CIFAR-10 label vectors."""
    train_labels = _require_balanced_labels(train_targets, OFFICIAL_TRAIN_PER_CLASS, "CIFAR-10 train")
    test_labels = _require_balanced_labels(test_targets, OFFICIAL_TEST_PER_CLASS, "CIFAR-10 test")
    counts = exponential_class_counts(rho, n_max=n_max)
    raw = exponential_raw_counts(rho, n_max=n_max)
    groups = assign_groups(counts)
    train_indices = select_train_indices(train_labels, counts, seed)
    test_indices = official_test_indices_by_class(test_labels)
    payload = {
        "format_version": FORMAT_VERSION,
        "dataset": "CIFAR-10",
        "protocol": PROTOCOL_NAME,
        "seed": seed,
        "rho": rho,
        "n_max": n_max,
        "num_classes": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "count_rule": dict(COUNT_RULE),
        "sampling": dict(SAMPLING_SPEC),
        "class_counts": counts,
        "class_counts_raw": _clean_raw(raw),
        "original_train_counts": np.bincount(train_labels, minlength=NUM_CLASSES).astype(int).tolist(),
        "test_counts": np.bincount(test_labels, minlength=NUM_CLASSES).astype(int).tolist(),
        "imbalance_ratios": imbalance_ratios(counts),
        "groups": {
            "definition": GROUP_DEFINITION,
            "head": groups["head"],
            "mid": groups["mid"],
            "tail": groups["tail"],
        },
        "train_indices_by_class": train_indices,
        "test_indices_by_class": test_indices,
        "train_indices_sha256": train_indices_sha256(train_indices),
        "n_train": int(sum(counts)),
        "n_test": int(TEST_SIZE),
    }
    validate_split_payload(payload)
    return payload


def validate_split_payload(payload: dict) -> None:
    """Raise ``ValueError`` when a split document does not match this protocol."""
    if not isinstance(payload, dict):
        raise ValueError("split payload must be a JSON object")
    missing = [key for key in _REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"split payload is missing keys: {missing}")
    if payload["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {payload['format_version']!r}")
    if payload["dataset"] != "CIFAR-10" or payload["protocol"] != PROTOCOL_NAME:
        raise ValueError("split payload is not a CIFAR-10-LT exponential split")
    if payload["num_classes"] != NUM_CLASSES or list(payload["class_names"]) != list(CLASS_NAMES):
        raise ValueError("class names must be the official CIFAR-10 order")
    rho = payload["rho"]
    n_max = payload["n_max"]
    seed = payload["seed"]
    if isinstance(rho, bool) or not isinstance(rho, int):
        raise ValueError("rho must be an int")
    if isinstance(n_max, bool) or not isinstance(n_max, int):
        raise ValueError("n_max must be an int")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    if payload["count_rule"] != COUNT_RULE:
        raise ValueError("count_rule does not match the project protocol")
    if payload["sampling"] != SAMPLING_SPEC:
        raise ValueError("sampling spec does not match the project protocol")

    counts = _as_int_list(payload["class_counts"], "class_counts")
    expected_counts = exponential_class_counts(rho, n_max=n_max)
    if counts != expected_counts:
        raise ValueError(f"class_counts {counts} != protocol counts {expected_counts}")
    raw = exponential_raw_counts(rho, n_max=n_max)
    if list(payload["class_counts_raw"]) != _clean_raw(raw):
        raise ValueError("class_counts_raw does not match the exponential formula")
    original = _as_int_list(payload["original_train_counts"], "original_train_counts")
    test_counts = _as_int_list(payload["test_counts"], "test_counts")
    if original != [OFFICIAL_TRAIN_PER_CLASS] * NUM_CLASSES:
        raise ValueError("original_train_counts must be 5000 per class")
    if test_counts != [OFFICIAL_TEST_PER_CLASS] * NUM_CLASSES:
        raise ValueError("test_counts must be 1000 per class")
    if payload["imbalance_ratios"] != imbalance_ratios(counts):
        raise ValueError("imbalance_ratios do not match class_counts")
    if payload["n_train"] != sum(counts) or payload["n_test"] != TEST_SIZE:
        raise ValueError("n_train / n_test do not match the counts")

    groups = payload["groups"]
    if not isinstance(groups, dict) or groups.get("definition") != GROUP_DEFINITION:
        raise ValueError("group definition does not match the project protocol")
    expected_groups = assign_groups(counts)
    for name in ("head", "mid", "tail"):
        values = groups[name]
        if not isinstance(values, list):
            raise ValueError(f"groups.{name} must be a list")
        try:
            parsed = [int(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"groups.{name} must contain class indices") from exc
        if parsed != expected_groups[name]:
            raise ValueError(f"groups.{name} must be {expected_groups[name]}")

    train_rows = _as_int_matrix(payload["train_indices_by_class"], "train_indices_by_class")
    test_rows = _as_int_matrix(payload["test_indices_by_class"], "test_indices_by_class")
    payload["class_counts"] = counts
    payload["train_indices_by_class"] = train_rows
    payload["test_indices_by_class"] = test_rows
    _validate_index_rows(train_rows, counts, TRAIN_SIZE, name="train", cover_all=False)
    _validate_index_rows(
        test_rows,
        test_counts,
        TEST_SIZE,
        name="test",
        cover_all=True,
    )
    digest = train_indices_sha256(train_rows)
    if payload["train_indices_sha256"] != digest:
        raise ValueError(
            "train_indices_sha256 does not match train_indices_by_class "
            f"(expected {digest})"
        )


def assert_indices_match_labels(
    indices_by_class: list[list[int]],
    targets: np.ndarray,
    split_name: str,
) -> None:
    """Each stored index must carry that class's official CIFAR-10 label."""
    labels = np.asarray(targets)
    for class_index, indices in enumerate(indices_by_class):
        if not indices:
            continue
        picked = labels[np.asarray(indices, dtype=np.int64)]
        mismatches = int(np.count_nonzero(picked != class_index))
        if mismatches:
            raise ValueError(
                f"{split_name} class {class_index} ({CLASS_NAMES[class_index]}): "
                f"{mismatches} indices do not have that official label. "
                "data/raw must be the official torchvision CIFAR-10 order."
            )


def assert_resample_matches(payload: dict, train_targets: np.ndarray, test_targets: np.ndarray) -> None:
    """Rebuild the split from labels and require the same index sets."""
    rebuilt = build_split_payload(
        train_targets,
        test_targets,
        rho=int(payload["rho"]),
        seed=int(payload["seed"]),
        n_max=int(payload["n_max"]),
    )
    if rebuilt["train_indices_by_class"] != payload["train_indices_by_class"]:
        raise ValueError(
            "Resampled training indices do not match this split file.\n"
            + _index_difference("train", rebuilt, payload)
        )
    if rebuilt["test_indices_by_class"] != payload["test_indices_by_class"]:
        raise ValueError(
            "Official test indices do not match this split file.\n"
            + _index_difference("test", rebuilt, payload)
        )


def _index_difference(split: str, expected: dict, actual: dict) -> str:
    key = f"{split}_indices_by_class"
    lines: list[str] = []
    if expected["class_counts"] != actual["class_counts"]:
        lines.append(f"counts actual={actual['class_counts']} expected={expected['class_counts']}")
    for class_index, (left, right) in enumerate(zip(expected[key], actual[key])):
        if left == right:
            continue
        left_set, right_set = set(left), set(right)
        lines.append(
            f"{split} class {class_index}: "
            f"only_in_rebuilt={len(left_set - right_set)} "
            f"only_in_file={len(right_set - left_set)}"
        )
    return "\n".join(lines) if lines else "index lists differ in order only"


def save_split(path: str | Path, payload: dict) -> None:
    validate_split_payload(payload)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    destination.write_text(text, encoding="utf-8")


def load_split(path: str | Path) -> dict:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing split file: {source}. From the repo root run: "
            "python scripts/prepare_cifar10_lt.py"
        )
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        validate_split_payload(payload)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    return payload


def iter_count_rows(payload: dict):
    """One record per class for tables. ``class_counts`` stay authoritative."""
    counts = [int(value) for value in payload["class_counts"]]
    total = sum(counts)
    largest = max(counts)
    raw_values = exponential_raw_counts(int(payload["rho"]), int(payload["n_max"]))
    group_of = group_name_by_class(payload["groups"])
    original = [int(value) for value in payload["original_train_counts"]]
    for class_index, name in enumerate(payload["class_names"]):
        kept = counts[class_index]
        yield {
            "index": class_index,
            "class_name": name,
            "group": group_of[class_index],
            "original": original[class_index],
            "raw": raw_values[class_index],
            "kept": kept,
            "share": kept / total,
            "ir": largest / kept,
        }


def format_count_table(payload: dict) -> str:
    """ASCII class-count table for the prepare script."""
    rows = list(iter_count_rows(payload))
    title = (
        f"CIFAR-10-LT train split   rho={payload['rho']}   seed={payload['seed']}   "
        f"n_max={payload['n_max']}   kept={payload['n_train']}"
    )
    header = (
        f"{'i':>2}  {'class':<12} {'group':<6} {'original':>8} "
        f"{'formula':>10} {'kept':>6} {'share':>7} {'IR':>8}"
    )
    lines = [title, "-" * max(len(title), len(header)), header]
    for row in rows:
        lines.append(
            f"{row['index']:>2}  {row['class_name']:<12} {row['group'].capitalize():<6} "
            f"{row['original']:>8} {row['raw']:>10.4f} {row['kept']:>6} "
            f"{row['share']:>7.2%} {row['ir']:>8.4f}"
        )
    lines.append(
        f"{'':>2}  {'TOTAL':<12} {'':<6} {sum(row['original'] for row in rows):>8} "
        f"{'':>10} {sum(row['kept'] for row in rows):>6} {'100.00%':>7}"
    )
    test_counts = payload["test_counts"]
    lines.append(
        "Official test set is untouched: "
        f"{test_counts[0]} per class, {sum(test_counts)} total."
    )
    lines.append(GROUP_DEFINITION)
    return "\n".join(lines)


def format_count_markdown(payload: dict) -> str:
    """Chinese markdown table. English class names and Head/Mid/Tail stay in English."""
    rows = list(iter_count_rows(payload))
    rho = payload["rho"]
    lines = [
        f"# CIFAR-10-LT 类别数量（rho={rho}）",
        "",
        "由 `scripts/eda_cifar10_lt.py` 根据冻结划分生成。整数 `class_counts` 与训练索引是准绳。",
        "",
        f"- seed = `{payload['seed']}`",
        f"- train_indices_sha256 = `{payload['train_indices_sha256']}`",
        f"- 不平衡比 IR_i = n_max / n_i，n_max = {max(row['kept'] for row in rows)}。",
        f"- 整体不平衡因子 rho = n_0 / n_9 = {rho}。",
        "- 公式值是取整前的 `n_max * rho ** (-i / 9)`。中间类用四舍五入（0.5 向上）；n_0 与 n_9 按端点规则固定。",
        "",
        "| 下标 | 类别 | 分组 | 原始训练集 | 公式值 | 长尾训练集 | 占比 | IR |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['index']} | {row['class_name']} | {row['group'].capitalize()} | "
            f"{row['original']} | {row['raw']:.4f} | {row['kept']} | "
            f"{row['share']:.2%} | {row['ir']:.4f} |"
        )
    lines.append(
        f"|  | **Total** |  | {sum(row['original'] for row in rows)} |  | "
        f"{sum(row['kept'] for row in rows)} | 100% |  |"
    )
    lines.extend(
        [
            "",
            GROUP_DEFINITION,
            "",
            "官方测试集不参与欠采样：每类 1000 张，共 10000 张。",
            "",
        ]
    )
    return "\n".join(lines)
