"""ARIN 7101 CIFAR-10 long-tail data utilities."""

__version__ = "0.1.0"

__all__ = [
    "CIFAR10LT",
    "CLASS_NAMES",
    "DEFAULT_SEED",
    "N_MAX",
    "exponential_class_counts",
    "load_split",
    "split_path",
]

_EXPORTS = {
    "CIFAR10LT": ("arin7101.dataset", "CIFAR10LT"),
    "CLASS_NAMES": ("arin7101.protocol", "CLASS_NAMES"),
    "DEFAULT_SEED": ("arin7101.protocol", "DEFAULT_SEED"),
    "N_MAX": ("arin7101.protocol", "N_MAX"),
    "exponential_class_counts": ("arin7101.protocol", "exponential_class_counts"),
    "load_split": ("arin7101.protocol", "load_split"),
    "split_path": ("arin7101.protocol", "split_path"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr = _EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value
