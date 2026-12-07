"""Pixel statistics for official CIFAR-10 arrays (uint8, NHWC)."""

from __future__ import annotations

import numpy as np


def assert_cifar_hwc(images: np.ndarray) -> None:
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"expected NHWC images of shape (N, 32, 32, 3), got {images.shape}")
    if images.dtype != np.uint8:
        raise ValueError(f"expected uint8 CIFAR-10 pixels, got {images.dtype}")


def channel_mean_std(images_uint8: np.ndarray, chunk_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and population standard deviation on pixels scaled to [0, 1]."""
    assert_cifar_hwc(images_uint8)
    if images_uint8.shape[0] == 0:
        raise ValueError("cannot compute statistics of an empty image array")
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq = np.zeros(3, dtype=np.float64)
    total_pixels = 0
    for start in range(0, images_uint8.shape[0], chunk_size):
        chunk = images_uint8[start : start + chunk_size].astype(np.float64) / 255.0
        flat = chunk.reshape(-1, 3)
        channel_sum += flat.sum(axis=0)
        channel_sq += np.square(flat).sum(axis=0)
        total_pixels += int(flat.shape[0])
    mean = channel_sum / total_pixels
    variance = channel_sq / total_pixels - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))
    return mean, std


def per_image_mean(images_uint8: np.ndarray) -> np.ndarray:
    """Mean pixel value of each image, scaled to [0, 1]."""
    assert_cifar_hwc(images_uint8)
    return images_uint8.astype(np.float64).mean(axis=(1, 2, 3)) / 255.0
