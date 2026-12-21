"""Menon et al. training-time class-frequency logit adjustment for recognition."""

from math import isfinite

import numpy as np
import torch
from torch import Tensor

from kesar.data.datasets import CharacterCache


def validate_recognition_logit_adjustment(tau: float) -> float:
    """Allow explicit nonnegative logit adjustment in [0, 1]; default 0 disables it."""
    if isinstance(tau, bool) or not isfinite(tau) or not 0.0 <= tau <= 1.0:
        raise ValueError("Recognition logit adjustment must be finite and in [0, 1]")
    return float(tau)


def class_logit_adjustment(
    caches: tuple[CharacterCache, ...], vocabulary_size: int, tau: float
) -> Tensor | None:
    """Compute per-class additive training logit offsets from epoch crop counts.

    For present classes (n_c > 0), delta_c = tau * log(n_c / n_max) <= 0, which is
    shift-invariant across present classes and prevents head classes from dominating
    rare target-only classes during softmax cross-entropy. Absent classes (n_c == 0)
    keep delta_c = 0 so unobserved vocabulary entries receive no artificial boost.
    """
    tau = validate_recognition_logit_adjustment(tau)
    if type(vocabulary_size) is not int or vocabulary_size < 1:
        raise ValueError("Vocabulary size must be a positive integer")
    if not caches or any(cache.count < 1 for cache in caches):
        raise ValueError("Logit adjustment requires nonempty character caches")
    if tau == 0.0:
        return None
    counts = np.zeros(vocabulary_size, dtype=np.int64)
    for cache in caches:
        labels = np.load(cache.path / "labels.npy", mmap_mode="r", allow_pickle=False)
        if labels.ndim != 1 or len(labels) != cache.count:
            raise ValueError(f"Character cache label shape disagrees with count: {cache.path}")
        if np.any((labels < 0) | (labels >= vocabulary_size)):
            raise ValueError(f"Character cache label lies outside vocabulary: {cache.path}")
        counts += np.bincount(labels, minlength=vocabulary_size)
    max_count = int(counts.max())
    if max_count < 1:
        raise ValueError("Logit adjustment requires at least one observed sample")
    adjustment = np.zeros(vocabulary_size, dtype=np.float64)
    present = counts > 0
    adjustment[present] = tau * np.log(counts[present] / max_count)
    return torch.from_numpy(adjustment.astype(np.float32))
