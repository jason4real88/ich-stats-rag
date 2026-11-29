"""Retrieval metrics and bootstrap confidence intervals (pure Python + NumPy, unit-tested)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def is_relevant(doc_id: str, page_start: int, page_end: int, gold_doc: str, gold_pages: Sequence[int]) -> bool:
    """A chunk is relevant if it comes from the gold document and its page span overlaps a gold page."""
    return doc_id == gold_doc and any(page_start <= p <= page_end for p in gold_pages)


def hit_at_k(relevance: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool], k: int | None = None) -> float:
    for rank, rel in enumerate(relevance[:k] if k else relevance, start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of per-question scores."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Mean of (a - b) over the same questions, with a percentile CI from resampling questions."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)
    return float(d.mean()), lo, hi
