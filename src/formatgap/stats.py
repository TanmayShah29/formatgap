"""Paired statistics on right/wrong vectors. Thin wrappers over numpy and scipy."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import binom, binomtest

N_BOOT, SEED, LEVEL = 2000, 0, 0.95


def resampled_means(columns: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Column means of `n_boot` resamples of the rows. Every column sees the same rows, so it is paired."""
    columns = np.asarray(columns, dtype=float)
    rng, n = np.random.default_rng(seed), len(columns)
    return np.array([columns[rng.integers(0, n, n)].mean(axis=0) for _ in range(n_boot)])


def percentile_ci(values: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    tail = 50 * (1 - level)
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def paired_bootstrap(
    a: Sequence, b: Sequence, n_boot: int = N_BOOT, seed: int = SEED, level: float = LEVEL
) -> tuple[float, tuple[float, float]]:
    """mean(b) - mean(a) with a percentile bootstrap CI over items."""
    diff = _paired(b, float) - _paired(a, float, len(b))
    return float(diff.mean()), percentile_ci(resampled_means(diff[:, None], n_boot, seed)[:, 0], level)


def discordant(a: Sequence, b: Sequence) -> tuple[int, int]:
    """(only a right, only b right)."""
    a, b = _paired(a, bool, len(b)), _paired(b, bool)
    return int((a & ~b).sum()), int((b & ~a).sum())


def mcnemar_exact(a: Sequence, b: Sequence) -> float:
    """Two-sided exact McNemar p-value. 1.0 when the two never disagree."""
    only_a, only_b = discordant(a, b)
    return float(binomtest(only_b, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0


def mcnemar_midp(a: Sequence, b: Sequence) -> float:
    """Two-sided mid-p McNemar p-value: less conservative than the exact test when few items disagree."""
    only_a, only_b = discordant(a, b)
    n, k = only_a + only_b, min(only_a, only_b)
    return float(2 * binom.cdf(k, n, 0.5) - binom.pmf(k, n, 0.5)) if n else 1.0


def wilson(correct: Sequence, level: float = LEVEL) -> tuple[float, float]:
    """Wilson score interval for the share of right items."""
    correct = _paired(correct, bool)
    ci = binomtest(int(correct.sum()), len(correct)).proportion_ci(level, method="wilson")
    return float(ci.low), float(ci.high)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1.0)
    return out.tolist()


def _paired(values: Sequence, dtype: type, n: int | None = None) -> np.ndarray:
    out = np.asarray(values, dtype=dtype)
    if out.ndim != 1 or not len(out) or (n is not None and len(out) != n):
        raise ValueError("expected two non-empty vectors of the same length")
    return out
