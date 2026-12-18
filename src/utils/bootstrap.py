"""Bootstrap the spread of a quantity measured once per cross-validation fold.

The results table uses this for a percentile interval on a fold-averaged quantity.
"""

from collections.abc import Sequence

import numpy as np


def _resample_means(sample: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Means of *n_boot* draws with replacement, one row of the index array per draw."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sample.size, size=(n_boot, sample.size))
    return sample[draws].mean(axis=1)


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10_000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile confidence interval of the mean of *values*.

    :param ci: coverage of the interval, 0.95 for the 2.5 % and 97.5 % quantiles of the
        resampled means.
    :param seed: fixes the resampling alone, so a table rewritten from the same fold
        values carries the same interval.
    :return: the lower and upper ends, a pair of NaN below the two values a resampling
        needs.
    """
    sample = np.asarray(values, dtype=float)
    if sample.size < 2:
        return float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    lower, upper = np.quantile(
        _resample_means(sample, n_boot, seed), [alpha, 1.0 - alpha]
    )
    return float(lower), float(upper)
