"""95% intervals by bootstrap: resample the test passages many times and see how much the mean moves."""
import numpy as np


def bootstrap_ci(values, samples=1000, seed=13):
    """(mean, low, high) of a list of per-passage values."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    means = v[np.random.default_rng(seed).integers(0, len(v), size=(samples, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_ci(a, b, samples=1000, seed=13):
    """Interval of the difference a - b on the same passages. If it excludes 0, the difference is real."""
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), samples, seed)


def fmt(ci, digits=2):
    mean, low, high = ci
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"
