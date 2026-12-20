"""Offline likelihood-ratio diagnostics. Each channel gets its own session baseline."""

import numpy as np
from scipy.special import xlogy


def saturated(k, n):
    q = k / n.clip(1)
    return xlogy(k, q) + xlogy(n - k, 1 - q)


def scan(k, n):
    """Compare a single rate against a changed contiguous segment for each count."""
    if k.ndim != 3 or k.shape != n.shape or k.shape[1] < 2:
        raise ValueError("Need at least two windows of counts")
    K = k.sum(1, keepdims=True)
    N = n.sum(1, keepdims=True)
    constant = saturated(K, N)
    best = np.zeros(len(k))
    for width in (1, 2, 5, 10, 25):
        if width >= k.shape[1]:
            continue

        def sliding(x):
            c = np.pad(x.cumsum(1), ((0, 0), (1, 0), (0, 0)))
            return c[:, width:] - c[:, :-width]

        a, b = sliding(k), sliding(n)
        good = (b > 0) & (N > b)
        gain = 2 * (saturated(a, b) + saturated(K - a, N - b) - constant)
        z = np.where(good, gain, 0).sum(-1) / good.sum(-1).clip(1)
        best = np.maximum(best, z.max(1))
    return np.sqrt(best)
