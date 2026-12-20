"""Batched equivalent of the benchmark's session bootstrap for unique group IDs."""

import numpy as np
from qkd_transfer.evaluation import bootstrap as reference


def calculate(y, score, t, counts):
    """Compute each metric on an array of bootstrap repeat counts."""
    s = np.asarray(score, dtype=float)
    size = len(y)
    attack = counts * y
    honest = counts - attack
    pos, neg = attack.sum(1), honest.sum(1)
    tp, fp = (a[:, s > t].sum(1) for a in (attack, honest))
    fn, tn = pos - tp, neg - fp

    def divide(a, b):
        return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)

    f1 = tp / (2 * tp + fp + fn).clip(1) + tn / (2 * tn + fp + fn).clip(1)
    brier = (counts * (s - y) ** 2).sum(1) / size
    ece = np.zeros(len(counts))
    edges = np.linspace(0, 1, 11)
    for lo, hi in zip(edges, edges[1:]):
        ix = (s >= lo) & ((s < hi) if hi < 1 else (s <= 1))
        ece += np.abs((counts[:, ix] * (s - y)[ix]).sum(1)) / size
    # Descending score groups. Collapse all ties before computing precision.
    order = np.argsort(-s)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(s[order]))]
    a, h = (
        np.add.reduceat(block[:, order], starts, axis=1) for block in (attack, honest)
    )
    ca, ch = np.cumsum(a, 1), np.cumsum(h, 1)
    auc = divide((h * (ca - 0.5 * a)).sum(1), pos * neg)
    ap = divide((a * ca / (ca + ch).clip(1)).sum(1), pos)
    ap[neg == 0] = np.nan
    return dict(
        macro_f1=f1,
        attack_recall=divide(tp, pos),
        honest_false_alarm_rate=divide(fp, neg),
        auroc=auc,
        average_precision=ap,
        brier=brier,
        ece=ece,
    )


def bootstrap(
    y, score, groups, threshold, count=1000, seed=0, other=None, other_threshold=None
):
    y, groups = np.asarray(y, dtype=np.int64), np.asarray(groups)
    if count <= 0 or len(np.unique(groups)) != len(y):
        return reference(
            y, score, groups, threshold, count, seed, other, other_threshold
        )
    rng = np.random.default_rng(seed)
    n = len(y)
    indices = np.argsort(groups)
    values = {}
    for i in range(0, count, 128):
        b = min(count - i, 128)
        sample = indices[rng.integers(n, size=(b, n))]
        multiplicity = np.bincount(
            (sample + n * np.arange(b)[:, None]).ravel(), minlength=b * n
        ).reshape(b, n)
        metrics = calculate(y, score, threshold, multiplicity)
        if other is not None:
            control = calculate(y, other, other_threshold, multiplicity)
            metrics = {k: v - control[k] for k, v in metrics.items()}
        for k, v in metrics.items():
            values.setdefault(k, []).extend(v[np.isfinite(v)])
    return {
        k: dict(
            ci95=np.quantile(v, [0.025, 0.975]).tolist() if v else [None, None],
            valid_resamples=len(v),
        )
        for k, v in values.items()
    }
