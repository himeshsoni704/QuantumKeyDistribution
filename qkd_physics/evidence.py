"""Causal observable features. No fitted target statistics."""

import numpy as np
from scipy.special import xlogy


def column(d, name):
    j = d.names.index(name)
    return d.num[:, :, j].astype(float), d.den[:, :, j].astype(float)


def deviance(k, n, p):
    if np.any((k < 0) | (k > n)):
        raise ValueError("invalid event counts")
    p = np.clip(p, 1e-9, 1 - 1e-9)
    q = k / np.maximum(n, 1)
    loss = xlogy(k, q / p) + xlogy(n - k, (1 - q) / (1 - p))
    return np.sign(q - p) * np.sqrt(2 * np.maximum(loss, 0))


def prefix(k, n):
    # Exclusive prefix. A missing window cannot reset the accumulated reference.
    a = k.cumsum(1) - k
    b = n.cumsum(1) - n
    p = (a + 0.5) / (b + 1)
    return deviance(k, n, p), (b > 0) & (n > 0)


def evidence(d, rich=False):
    parts = []
    masks = []
    names = []

    def add(name, x, m):
        names.append(name)
        parts.append(np.where(m, x, 0))
        masks.append(m)

    k, n = column(d, "qber_key")
    for name in ("qber_key", "detection_rate"):
        a, b = column(d, name)
        r, v = prefix(a, b)
        add(name, a / np.maximum(b, 1), b > 0)
        add(name + "_support", np.log1p(b), b > 0)
        add(name + "_innovation", r, v)
        add(name + "_magnitude", abs(r), v)
    if rich:
        a, b = column(d, "qber_zs")
        f = a / np.maximum(b, 1)
        g = k / np.maximum(n, 1)
        add("direction_gap", f - g, (b > 0) & (n > 0))
        add("independent_roundtrip_prediction", f + g - 2 * f * g, (b > 0) & (n > 0))
        if "roundtrip_observed" in d.names:
            both, total = column(d, "roundtrip_observed")
            add(
                "roundtrip_residual",
                both / total.clip(1) - (f + g - 2 * f * g),
                (total > 0) & (total == b) & (b == n),
            )
        # Marginal forward/return counts do not identify joint disagreement.
        for name in ("qber_zs", "qber_zc", "qber_xc", "ret_monitor"):
            add(name + "_innovation", *prefix(*column(d, name)))
    if rich:
        for name in ("gain_mu", "gain_nu", "gain_vacuum", "qber_z", "qber_x"):
            add(name + "_innovation", *prefix(*column(d, name)))
    if rich:
        # Weighted least squares using the actual linear-polariser settings.
        design = []
        sums = []
        weights = []
        for i, a in enumerate((0, 22.5, 45), 1):
            for j, b in enumerate((22.5, 45, 67.5), 1):
                s, w = column(d, f"correlation_a{i}_b{j}")
                u, v = np.deg2rad([2 * a, 2 * b])
                design.append([-np.cos(u) * np.cos(v), -np.sin(u) * np.sin(v)])
                sums.append(s)
                weights.append(w)
        x = np.asarray(design)
        w = np.stack(weights, -1)
        s = np.stack(sums, -1)
        gram = np.einsum("...i,ij,ik->...jk", w, x, x)
        ok = np.linalg.det(gram) > 1e-7
        fit = (np.linalg.pinv(gram) @ (s @ x)[..., None])[..., 0]
        add("visibility_gap", fit[..., 0] - fit[..., 1], ok)
        add("anisotropy", abs(fit[..., 0] - fit[..., 1]), ok)
        add("setting_support", w.sum(-1), ok)
    return np.stack(parts, -1).astype("float32"), np.stack(masks, -1), names


def statistics(k, n, p):
    r = deviance(k, n, p)
    valid = n > 0

    def scan(sign):
        z = np.where(valid, sign * r - 0.5, 0).cumsum(1)
        return (z - np.minimum.accumulate(np.minimum(z, 0), axis=1)).max(1)

    scores = {"cusum": np.maximum(scan(1), scan(-1)), "peak": abs(r).max(1)}
    for length in (1, 2, 5, 10, 25, 50):
        if length > r.shape[1]:
            continue

        def rolling(x):
            c = np.pad(x.cumsum(1), ((0, 0), (1, 0)))
            return c[:, length:] - c[:, :-length]

        # Count variance weighted by predicted probability for each window.
        var = rolling(n * p * (1 - p))
        z = abs(rolling(k - n * p)) / np.sqrt(np.maximum(var, 1e-8))
        scores[f"scan_{length}"] = z.max(1)
    scores["multiscale"] = np.maximum.reduce(
        [v for k, v in scores.items() if k.startswith("scan_")]
    )
    return scores
