"""Scores of the monitors. A larger score means more suspicious.

``static_view`` rebuilds the fixed-reference and scan monitors of ``qkd_physics.loss_pilot``
without the learned forecasts. A test compares both on the same dataset.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from qkd_physics.evidence import column
from qkd_physics.loss_pilot import classifier, signature
from qkd_physics.observation_law import measurements
from qkd_physics.session_scan import scan

from .common import ATTACKS

# Families that count towards pooled recall. Matched splitting is not detectable by design.
POOLED = {p: [a for a in names if a != "pns_matched"] for p, names in ATTACKS.items()}


@dataclass
class View:
    """Everything the fixed-reference monitors need of one protocol in one dataset."""

    data: object
    obs: object
    base: np.ndarray
    errors: np.ndarray
    delivery: np.ndarray
    error_scan: np.ndarray
    delivery_scan: np.ndarray
    qber: np.ndarray
    valid: np.ndarray
    head: np.ndarray

    @property
    def scan_features(self):
        return np.column_stack([self.errors, self.delivery, self.error_scan, self.delivery_scan])

    def ids(self, split, honest=False):
        ids = self.data.splits[split]
        ids = ids[self.valid[ids]]
        return ids[self.data.labels[ids] == 0] if honest else ids


def static_view(d, seed=11):
    """Features relative to fixed honest rates. Half of the honest training sessions set the rates."""
    obs = measurements(d)
    k, n = column(d, "qber_key")
    j = obs.error_cols
    valid = (n.sum(1) > 0) & (obs.n[..., :j].sum((1, 2)) > 0) & (obs.n[..., j:].sum((1, 2)) > 0)
    train = d.splits["train"]
    train = train[valid[train]]
    honest = train[d.labels[train] == 0].copy()
    np.random.default_rng(seed).shuffle(honest)
    reference, rest = np.array_split(honest, 2)
    base = (obs.k[reference].sum((0, 1)) + 0.5) / (obs.n[reference].sum((0, 1)) + 1)
    x, _ = signature(obs, base)
    return View(
        data=d,
        obs=obs,
        base=base,
        errors=x[:, [0, 1, 2]],
        delivery=x[:, [4, 5, 6]],
        error_scan=scan(obs.k[..., :j], obs.n[..., :j]),
        delivery_scan=scan(obs.k[..., j:], obs.n[..., j:]),
        qber=k.sum(1) / n.sum(1).clip(1),
        valid=valid,
        head=np.r_[rest, train[d.labels[train] > 0]],
    )


def fit_head(x, view, ids=None):
    """Logistic regression on features of labelled training sessions."""
    ids = view.head if ids is None else ids
    return classifier(x[ids], view.data.binary[ids])


def score(model, x):
    return model.predict_proba(x)[:, 1]


def key_rates(view):
    """Key error rate of honest and of attacked training sessions, pooled over sessions."""
    k, n = column(view.data, "qber_key")
    head, labels = view.head, view.data.labels
    pool = lambda ids: (k[ids].sum() + 0.5) / (n[ids].sum() + 1)
    return pool(head[labels[head] == 0]), pool(head[labels[head] > 0])


def cusum_path(k, n, p0, p1):
    """Page's CUSUM of binomial log-likelihood ratios, one value per window."""
    steps = xlogy(k, p1 / p0) + xlogy(n - k, (1 - p1) / (1 - p0))
    total = steps.cumsum(1)
    return total - np.minimum(np.minimum.accumulate(total, axis=1), 0)


def ratio_path(k, n, p0, p1):
    """Running log-likelihood ratio from the start of the session (sequential test)."""
    return (xlogy(k, p1 / p0) + xlogy(n - k, (1 - p1) / (1 - p0))).cumsum(1)


def _binary_ratio(k, n, before_k, before_n):
    """Likelihood-ratio statistic for a change between two groups of counts."""
    log = lambda a, b: xlogy(a, a / np.maximum(b, 1)) + xlogy(b - a, 1 - a / np.maximum(b, 1))
    usable = (n > 0) & (before_n > 0)
    return np.where(usable, 2 * (log(k, n) + log(before_k, before_n) - log(k + before_k, n + before_n)), 0)


def causal_scan_path(k, n, widths=(1, 2, 5, 10, 25)):
    """Scan that uses past windows only: the latest segment against everything before it.

    Input is sessions by windows by observables. Returns one value per window.
    """
    ck = np.pad(k.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    cn = np.pad(n.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    out = np.zeros(k.shape[:2])
    for w in widths:
        for t in range(w, k.shape[1]):
            stop, start = t + 1, t + 1 - w
            gain = _binary_ratio(
                ck[:, stop] - ck[:, start], cn[:, stop] - cn[:, start], ck[:, start], cn[:, start]
            )
            count = ((cn[:, stop] > cn[:, start]) & (cn[:, start] > 0)).sum(-1).clip(1)
            out[:, t] = np.maximum(out[:, t], np.sqrt(np.maximum(gain.sum(-1) / count, 0)))
    return out


def physical_residual(view):
    """Misfit of a constant physical link model that is fitted to each session.

    BB84 has one error rate and one transmittance, BKM07 one rate per kind of round, E91 one
    visibility. The score is the deviance per window, standardised by its degrees of freedom.
    """
    obs, protocol = view.obs, view.data.protocol
    k, n = obs.k.sum(1), obs.n.sum(1)
    pooled = lambda cols: (k[:, cols].sum(1) + 0.5) / (n[:, cols].sum(1) + 1)
    p = (k + 0.5) / (n + 1)
    if protocol == "bb84":
        p[:, 0] = p[:, 1] = pooled([0, 1])
        mu = np.asarray(obs.intensities)
        background = 1.7e-6
        # The two bright settings share one transmittance, weighted by their information.
        eta = -np.log1p(-np.clip(p[:, 2:4], 0, 0.99)) / mu[:2]
        weight = n[:, 2:4] * mu[:2]
        eta = (eta * weight).sum(1) / weight.sum(1)
        p[:, 2:] = 1 - (1 - background) * np.exp(-eta[:, None] * mu)
        parameters = 2
    elif protocol == "bkm07":
        for cols in ([1, 2], [3, 4]):
            p[:, cols] = pooled(cols)[:, None]
        parameters = 4
    else:
        angles = [np.cos(np.deg2rad(2 * (a - b))) for a in (0, 22.5, 45) for b in (22.5, 45, 67.5)]
        angles = np.asarray(angles)
        # Weighted least squares for p = (1 - V * angle) / 2.
        visibility = ((1 - 2 * k[:, :9] / n[:, :9].clip(1)) * angles * n[:, :9]).sum(1)
        visibility = visibility / (n[:, :9] * angles**2).sum(1).clip(1e-9)
        p[:, :9] = (1 - visibility[:, None] * angles) / 2
        parameters = 2
    p = np.clip(p, 1e-9, 1 - 1e-9)[:, None]
    q = obs.k / np.maximum(obs.n, 1)
    misfit = 2 * (xlogy(obs.k, q / p) + xlogy(obs.n - obs.k, (1 - q) / (1 - p)))
    freedom = (obs.n > 0).sum((1, 2)) - parameters
    return (misfit.sum((1, 2)) - freedom) / np.sqrt(2 * freedom)
