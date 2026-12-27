"""Names, paths and statistics shared by the analysis scripts."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REFERENCE = RESULTS / "reference"
PROTOCOLS = ("bb84", "bkm07", "e91")
LABEL = dict(bb84="BB84", bkm07="BKM07", e91="E91")
# Transfer directions, grouped by the protocol that is tested.
DIRECTIONS = [(a, b) for b in ("bkm07", "e91", "bb84") for a in PROTOCOLS if a != b]
# Session QBER in the Study 1 feature files.
QBER = dict(bb84="qber_total", bkm07="qber_key", e91="qber_key")
ATTACKS = dict(
    bb84=["intercept_resend", "pns", "blocking", "loss_manipulation", "pns_matched"],
    bkm07=["symmetric_attack", "asymmetric_attack"],
    e91=["intercept_resend", "ancilla", "extra_depolarisation"],
)


def result(name):
    """Read one archived table from ``results/``."""
    return pd.read_csv(RESULTS / name, low_memory=False)


def threshold(scores, alpha):
    """Order-statistic threshold; None if there are too few scores for this target."""
    scores = np.sort(np.asarray(scores, float))
    rank = math.ceil(round((len(scores) + 1) * (1 - alpha), 9))
    return None if rank > len(scores) else float(scores[rank - 1])


def binomial_interval(k, n):
    """Exact (Clopper-Pearson) 95% interval of a rate."""
    low = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(low), float(high)


def paired_t(delta):
    """Mean, 95% t interval and p value of paired differences."""
    delta = np.asarray(delta, float)
    mean, sd = delta.mean(), delta.std(ddof=1)
    half = stats.t.ppf(0.975, len(delta) - 1) * sd / math.sqrt(len(delta))
    p = stats.ttest_1samp(delta, 0).pvalue if sd > 0 else np.nan
    return mean, mean - half, mean + half, p


def holm(p):
    """Holm-adjusted p values."""
    p = np.asarray(p, float)
    adjusted, running = np.empty(len(p)), 0.0
    for i, j in enumerate(p.argsort()):
        running = max(running, (len(p) - i) * p[j])
        adjusted[j] = min(1.0, running)
    return adjusted


def auc(labels, scores):
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, float)
    positive, negative = scores[labels], scores[~labels]
    return stats.mannwhitneyu(positive, negative).statistic / (len(positive) * len(negative))
