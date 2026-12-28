"""E3: statistical monitors that are common in the literature, on the E1 data.

A two-Gaussian QBER threshold, CUSUM, a sequential likelihood-ratio test, an isolation forest,
a one-class SVM and a residual test with a fitted physical model. They are compared with the
QBER rule and the scan monitor, on their own protocol and after transfer.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from qkd_physics.evidence import column

from . import e1, monitors, sessions
from .common import (
    ALPHAS,
    ATTACKS,
    PROTOCOLS,
    alarm_row,
    auc,
    holm,
    paired_t,
    parallel,
    threshold,
    write_table,
)

METHODS = ("qber", "scan", "cusum", "sequential", "isolation_forest", "one_class_svm", "physical_residual")


def gaussian_threshold(honest, attacked):
    """QBER at which the densities of two fitted normal distributions cross.

    This threshold minimises the sum of both error probabilities for equal priors. It is the
    idea of an optimal threshold between two error distributions, without a target rate.
    """
    m0, s0, m1, s1 = honest.mean(), honest.std(ddof=1), attacked.mean(), attacked.std(ddof=1)
    a = 1 / s1**2 - 1 / s0**2
    b = 2 * (m0 / s0**2 - m1 / s1**2)
    c = m1**2 / s1**2 - m0**2 / s0**2 + 2 * np.log(s1 / s0)
    roots = np.roots([a, b, c]) if abs(a) > 1e-9 else np.array([-c / b])
    roots = np.real(roots[np.isreal(roots)])
    above = roots[roots > m0]
    return float(above.min()) if len(above) else (m0 + m1) / 2


def scores(views):
    """Scores of all methods, by method, source and target."""
    out = {}
    for source, view in views.items():
        head = monitors.fit_head(view.scan_features, view)
        p0, p1 = monitors.key_rates(view)
        honest = view.ids("train", honest=True)
        x = view.scan_features[honest]
        forest = IsolationForest(n_estimators=300, random_state=0).fit(x)
        svm = make_pipeline(StandardScaler(), OneClassSVM(nu=0.05, gamma="scale")).fit(x)
        for target, other in views.items():
            k, n = column(other.data, "qber_key")
            values = dict(
                qber=other.qber,
                scan=monitors.score(head, other.scan_features),
                cusum=monitors.cusum_path(k, n, p0, p1).max(1),
                sequential=monitors.ratio_path(k, n, p0, p1).max(1),
                isolation_forest=-forest.score_samples(other.scan_features),
                one_class_svm=-svm.decision_function(other.scan_features),
                physical_residual=monitors.physical_residual(other),
            )
            for method, value in values.items():
                out[method, source, target] = np.where(other.valid, value, np.inf)
    return out


def evaluate(job):
    seed, root = job
    data = sessions.load(root)
    views = {p: monitors.static_view(d) for p, d in data.items()}
    table = scores(views)
    rows = []
    for source, view in views.items():
        train = view.head
        labels = view.data.labels[train]
        fixed = gaussian_threshold(view.qber[train[labels == 0]], view.qber[train[labels > 0]])
        for target, other in views.items():
            d = other.data
            test, reference = d.splits["test"], d.splits["cal_B"]
            names, pooled = ATTACKS[target], monitors.POOLED[target]
            known = np.isin(d.labels[test], [0] + [i for i, a in enumerate(names, 1) if a in pooled])
            keys = dict(dataset=seed, source=source, target=target)
            alarms = np.where(other.valid[test], other.qber[test] > fixed, True)
            keys_g = dict(keys, method="two_gaussian", procedure="fixed by the densities", threshold=fixed)
            rows.append(alarm_row(alarms, d.labels[test], names, pooled, **keys_g))
            for method in METHODS:
                here = table[method, source, target]
                own = table[method, source, source][view.data.splits["cal_B"]]
                area = auc(d.labels[test][known] > 0, here[test][known])
                choices = [("source threshold", own)]
                if source != target:
                    choices.append(("threshold reset", here[reference]))
                for procedure, honest in choices:
                    for alpha in ALPHAS:
                        tau = threshold(honest, alpha)
                        if tau is None:
                            continue
                        extra = dict(
                            keys, method=method, procedure=procedure, alpha=alpha, threshold=tau, auc=area
                        )
                        rows.append(alarm_row(here[test] > tau, d.labels[test], names, pooled, **extra))
    return rows


def against_scan(results):
    """Recall of every method minus recall of the scan monitor, on the own protocol at 1%."""
    own = results[(results.source == results.target) & (results.alpha == 0.01)]
    rows = []
    for target, g in own.groupby("target"):
        wide = g.pivot(index="dataset", columns="method", values="recall")
        for method in METHODS:
            if method == "scan":
                continue
            mean, low, high, p = paired_t(wide[method] - wide["scan"])
            rows.append(dict(protocol=target, method=method, difference=mean, lo=low, hi=high, p=p))
    frame = pd.DataFrame(rows)
    good = frame.p.notna()
    frame.loc[good, "p_holm"] = holm(frame.p[good])
    return frame


def run(run):
    roots = e1.datasets(run)
    rows = [r for part in parallel(evaluate, roots.items(), run.workers) for r in part]
    results = write_table(run, "E3", "all_results", rows)
    keys = ["method", "procedure", "alpha", "source", "target"]
    mean = results.groupby(keys, as_index=False, dropna=False)[["far", "recall", "auc"]].mean()
    write_table(run, "E3", "means", mean)
    write_table(run, "E3", "against_scan", against_scan(results))
