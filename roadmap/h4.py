"""H4: how well must the link loss be known before loss attacks on BB84 become visible?

The new feature is the ratio of the observed to the expected signal gain. The expected gain
uses the length of the link and a calibration of the transmittance with a relative error. The
error is drawn once per session.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from paper.error_model import ATTENUATION_DB_KM, BOB_EFFICIENCY, MU
from qkd_physics.evidence import column
from qkd_physics.loss_pilot import classifier

from . import e1, monitors, sessions
from .common import ALPHAS, ATTACKS, alarm_row, auc, holm, paired_t, parallel, threshold, write_table

ERRORS = (0.0, 0.01, 0.02, 0.05, 0.10)


def expected_gain(distance, factor=1.0):
    """Signal gain of an honest link whose transmittance is thought to be ``factor`` times true."""
    transmittance = 10 ** (-ATTENUATION_DB_KM * np.asarray(distance) / 10) * factor
    return 1 - np.exp(-transmittance * BOB_EFFICIENCY * MU)


def evaluate(job):
    seed, root = job
    d = sessions.load(root)["bb84"]
    view = monitors.static_view(d)
    distance = sessions.table(root, "bb84").distance.to_numpy()
    k, n = column(d, "gain_mu")
    gain = np.log((k.sum(1) + 0.5) / (n.sum(1) + 1))
    # The same random numbers for every error level make the levels comparable.
    normal = np.random.default_rng([seed, 4]).normal(size=len(gain))
    base = view.scan_features
    inputs = {("without gain", np.nan): base, ("gain, no calibration", np.nan): np.column_stack([base, gain])}
    for error in ERRORS:
        ratio = gain - np.log(expected_gain(distance, np.maximum(1 + error * normal, 0.05)))
        # A logistic model needs the size of the deviation as well as its sign.
        inputs["gain against expected", error] = np.column_stack([base, ratio, np.abs(ratio)])
    cal, test = view.ids("cal_B", honest=True), d.splits["test"]
    names, pooled = ATTACKS["bb84"], monitors.POOLED["bb84"]
    labels = d.labels[test]
    rows = []
    for (feature, error), x in inputs.items():
        logistic = classifier(x[view.head], d.binary[view.head])
        trees = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=0)
        trees.fit(x[view.head], d.binary[view.head])
        for model, fit in (("logistic", logistic), ("boosting", trees)):
            score = np.where(view.valid, fit.predict_proba(x)[:, 1], np.inf)
            areas = {}
            for i, name in enumerate(names, 1):
                pair = np.isin(labels, [0, i])
                areas[f"auc_{name}"] = auc(labels[pair] > 0, score[test][pair])
            known = np.isin(labels, [0] + [names.index(a) + 1 for a in pooled])
            areas["auc"] = auc(labels[known] > 0, score[test][known])
            for alpha in ALPHAS:
                tau = threshold(score[cal], alpha)
                if tau is None:
                    continue
                keys = dict(dataset=seed, feature=feature, calibration_error=error, model=model, alpha=alpha)
                rows.append(alarm_row(score[test] > tau, labels, names, pooled, **keys, **areas))
    return rows


def run(run):
    roots = e1.datasets(run)
    rows = [r for part in parallel(evaluate, roots.items(), run.workers) for r in part]
    results = write_table(run, "H4", "all_results", rows)
    keys = ["model", "alpha", "feature", "calibration_error"]
    values = ["far"] + [c for c in results if c.startswith(("recall", "auc"))]
    write_table(run, "H4", "means", results.groupby(keys, as_index=False, dropna=False)[values].mean())
    rows = []
    alpha = results.alpha.max()
    for model, g in results[results.alpha == alpha].groupby("model"):
        base = g[g.feature == "without gain"].set_index("dataset").auc
        for error in ERRORS:
            here = g[g.calibration_error == error].set_index("dataset").auc
            mean, low, high, p = paired_t(here - base)
            rows.append(dict(model=model, calibration_error=error, auc_gain=mean, lo=low, hi=high, p=p))
    frame = pd.DataFrame(rows)
    good = frame.p.notna()
    frame.loc[good, "p_holm"] = holm(frame.p[good])
    write_table(run, "H4", "auc_gain", frame)
