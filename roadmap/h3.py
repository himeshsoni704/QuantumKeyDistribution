"""H3: one shared error score plus a delivery score that needs no attack labels of the target.

The error score is a logistic regression on error evidence and comes from any protocol. The
delivery score is the distance of the delivery features from honest target sessions. Each
gets half of the false-alarm budget. An alarm of either one flags the session.
"""

import numpy as np
import pandas as pd

from qkd_physics.loss_pilot import classifier, signature
from qkd_physics.session_scan import scan

from . import e1, monitors, sessions
from .common import ALPHAS, ATTACKS, PROTOCOLS, alarm_row, holm, paired_t, parallel, threshold, write_table

# Observables of one group each, by column of ``measurements``.
GROUPS = dict(
    bkm07=dict(sift=[0, 1, 2], ctrl=[3, 4]),
    # Alice 0, 22.5, 45 and Bob 22.5, 45, 67.5 degrees. Equal angles give the key.
    e91=dict(key_pairs=[3, 7], chsh_pairs=[0, 2, 6, 8], other_pairs=[1, 4, 5]),
)


class Deviation:
    """Mahalanobis distance from honest reference sessions."""

    def __init__(self, x):
        self.mean = x.mean(0)
        cov = np.cov(x, rowvar=False)
        self.inverse = np.linalg.pinv(cov + 1e-6 * np.trace(cov) / len(cov) * np.eye(len(cov)))

    def __call__(self, x):
        z = x - self.mean
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", z, self.inverse, z), 0))


def group_features(view, columns):
    """Error evidence of a subset of the observables, on the same scale as the full evidence."""
    obs = view.obs
    k, n = obs.k[..., columns], obs.n[..., columns]
    part = type(obs)(obs.protocol, [obs.names[c] for c in columns], k, n, len(columns), obs.intensities)
    x, _ = signature(part, view.base[columns])
    return np.column_stack([x[:, [0, 1, 2]], scan(k, n)])


def evaluate(job):
    seed, root = job
    data = sessions.load(root)
    views = {p: monitors.static_view(d) for p, d in data.items()}
    error = {p: np.column_stack([v.errors, v.error_scan]) for p, v in views.items()}
    delivery = {p: np.column_stack([v.delivery, v.delivery_scan]) for p, v in views.items()}
    # Joint training on all protocols. The protocol is an input.
    code = lambda p, n: np.tile(np.eye(3)[PROTOCOLS.index(p)], (n, 1))
    joined = {p: np.column_stack([v.scan_features, code(p, len(v.valid))]) for p, v in views.items()}
    interact = lambda p, x: np.column_stack([x] + [x[:, :8] * x[:, [8 + i]] for i in range(3)])
    joint = classifier(
        np.concatenate([interact(p, joined[p][v.head]) for p, v in views.items()]),
        np.concatenate([v.data.binary[v.head] for v in views.values()]),
    )
    rows = []
    for target, view in views.items():
        d = view.data
        cal, test = view.ids("cal_B", honest=True), d.splits["test"]
        unusual = Deviation(delivery[target][view.ids("cal_A", honest=True)])(delivery[target])
        methods = {
            ("joint with protocol identity", "all"): [monitors.score(joint, interact(target, joined[target]))]
        }
        for source, other in views.items():
            head = monitors.fit_head(error[source], other)
            shared = head.decision_function(error[target])
            full = monitors.fit_head(other.scan_features, other)
            scale = lambda s: (s - s[cal].mean()) / s[cal].std()
            methods["error and delivery", source] = [shared, unusual]
            methods["errors only", source] = [shared]
            methods["equal weights", source] = [scale(shared) + scale(unusual)]
            methods["scan monitor", source] = [full.decision_function(view.scan_features)]
        methods["delivery only", "none"] = [unusual]
        for name, columns in GROUPS.get(target, {}).items():
            x = group_features(view, columns)
            own = monitors.fit_head(x, view)
            methods[f"errors of {name}", target] = [own.decision_function(x)]
        for (method, source), scores in methods.items():
            for alpha in ALPHAS:
                limits = [threshold(s[cal], alpha / len(scores)) for s in scores]
                if None in limits:
                    continue
                alarm = np.any([s[test] > t for s, t in zip(scores, limits)], axis=0)
                alarm |= ~view.valid[test]
                keys = dict(dataset=seed, source=source, target=target, method=method, alpha=alpha)
                rows.append(
                    alarm_row(alarm, d.labels[test], ATTACKS[target], monitors.POOLED[target], **keys)
                )
    return rows


def compare(results):
    """Recall at 1% minus recall of the scan monitor that was trained on the target itself."""
    g = results[results.alpha == 0.01]
    rows = []
    for target, part in g.groupby("target"):
        base = part[(part.method == "scan monitor") & (part.source == target)].set_index("dataset").recall
        for (method, source), x in part.groupby(["method", "source"]):
            delta = (x.set_index("dataset").recall - base).dropna()
            if (method, source) == ("scan monitor", target) or len(delta) < 2:
                continue
            mean, low, high, p = paired_t(delta)
            rows.append(
                dict(target=target, method=method, source=source, difference=mean, lo=low, hi=high, p=p)
            )
    frame = pd.DataFrame(rows)
    good = frame.p.notna()
    frame.loc[good, "p_holm"] = holm(frame.p[good])
    return frame


def run(run):
    roots = e1.datasets(run)
    rows = [r for part in parallel(evaluate, roots.items(), run.workers) for r in part]
    results = write_table(run, "H3", "all_results", rows)
    recalls = [c for c in results if c.startswith("recall")]
    mean = results.groupby(["target", "method", "source", "alpha"], as_index=False)[["far", *recalls]].mean()
    write_table(run, "H3", "means", mean)
    write_table(run, "H3", "against_own_monitor", compare(results))
