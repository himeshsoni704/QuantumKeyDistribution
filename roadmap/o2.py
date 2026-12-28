"""O2: how soon can an attack be flagged if the monitor runs during the session?

Three running statistics use past windows only: a causal version of the scan, CUSUM and the
sequential likelihood ratio. Each has one threshold for the whole session, set so that at most
1 or 5% of honest sessions raise any alarm. The scan at the end of the session is the baseline.
"""

import numpy as np
import pandas as pd

from qkd_physics.evidence import column

from . import e1, monitors, sessions
from .common import ALPHAS, ATTACKS, parallel, threshold, write_table


def evaluate(job):
    seed, root = job
    rows = []
    for protocol, d in sessions.load(root).items():
        view = monitors.static_view(d)
        k, n = column(d, "qber_key")
        p0, p1 = monitors.key_rates(view)
        j = view.obs.error_cols
        parts = [slice(None, j), slice(j, None)]
        causal = [monitors.causal_scan_path(view.obs.k[..., s], view.obs.n[..., s]) for s in parts]
        # The end-of-session scan can only raise its alarm in the last window.
        final = np.full(k.shape, -np.inf)
        final[:, -1] = np.maximum(view.error_scan, view.delivery_scan)
        paths = {
            "running scan": np.maximum(*causal),
            "cusum": monitors.cusum_path(k, n, p0, p1),
            "sequential ratio": monitors.ratio_path(k, n, p0, p1),
            "scan at the end": final,
        }
        test, cal = d.splits["test"], view.ids("cal_B", honest=True)
        info = sessions.table(root, protocol).iloc[test]
        labels, start = d.labels[test], info.start.to_numpy()
        stop = start + info.duration.to_numpy()
        for method, path in paths.items():
            for alpha in ALPHAS:
                tau = threshold(path[cal].max(1), alpha)
                if tau is None:
                    continue
                crossed = path[test] > tau
                first = np.where(crossed.any(1), crossed.argmax(1), 10**6)
                honest = labels == 0
                keys = dict(dataset=seed, protocol=protocol, method=method, alpha=alpha)
                rate = 1000 * crossed[honest].any(1).mean()
                for i, family in enumerate(ATTACKS[protocol], 1):
                    hit = labels == i
                    # An alarm before the attack begins is false and does not count.
                    timely = hit & (first >= start) & (first < 10**6)
                    delay = (first - start)[timely] + 1
                    rows.append(
                        dict(
                            keys,
                            family=family,
                            false_alarms_per_1000=rate,
                            recall=timely.sum() / hit.sum(),
                            recall_during_attack=(timely & (first < stop)).sum() / hit.sum(),
                            alarm_before_attack=(hit & (first < start)).sum() / hit.sum(),
                            median_delay_windows=np.median(delay) if len(delay) else np.nan,
                            mean_delay_windows=delay.mean() if len(delay) else np.nan,
                        )
                    )
    return rows


def run(run):
    roots = e1.datasets(run)
    rows = [r for part in parallel(evaluate, roots.items(), run.workers) for r in part]
    results = write_table(run, "O2", "all_results", rows)
    keys = ["protocol", "method", "alpha", "family"]
    values = [c for c in results if c not in [*keys, "dataset"]]
    write_table(run, "O2", "means", pd.DataFrame(results).groupby(keys, as_index=False)[values].mean())
