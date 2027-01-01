"""E1: transfer of thresholds and detectors on new data, with predictions fixed in advance.

The plan is in ``docs/PREREGISTRATION.md`` and the predictions are in
``configs/e1_predictions.csv``. Both were committed before any E1 session existed.
"""

import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from paper.error_model import far, predicted_threshold, study2

from . import monitors, sessions
from .common import ALPHAS, ATTACKS, PAIRS, PROTOCOLS, REPOSITORY
from .common import alarm_row, auc, holm, paired_t, parallel, threshold, write_table

SEEDS = tuple(range(2027110101, 2027110111))
# Trial runs use their own seeds, so that no E1 session is seen before the real run.
TRIAL_SEEDS = (2027910001, 2027910002)
MODEL_SEEDS = (0, 1, 2, 3, 4)
WINDOWS, ROUNDS = 50, 2000
# Honest sessions and sessions per attack in every split.
COUNTS = dict(train=(300, 300), val=(75, 75), cal_A=(200, 50), cal_B=(1000, 0), test=(1000, 300))
TRIAL = dict(train=(30, 30), val=(12, 12), cal_A=(20, 6), cal_B=(120, 0), test=(40, 12))
SEEDED = ("rf", "mlp", "tcn")
LEARNED = ("logistic", "rf", "boosting", "mlp", "tcn")
MARGIN = 0.02
PREDICTIONS = REPOSITORY / "configs" / "e1_predictions.csv"


def shape(run):
    """Seeds, windows and rounds per window of this run."""
    return run.size(SEEDS, TRIAL_SEEDS), run.size(WINDOWS, 10), run.size(ROUNDS, 1000)


def datasets(run):
    """Create the ten E1 datasets, or reuse them. E3, H3, H4, O1, O2 and O3 read them too."""
    seeds, windows, rounds = shape(run)
    counts = run.size(COUNTS, TRIAL)
    folder = run.folder("e1_data")
    return {s: sessions.cohort(folder / str(s), s, counts, windows, rounds, run.workers) for s in seeds}


def predictions(rounds=WINDOWS * ROUNDS):
    """Predicted false-alarm rate of the QBER rule, from the formula alone."""
    settings = study2(rounds)
    rows = []
    for alpha in ALPHAS:
        for source, target in PAIRS:
            tau = predicted_threshold(*settings[source], alpha)
            predicted = far(*settings[target], tau)
            rows.append(
                dict(alpha=alpha, source=source, target=target, threshold=tau, predicted_far=predicted)
            )
    return pd.DataFrame(rows)


def fit_one(job):
    """Fit one detector on one source and save its scores on every target."""
    root, folder, source, kind, normalization, seed, epochs, device = job
    from qkd_transfer.experiments import make_fit
    from qkd_transfer.features import Preprocessor, features

    path = folder / f"{source}_{kind}_{normalization}_{seed}.npz"
    if path.exists():
        return
    data = sessions.load(root)
    if kind == "tcn":
        from qkd_cross_protocol import runner

        cfg = runner.Cfg(normalization=normalization, epochs=epochs)
        # The program refuses half-written folders, so it gets a new one every time.
        with tempfile.TemporaryDirectory() as scratch:
            model, norm, _, _ = runner.training_run(
                *(Path(scratch), data, [source], cfg, "shared", seed, device, "e1", source)
            )

        def score(x, mask, protocol):
            n = len(x)
            block = (x, mask, np.zeros(n), np.arange(n), [protocol] * n, norm.names)
            return runner.scores(model, block, device)

    else:
        args = Namespace(
            epochs=epochs, patience=10, batch_size=32, lr=1e-3, device=device, threads=1, alpha=0.05
        )
        fit = make_fit([data[source]], kind, "common", normalization, "latent", args, seed)
        norm = fit["normalizer"]
        score = lambda x, mask, protocol: fit["model"].score(x, mask, args)
    out = {}
    for target, d in data.items():
        x, mask, names = features(d, "common")
        # Renormalised inputs: honest calibration sessions of the target set mean and scale.
        ids = d.splits["cal_A"][d.labels[d.splits["cal_A"]] == 0]
        own = Preprocessor.fit(x[ids], mask[ids], d.groups[ids], names, "honest")
        use = own if normalization == "honest" and target != source else norm
        for split in ("cal_B", "test"):
            rows = d.splits[split]
            out[f"{target}_{split}"] = score(use.transform(x[rows], mask[rows]), mask[rows], target)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **out)
    temporary.replace(path)


def rows_for(calibration, test, labels, protocol, **keys):
    """Result rows for the source threshold and for the threshold reset."""
    rows = []
    source, target = keys["source"], protocol
    choices = [("source threshold", calibration[source])]
    if source != target:
        choices.append(("threshold reset", calibration[target]))
    known = np.isin(
        labels, [0] + [i for i, a in enumerate(ATTACKS[target], 1) if a in monitors.POOLED[target]]
    )
    area = auc(labels[known] > 0, test[known])
    for procedure, honest in choices:
        for alpha in ALPHAS:
            tau = threshold(honest, alpha)
            if tau is None:
                continue
            row = alarm_row(
                *(test > tau, labels, ATTACKS[target], monitors.POOLED[target]),
                **dict(keys, target=target, procedure=procedure, alpha=alpha, threshold=tau, auc=area),
            )
            rows.append(row)
    return rows


def evaluate_dataset(job):
    """All result rows of one dataset."""
    seed, root, folder, jobs = job
    data = sessions.load(root)
    honest = {p: d.splits["cal_B"][d.labels[d.splits["cal_B"]] == 0] for p, d in data.items()}
    position = {p: np.flatnonzero(d.labels[d.splits["cal_B"]] == 0) for p, d in data.items()}
    views = {p: monitors.static_view(d) for p, d in data.items()}
    rows, saved = [], {}
    # A session without any key comparison is counted as an alarm.
    safe = lambda score, view: np.where(view.valid, score, np.inf)
    for source in PROTOCOLS:
        head = monitors.fit_head(views[source].scan_features, views[source])
        for model in ("qber", "scan"):
            score = {
                p: safe(v.qber if model == "qber" else monitors.score(head, v.scan_features), v)
                for p, v in views.items()
            }
            for target, d in data.items():
                test = d.splits["test"]
                calibration = {p: score[p][honest[p]] for p in PROTOCOLS}
                keys = dict(dataset=seed, model=model, inputs="fixed", source=source, model_seed=-1)
                rows += rows_for(calibration, score[target][test], d.labels[test], target, **keys)
                saved[f"{source}_{target}_{model}"] = score[target][test]
    for source, kind, normalization, model_seed in jobs:
        with np.load(folder / f"{source}_{kind}_{normalization}_{model_seed}.npz") as z:
            score = {k: z[k] for k in z.files}
        calibration = {p: score[f"{p}_cal_B"][position[p]] for p in PROTOCOLS}
        inputs = "renormalised" if normalization == "honest" else "source scaling"
        for target, d in data.items():
            keys = dict(dataset=seed, model=kind, inputs=inputs, source=source, model_seed=model_seed)
            rows += rows_for(calibration, score[f"{target}_test"], d.labels[d.splits["test"]], target, **keys)
    for p, d in data.items():
        saved[f"labels_{p}"] = d.labels[d.splits["test"]]
    np.savez_compressed(folder / "monitor_scores.npz", **saved)
    return rows


def primary(results, rounds):
    """Observed minus predicted rate of the QBER rule, and the equivalence test."""
    settings = study2(rounds)
    rule = results[(results.model == "qber") & (results.procedure == "source threshold")].copy()
    rule["predicted_far"] = [far(*settings[t], tau) for t, tau in zip(rule.target, rule.threshold)]
    rule["difference"] = rule.far - rule.predicted_far
    advance = predictions(rounds).rename(columns=dict(predicted_far="advance_far"))
    advance = advance[["alpha", "source", "target", "advance_far"]]
    rows = []
    for (alpha, source, target), g in rule.groupby(["alpha", "source", "target"]):
        mean, low, high, _ = paired_t(g.difference)
        n, error = len(g), g.difference.std(ddof=1) / np.sqrt(len(g))
        # Two one-sided tests against the margin of two points.
        # No scatter at all: the test is decided by the mean alone.
        p = 0.0 if abs(mean) < MARGIN else 1.0
        if error > 0:
            p = max(stats.t.sf((mean + MARGIN) / error, n - 1), stats.t.cdf((mean - MARGIN) / error, n - 1))
        rows.append(
            dict(
                alpha=alpha,
                source=source,
                target=target,
                datasets=n,
                observed_far=g.far.mean(),
                predicted_far=g.predicted_far.mean(),
                difference=mean,
                lo=low,
                hi=high,
                p_equivalence=p,
                primary=alpha == 0.01 and source != target,
            )
        )
    table = pd.DataFrame(rows).merge(advance, on=["alpha", "source", "target"])
    main = table.primary.to_numpy()
    table["p_equivalence_holm"] = np.nan
    if table.p_equivalence[main].notna().all():
        table.loc[main, "p_equivalence_holm"] = holm(table.p_equivalence[main])
    table["within_margin"] = (table.lo > -MARGIN) & (table.hi < MARGIN)
    return rule, table


def secondary(results):
    """Paired effect of the two repairs on the false-alarm rate, per detector and direction."""
    keys = ["dataset", "model", "inputs", "source", "target", "procedure", "alpha"]
    mean = (
        results[results.source != results.target]
        .groupby(keys, as_index=False)[["far", "recall", "auc"]]
        .mean()
    )
    rows = []
    for (model, source, target, alpha), g in mean.groupby(["model", "source", "target", "alpha"]):
        pick = lambda inputs, procedure: g[(g.inputs == inputs) & (g.procedure == procedure)].set_index(
            "dataset"
        )
        plain = "fixed" if model in ("qber", "scan") else "source scaling"
        before = pick(plain, "source threshold")
        for repair, after in (
            ("threshold reset", pick(plain, "threshold reset")),
            ("renormalised inputs", pick("renormalised", "source threshold")),
        ):
            for metric in ("far", "recall"):
                delta = (after[metric] - before[metric]).dropna()
                if len(delta) < 2:
                    continue
                value, low, high, p = paired_t(delta)
                keys = dict(
                    model=model, source=source, target=target, alpha=alpha, repair=repair, metric=metric
                )
                rows.append(dict(keys, datasets=len(delta), change=value, lo=low, hi=high, p=p))
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    # One declared family: every repair, detector and direction at the 1% level.
    family = (table.metric == "far") & (table.alpha == 0.01) & table.p.notna()
    table.loc[family, "p_holm"] = holm(table.p[family])
    return table


def run(run):
    roots = datasets(run)
    _, windows, rounds = shape(run)
    seeds = run.size(MODEL_SEEDS, MODEL_SEEDS[:1])
    jobs = [
        (source, kind, normalization, seed)
        for source in PROTOCOLS
        for kind in LEARNED
        for normalization in ("standard", "honest")
        for seed in (seeds if kind in SEEDED else (0,))
    ]
    epochs = run.size(100, 2)
    folder = {s: run.folder(f"e1_scores/{s}") for s in roots}
    fits = [(root, folder[s], *job, epochs, run.device) for s, root in roots.items() for job in jobs]
    print(f"  fitting {len(fits)} detectors", flush=True)
    parallel(fit_one, fits, run.workers)
    parts = parallel(evaluate_dataset, [(s, r, folder[s], jobs) for s, r in roots.items()], run.workers)
    results = pd.DataFrame([row for part in parts for row in part])
    write_table(run, "E1", "all_results", results)
    rule, table = primary(results, windows * rounds)
    write_table(run, "E1", "qber_rule", rule)
    write_table(run, "E1", "primary", table)
    write_table(run, "E1", "repairs", secondary(results))


if __name__ == "__main__":
    PREDICTIONS.write_text(predictions().to_csv(index=False, float_format="%.6f"))
