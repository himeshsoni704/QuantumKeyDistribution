"""Evaluate support-aware QKD scores and threshold transfer on saved counts."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qkd_transfer.data import load_runs, sha256
from qkd_transfer.evaluation import binomial_ci, honest_threshold, save_json
from qkd_transfer.physics_monitor import fit_qber, native_scores, session_columns

PROTOCOLS = ("bb84", "bkm07", "e91")


def honest_rows(data, split):
    ids = data.splits[split]
    return ids[data.labels[ids] == 0]


def classifier_scores(train_x, y, features, timings=None, name=None):
    valid = np.isfinite(train_x).all(1)
    if len(np.unique(y[valid])) != 2:
        raise ValueError("Both training classes need observations")
    started = perf_counter()
    estimator = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    estimator.fit(train_x[valid], y[valid])
    if timings is not None:
        timings.append(dict(operation=f"{name}/fit", seconds=perf_counter()-started, sessions=int(valid.sum())))
    started = perf_counter()
    result = np.full(len(features), np.nan)
    valid = np.isfinite(features).all(1)
    if valid.any():
        result[valid] = estimator.decision_function(features[valid])
    if timings is not None:
        timings.append(dict(operation=f"{name}/predict", seconds=perf_counter()-started, sessions=len(features)))
    return result


def score_metrics(labels, scores, threshold, alpha):
    keep = np.isfinite(scores)
    alerted = keep & (scores > threshold)
    honest, attacks = labels == 0, labels != 0
    n_honest, n_attack = (int((keep & mask).sum()) for mask in (honest, attacks))
    false_alarms, hits = (int((alerted & mask).sum()) for mask in (honest, attacks))
    far_low, far_high = binomial_ci(false_alarms, n_honest)
    recall_low, recall_high = binomial_ci(hits, n_attack)
    stats = dict(honest_scored=n_honest, attack_scored=n_attack,
                 honest_n=int(honest.sum()), attack_n=int(attacks.sum()),
                 false_alarms=false_alarms, hits=hits, coverage=float(keep.mean()),
                 far=false_alarms/n_honest if n_honest else np.nan,
                 recall=hits/n_attack if n_attack else np.nan,
                 recall_all=hits/attacks.sum() if attacks.any() else np.nan,
                 far_ci_low=far_low, far_ci_high=far_high,
                 recall_ci_low=recall_low, recall_ci_high=recall_high,
                 auroc=np.nan, average_precision=np.nan, partial_auroc=np.nan,
                 test_roc_recall_at_far=np.nan)
    if n_honest and n_attack:
        y, values = attacks[keep], scores[keep]
        fpr, tpr, _ = roc_curve(y, values, drop_intermediate=False)
        stats.update(auroc=roc_auc_score(y, values),
                     average_precision=average_precision_score(y, values),
                     partial_auroc=roc_auc_score(y, values, max_fpr=alpha),
                     test_roc_recall_at_far=tpr[fpr <= alpha].max())
    return stats, alerted


def overlap_control(alpha):
    """Exact examples for a QBER-only detector with fixed support."""
    rows = []
    for n in (64, 256, 2048):
        p0 = .05
        boundary = int(binom.isf(alpha, n, p0))
        alarm = float(binom.sf(boundary, n, p0))
        for p1 in (p0, .06, .08):
            rows.append(dict(disclosed=n, honest_rate=p0, alternative_rate=p1,
                             threshold_errors=boundary, exact_far=alarm,
                             exact_power=float(binom.sf(boundary, n, p1))))
    return rows


class Benchmark:
    def __init__(self, data, args):
        self.data, self.args = data, args
        self.metrics, self.predictions, self.attack, self.calibration_scores, self.timings = [], [], [], [], []
        self.calibration_groups, self.few_shot_groups = {}, {}
        self.stress_ref, self.test = {}, {}
        for protocol, runs in data.items():
            stress = runs.splits.get("stress", np.array([], dtype=int))
            honest = stress[runs.labels[stress] == 0]
            if args.stress_calibration and len(honest) <= args.stress_calibration:
                raise ValueError(f"{protocol}: stress reserve leaves no honest stress test runs")
            rng = np.random.default_rng(args.seed)
            self.stress_ref[protocol] = rng.permutation(honest)[:args.stress_calibration]
            self.test[protocol] = {
                "test": runs.splits["test"],
                "stress": stress[~np.isin(stress, self.stress_ref[protocol])],
            }

    def record(self, source, target, model, scores, calibrators):
        runs = self.data[target]
        cfg = runs.provenance.get("config", {})
        holdout = cfg.get("holdout_attack")
        names = {i: name for i, name in enumerate(
            name for name in cfg.get("classes", {}).get(target, []) if name != holdout)}
        names.update({0: "honest", -1: holdout or "unknown_attack"})
        for mode, budget, values, groups in calibrators:
            supported = np.isfinite(values)
            ref = values[supported]
            threshold = honest_threshold(ref, self.args.alpha, upper_bound=np.inf) if len(ref) else {
                "threshold": np.inf, "insufficient_resolution": True,
            }
            policy = (source, target, model, mode, budget)
            self.calibration_groups["/".join(map(str, policy))] = groups[supported].tolist()
            policy_context = dict(zip(("source", "target", "model", "calibration", "budget"), policy))
            if len(ref):
                self.calibration_scores.append(pd.DataFrame(dict(**policy_context,
                                                                group=groups[supported], score=ref)))
            for split, ids in self.test[target].items():
                if not len(ids) or (mode == "stress_honest_target" and split != "stress"):
                    continue
                context = dict(zip(("source", "target", "model", "calibration", "budget"), policy))
                context.update(split=split, threshold=threshold["threshold"],
                               target_far=self.args.alpha, n_calibration=len(ref),
                               insufficient_resolution=threshold["insufficient_resolution"])
                labels, values = runs.labels[ids], scores[ids]
                stats, alerted = score_metrics(labels, values, threshold["threshold"], self.args.alpha)
                self.metrics.append(dict(context, **stats))
                self.predictions.append(pd.DataFrame(dict(context, group=runs.groups[ids],
                                                          label=labels, score=values, alert=alerted)))
                for label in np.unique(labels):
                    keep = labels == label
                    n = int(np.isfinite(values[keep]).sum())
                    alerts = int(alerted[keep].sum())
                    lo, hi = binomial_ci(alerts, n)
                    self.attack.append(dict(context, label=int(label), family=names.get(label, str(label)),
                                            sessions=int(keep.sum()),
                                            scored=n, alerts=alerts, rate=alerts/n if n else np.nan,
                                            ci_low=lo, ci_high=hi))

    def compare(self, source, name, scores):
        source_ids = honest_rows(self.data[source], "cal_B")
        src = (scores[source][source_ids], self.data[source].groups[source_ids])
        pool = [honest_rows(data, "cal_B") for data in self.data.values()]
        pooled = (np.concatenate([scores[p][ids] for p, ids in zip(self.data, pool)]),
                  np.concatenate([d.groups[ids] for d, ids in zip(self.data.values(), pool)]))
        for target, data in self.data.items():
            policies = [("source_frozen", 0, *src), ("pooled_honest", -1, *pooled)]
            if target != source:
                rng = np.random.default_rng(self.args.seed)
                target_ids = rng.permutation(honest_rows(data, "cal_B"))
                for budget in self.args.target_budgets:
                    if budget > len(target_ids):
                        continue
                    ids = target_ids if budget == -1 else target_ids[:budget]
                    policies.append(("honest_target_threshold", budget, scores[target][ids], data.groups[ids]))
            reserve = self.stress_ref[target]
            if len(reserve):
                policies.append(("stress_honest_target", len(reserve), scores[target][reserve], data.groups[reserve]))
            self.record(source, target, name, scores[target], policies)

    def run(self):
        references = {}
        raw = self.timed_columns("raw_qber", None)
        protocol_reference = {p: fit_qber(d, honest_rows(d, "train"), overdispersion=True)
                              for p, d in self.data.items()}
        protocol_columns = self.timed_columns("protocol_reference", protocol_reference)
        for source, data in self.data.items():
            print(f"Scoring from {source}", flush=True)
            train, honest = data.splits["train"], honest_rows(data, "train")
            binomial = fit_qber(data, honest)
            beta_binomial = protocol_reference[source]
            references[source] = {"binomial": asdict(binomial), "beta_binomial": asdict(beta_binomial)}
            bin_columns = self.timed_columns(f"{source}/binomial", dict.fromkeys(self.data, binomial))
            beta_columns = self.timed_columns(f"{source}/beta_binomial", dict.fromkeys(self.data, beta_binomial))
            self.compare(source, "qber", {p: a[:, 0] for p, a in raw.items()})
            self.compare(source, "binomial_qber_tail", {p: a[:, 0] for p, a in bin_columns.items()})
            self.compare(source, "beta_binomial_qber_tail", {p: a[:, 0] for p, a in beta_columns.items()})
            for name, columns in (("raw_logistic", raw), ("residual_logistic", beta_columns)):
                train_x, y = columns[source][train], data.binary[train]
                # Fit once per source, then freeze the exact score for every target.
                sizes = np.cumsum([len(v) for v in columns.values()])[:-1]
                scores = classifier_scores(train_x, y, np.concatenate(list(columns.values())),
                                           self.timings, f"{source}/{name}")
                if name == "residual_logistic":
                    self.target_reference(source, protocol_columns, train_x, y)
                    if self.args.few_shot:
                        self.few_shot(source, train_x, y)
                self.compare(source, name, dict(zip(columns, np.split(scores, sizes))))
            native, references[source]["native"] = native_scores(data, honest)
            cal = honest_rows(data, "cal_B")
            for name, score in native.items():
                # Use a common observation cohort for native score comparisons.
                score = np.where(np.isfinite(native["native_joint"]), score, np.nan)
                policies = [("native_honest", -1, score[cal], data.groups[cal])]
                reserve = self.stress_ref[source]
                if len(reserve):
                    policies.append(("stress_honest_target", len(reserve), score[reserve], data.groups[reserve]))
                self.record(source, source, name, score, policies)
        self.pooled(raw, protocol_columns)
        return references

    def timed_columns(self, name, references):
        columns = {}
        for protocol, data in self.data.items():
            started = perf_counter()
            columns[protocol] = session_columns(data, references[protocol] if references else None)
            self.timings.append(dict(operation=f"{name}/{protocol}/features",
                                     seconds=perf_counter()-started, sessions=len(data.labels)))
        return columns

    def pooled(self, raw, residual):
        train = {p: d.splits["train"] for p, d in self.data.items()}
        cal = {p: honest_rows(d, "cal_B") for p, d in self.data.items()}
        train_labels = np.concatenate([d.binary[train[p]] for p, d in self.data.items()])
        groups = np.concatenate([d.groups[cal[p]] for p, d in self.data.items()])
        for name, columns in (("pooled_raw_logistic", raw), ("pooled_residual_logistic", residual)):
            train_x = np.concatenate([columns[p][ids] for p, ids in train.items()])
            boundaries = np.cumsum([len(values) for values in columns.values()])[:-1]
            values = classifier_scores(train_x, train_labels, np.concatenate(list(columns.values())))
            scores = dict(zip(columns, np.split(values, boundaries)))
            calibration = np.concatenate([scores[p][ids] for p, ids in cal.items()])
            for target, score in scores.items():
                policies = [("pooled_honest", -1, calibration, groups)]
                reserve = self.stress_ref[target]
                if len(reserve):
                    policies.append(("stress_honest_target", len(reserve), score[reserve],
                                     self.data[target].groups[reserve]))
                self.record("+".join(self.data), target, name, score, policies)

    def target_reference(self, source, columns, train_x, source_labels):
        sizes = np.cumsum([len(v) for v in columns.values()])[:-1]
        # The classifier is fit with the same source inputs as residual_logistic.
        scores = classifier_scores(train_x, source_labels, np.concatenate(list(columns.values())))
        for target, values in zip(columns, np.split(scores, sizes)):
            if target == source:
                continue
            data = self.data[target]
            cal = honest_rows(data, "cal_B")
            self.record(source, target, "residual_logistic_target_reference", values,
                        [("honest_target_threshold", -1, values[cal], data.groups[cal])])

    def few_shot(self, source, train_x, source_labels):
        for target, data in self.data.items():
            if target == source:
                continue
            train = data.splits["train"]
            rng = np.random.default_rng(self.args.seed)
            families = [train[data.labels[train] == c] for c in np.unique(data.labels[train])]
            budget = self.args.few_shot
            if any(len(rows) < budget for rows in families):
                raise ValueError(f"{target}: insufficient labelled rows for {budget} per class")
            chosen = np.concatenate([rng.permutation(rows)[:budget] for rows in families])
            self.few_shot_groups[f"{source}/{target}"] = data.groups[chosen].tolist()
            reference = fit_qber(data, chosen[data.labels[chosen] == 0], overdispersion=True)
            columns = session_columns(data, reference)
            target_x, target_labels = columns[chosen], data.binary[chosen]
            cal = honest_rows(data, "cal_B")
            for name, x, y in (
                ("few_shot_scratch", target_x, target_labels),
                ("few_shot_source_plus_target", np.concatenate([train_x, target_x]),
                 np.concatenate([source_labels, target_labels])),
            ):
                score = classifier_scores(x, y, columns)
                self.record(source, target, name, score,
                            [("honest_target_threshold", -1, score[cal], data.groups[cal])])


def calibration_deltas(metrics):
    key = ["source", "target", "model", "split"]
    frozen = metrics[metrics.calibration == "source_frozen"]
    adapted = metrics[metrics.calibration.isin(["honest_target_threshold", "stress_honest_target"])]
    columns = ["far", "recall", "auroc", "insufficient_resolution", "threshold",
               "false_alarms", "hits", "honest_scored", "attack_scored"]
    paired = adapted.merge(frozen[key + columns], on=key, suffixes=("", "_frozen"), validate="many_to_one")
    if len(paired):
        assert np.allclose(paired.auroc, paired.auroc_frozen, equal_nan=True)
    paired["far_change"] = paired.far - paired.far_frozen
    paired["recall_change"] = paired.recall - paired.recall_frozen
    for metric, count, total in (("far", "false_alarms", "honest_scored"),
                                  ("recall", "hits", "attack_scored")):
        limits = []
        for row in paired.itertuples(index=False):
            changed = abs(getattr(row, count) - getattr(row, count + "_frozen"))
            lo, hi = binomial_ci(changed, getattr(row, total))
            if lo is not None and row.threshold > row.threshold_frozen:
                lo, hi = -hi, -lo
            if lo is not None and row.threshold == row.threshold_frozen:
                lo, hi = 0., 0.
            limits.append((lo, hi))
        for i, side in enumerate(("low", "high")):
            paired[f"{metric}_change_ci_{side}"] = [value[i] for value in limits]
    return paired[key + ["calibration", "budget", *columns, "far_frozen", "recall_frozen",
                          "insufficient_resolution_frozen", "far_change", "recall_change",
                          "far_change_ci_low", "far_change_ci_high",
                          "recall_change_ci_low", "recall_change_ci_high"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True, help="New output directory")
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--target-budgets", nargs="+", type=int, default=[25, 50, 100, 200, -1],
                        help="Honest target threshold samples, -1 uses the full split")
    parser.add_argument("--stress-calibration", type=int, default=0,
                        help="Honest stress sessions reserved separately from evaluation")
    parser.add_argument("--few-shot", type=int, default=0, help="Labelled target sessions per class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 < args.alpha <= .5 or min(args.stress_calibration, args.few_shot, args.seed) < 0:
        parser.error("Require alpha in (0, .5] and nonnegative sizes and seed")
    if (len(set(args.target_budgets)) != len(args.target_budgets)
            or any(b < 1 and b != -1 for b in args.target_budgets)):
        parser.error("Target budgets must be distinct positive integers or -1")
    source, out = Path(args.data_root).resolve(), Path(args.out).resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error("Choose a separate output directory outside the dataset")

    started = perf_counter()
    data = {p: load_runs(source, p) for p in PROTOCOLS}
    benchmark = Benchmark(data, args)
    out.mkdir(parents=True, exist_ok=False)
    references = benchmark.run()
    metrics = pd.DataFrame(benchmark.metrics)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(benchmark.attack).to_csv(out / "per_attack.csv", index=False)
    pd.concat(benchmark.predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    pd.concat(benchmark.calibration_scores, ignore_index=True).to_csv(out / "calibration_scores.csv.gz", index=False)
    pd.DataFrame(benchmark.timings).to_csv(out / "timings.csv", index=False)
    calibration_deltas(metrics).to_csv(out / "calibration_deltas.csv", index=False)
    pd.DataFrame(overlap_control(args.alpha)).to_csv(out / "qber_overlap_control.csv", index=False)
    save_json(out / "manifest.json", dict(
        options=vars(args), elapsed_seconds=perf_counter() - started,
        datasets={p: d.provenance for p, d in data.items()},
        code_sha256={str(p): sha256(p) for p in (
            Path(__file__).resolve(), Path(__file__).resolve().parent / "qkd_transfer/physics_monitor.py")},
        training_groups={p: d.groups[d.splits["train"]] for p, d in data.items()},
        calibrator_groups=benchmark.calibration_groups, few_shot_groups=benchmark.few_shot_groups,
        references=references,
    ))
    print(f"Completed {len(metrics)} evaluation rows in {out}", flush=True)


if __name__ == "__main__":
    main()
