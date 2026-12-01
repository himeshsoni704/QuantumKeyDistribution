"""Run and audit the staged, CPU-first QKD monitor pilot."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from qkd_transfer.data import load_runs, sha256
from qkd_transfer.evaluation import honest_threshold, save_json
from qkd_transfer.physics_monitor import CHSH_SETTINGS, CHSH_SIGNS, chsh, counts, session_columns
from run_physics_monitor import PROTOCOLS, score_metrics


ROOT = Path(__file__).resolve().parent
POLICY = ["source", "target", "model", "calibration", "budget"]
KEY = POLICY + ["split"]
BASICS = ["qber", "raw_logistic", "residual_logistic"]


def audit(data_root, out):
    out.mkdir()
    data = {p: load_runs(data_root, p) for p in PROTOCOLS}
    budgets, observations, findings = [], [], []
    for protocol, d in data.items():
        cfg = d.provenance["config"]
        allowed = [name for name in cfg.get("classes", {}).get(protocol, [])
                   if name != cfg.get("holdout_attack")]
        if not np.issubdtype(d.labels.dtype, np.integer) or np.any(d.labels < -1):
            raise ValueError(f"{protocol}: invalid labels")
        if allowed and np.any(d.labels >= len(allowed)):
            raise ValueError(f"{protocol}: label outside configured classes")
        for split, ids in d.splits.items():
            if split in ("train", "val", "cal_A", "cal_B") and np.any(d.labels[ids] < 0):
                raise ValueError(f"{protocol}: held-out family in {split}")
        k, n = counts(d, "qber_key")
        k, n = k.sum(1), n.sum(1)
        qber = session_columns(d)[:, 0]
        channels = {"bb84": ["qber_z", "qber_x", "gain_mu", "gain_nu", "gain_vacuum"],
                    "bkm07": ["qber_zsr", "qber_zc", "qber_xc", "ret_monitor"],
                    "e91": []}[protocol]
        for split, ids in d.splits.items():
            if not len(ids):
                continue
            row = dict(protocol=protocol, split=split, sessions=len(ids),
                       honest=int((d.labels[ids] == 0).sum()), unknown=int((d.labels[ids] < 0).sum()),
                       qber_support_min=float(n[ids].min()), qber_support_median=float(np.median(n[ids])),
                       qber_support_max=float(n[ids].max()), qber_total_disclosed=float(n[ids].sum()),
                       unsupported_qber=int((n[ids] == 0).sum()))
            for channel in channels:
                if channel in d.names:
                    row[f"{channel}_support"] = float(counts(d, channel)[1][ids].sum())
            budgets.append(row)
            observations.append(pd.DataFrame(dict(protocol=protocol, split=split, group=d.groups[ids],
                                                  label=d.labels[ids], qber=qber[ids],
                                                  key_errors=k[ids], key_support=n[ids])))
        expected = cfg.get("key_events")
        if expected is not None and np.any(n != expected):
            findings.append(f"{protocol}: {np.count_nonzero(n != expected)} sessions differ from configured key support")
        if d.provenance["cross_split_duplicate_observations"]:
            findings.append(f"{protocol}: {d.provenance['cross_split_duplicate_observations']} identical observation patterns span splits")
        if protocol == "bkm07":
            present = set(channels).intersection(d.names)
            if present != set(channels):
                findings.append("BKM07: some key, CTRL or return-monitor channels are unavailable")
            if "qber_zsr" in present and not all(np.array_equal(a, b) for a, b in
                                                 zip(counts(d, "qber_key"), counts(d, "qber_zsr"))):
                raise ValueError("BKM07 key QBER and SIFT return alias differ")
            if {"qber_zc", "qber_xc", "ctrl_count"} <= set(d.names):
                ctrl = sum(counts(d, branch)[1] for branch in ("qber_zc", "qber_xc"))
                if not np.array_equal(ctrl, d.num[..., d.names.index("ctrl_count")]):
                    raise ValueError("BKM07 CTRL Z/X supports do not sum to recorded CTRL counts")
        if protocol == "e91" and all(c in d.names for c in CHSH_SETTINGS):
            value, signed, support = chsh(d)
            if np.any(np.abs(signed) > support) or np.any((signed + support) % 2):
                raise ValueError("E91 signed setting counts violate ±1 outcome support")
            details = dict(group=d.groups, chsh=value)
            for i, channel in enumerate(CHSH_SETTINGS):
                details[f"{channel}_signed"] = signed[:, i]
                details[f"{channel}_support"] = support[:, i]
            pd.DataFrame(details).to_csv(out / "e91_chsh_by_setting.csv", index=False)
    observations = pd.concat(observations, ignore_index=True)
    observations.to_csv(out / "observations.csv.gz", index=False)
    pd.DataFrame(budgets).to_csv(out / "budgets.csv", index=False)
    generator = sha256(ROOT / "qkd_pipeline.py")
    for protocol, d in data.items():
        if d.provenance["simulator_source_sha256"] != generator:
            findings.append(f"{protocol}: saved generator hash differs from the checked-out generator or is missing")
        if not d.provenance["manifest_present"]:
            findings.append(f"{protocol}: archived checksum manifest unavailable")
    save_json(out / "audit.json", dict(
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        code_sha256={p: sha256(ROOT / p) for p in (
            "run_physics_pilot.py", "run_physics_monitor.py", "qkd_transfer/physics_monitor.py",
            "qkd_transfer/data.py", "qkd_transfer/evaluation.py", "qkd_transfer/acgan_replay.py")},
        generator_sha256=generator, chsh_settings=CHSH_SETTINGS, chsh_signs=CHSH_SIGNS,
        bkm07=dict(key="SIFT_KEY, Bob measurement vs Alice final",
                   ctrl="surviving CTRL_Z / CTRL_X, Alice sent vs Alice final",
                   monitor="surviving SIFT_MONITOR, Bob measurement vs Alice final"),
        datasets={p: d.provenance for p, d in data.items()}, findings=findings))
    return data, observations, findings


def verify(run, observations, data):
    manifest = json.loads((run / "manifest.json").read_text())
    for protocol, runs in data.items():
        for key in ("arrays_sha256", "metadata_sha256", "schema_sha256"):
            if manifest["datasets"][protocol][key] != runs.provenance[key]:
                raise ValueError(f"{protocol}: inputs changed between the audit and fit")
    alpha = manifest["options"]["alpha"]
    metrics = pd.read_csv(run / "metrics.csv", float_precision="round_trip").set_index(KEY, verify_integrity=True)
    predictions = pd.read_csv(run / "predictions.csv.gz", float_precision="round_trip")
    calibrators = pd.read_csv(run / "calibration_scores.csv.gz", float_precision="round_trip")
    if predictions.duplicated(KEY + ["group"]).any() or calibrators.duplicated(POLICY + ["group"]).any():
        raise ValueError("Duplicate prediction or calibration groups")
    lookup = observations.set_index("group", verify_integrity=True)
    train = set().union(*map(set, manifest["training_groups"].values()))
    test = set(predictions.group)
    if train & test or set(calibrators.group) & train:
        raise ValueError("Training overlaps evaluation or calibration")
    if np.any(lookup.loc[calibrators.group, "label"].to_numpy() != 0):
        raise ValueError("Non-honest calibration input")
    if not np.array_equal(lookup.loc[predictions.group, "label"].to_numpy(), predictions.label):
        raise ValueError("Prediction labels differ from the saved counts")
    num_for = {}
    for key, rows in calibrators.groupby(POLICY, sort=False):
        if key[3] != "stress_honest_target" and not lookup.loc[rows.group, "split"].eq("cal_B").all():
            raise ValueError(f"Unexpected nominal calibration split for {key}")
        if key[3] == "stress_honest_target" and not lookup.loc[rows.group, "split"].eq("stress").all():
            raise ValueError(f"Unexpected stress calibration split for {key}")
        groups = set(rows.group)
        if groups & test:
            raise ValueError(f"Honest calibration overlaps evaluation for {key}")
        if groups != set(manifest["calibrator_groups"]["/".join(map(str, key))]):
            raise ValueError(f"Calibration manifest differs for {key}")
        result = honest_threshold(rows.score, alpha, upper_bound=np.inf)
        num_for[key] = (result["threshold"], len(rows), result["insufficient_resolution"])
    support = []
    verified_keys = set()
    for key, rows in predictions.groupby(KEY, sort=False):
        verified_keys.add(key)
        threshold, count, unresolved = num_for.get(key[:-1], (np.inf, 0, True))
        original = metrics.loc[key]
        if not (np.isclose(threshold, original.threshold, rtol=1e-8)
                and count == original.n_calibration and unresolved == original.insufficient_resolution):
            raise ValueError(f"Threshold cannot be reproduced for {key}")
        result, alerts = score_metrics(rows.label.to_numpy(), rows.score.to_numpy(), threshold, alpha)
        if not np.array_equal(alerts, rows.alert):
            raise ValueError(f"Archived alerts differ for {key}")
        for name, value in result.items():
            expected = original[name]
            if not np.isclose(np.nan if value is None else value, expected, equal_nan=True):
                raise ValueError(f"Metric {name} differs for {key}")
        for lo, hi, bucket in ((0, 0, "0"), (1, 63, "1–63"), (64, 255, "64–255"),
                               (256, 1023, "256–1023"), (1024, np.inf, "1024+")):
            values = lookup.loc[rows.group, "key_support"].to_numpy()
            keep = (values >= lo) & (values <= hi)
            if keep.any():
                stratified, _ = score_metrics(rows.label.to_numpy()[keep], rows.score.to_numpy()[keep],
                                               threshold, alpha)
                support.append(dict(zip(KEY, key), support_bin=bucket, **stratified))
    if verified_keys != set(metrics.index):
        raise ValueError("Evaluation rows and prediction groups differ")
    pd.DataFrame(support).to_csv(run / "by_key_support.csv", index=False)
    return metrics.reset_index(), predictions


def plots(metrics, predictions, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    cross = metrics.query("source != target and model == 'qber' and split == 'test'").copy()
    cross = cross[(cross.calibration == "source_frozen") |
                  ((cross.calibration == "honest_target_threshold") & (cross.budget == -1))]
    cross["direction"] = cross.source + " → " + cross.target
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for axis, name, title in zip(axes, ["far", "recall"], ["Honest false alarms", "Attack recall"]):
        frame = cross.pivot(index="direction", columns="calibration", values=name)
        frame = frame.reindex(columns=["source_frozen", "honest_target_threshold"])
        frame.columns = ["Frozen source", "Honest target"]
        (frame * 100).plot.bar(ax=axis, rot=25, color=["#247087", "#d28a47"])
        axis.set(title=title, ylabel="Observed test rate (%)", xlabel="", ylim=(0, 105))
        if name == "far":
            axis.axhline(cross.target_far.iloc[0] * 100, color="grey", linestyle="--", linewidth=1)
    fig.savefig(run / "threshold_transfer.png", dpi=175)
    plt.close(fig)

    candidates = predictions[(predictions.calibration == "source_frozen") &
                             (predictions.split == "test") & (predictions.source != predictions.target) &
                             predictions.model.isin(BASICS)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for axis, ((source, target), rows) in zip(axes.flat, candidates.groupby(["source", "target"])):
        for name, group in rows.dropna(subset=["score"]).groupby("model"):
            if group.label.eq(0).any() and group.label.ne(0).any():
                far, recall, _ = roc_curve(group.label.ne(0), group.score, drop_intermediate=False)
                axis.step(far * 100, recall * 100, where="post", label=name.replace("_", " "))
        axis.axvline(cross.target_far.iloc[0] * 100, color="grey", linewidth=.8, linestyle="--")
        axis.set(title=f"{source.upper()} → {target.upper()}",
                 xlim=(0, max(15, cross.target_far.iloc[0] * 150)), ylim=(0, 100))
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Observed test false alarms (%)")
    fig.supylabel("Observed test attack recall (%)")
    fig.savefig(run / "low_far_roc.png", dpi=175)
    plt.close(fig)


def decision_inventory(metrics, run):
    alpha = metrics.target_far.iloc[0]
    out = metrics.copy()
    out["failure"] = np.select(
        [out.insufficient_resolution, out.coverage < .95, out.far > alpha,
         out.auroc <= .55, out.test_roc_recall_at_far < .10],
        ["insufficient_calibration", "low_coverage", "observed_far_above_target",
         "weak_ranking", "low_descriptive_recall"],
        default="none_flagged")
    out[out.failure != "none_flagged"].to_csv(run / "failure_inventory.csv", index=False)
    selected = out[(out.split == "test") & (out.source != out.target) &
                   (out.calibration == "honest_target_threshold") & (out.budget == -1) &
                   out.model.isin(["raw_logistic", "residual_logistic"])]
    by_direction = selected.pivot(index=["source", "target"], columns="model",
                                 values=["far", "recall", "coverage", "insufficient_resolution"])
    raw, residual = (by_direction.xs(name, level="model", axis=1)
                     for name in ("raw_logistic", "residual_logistic"))
    delta = pd.DataFrame(dict(raw_far=raw.far, residual_far=residual.far,
                              raw_recall=raw.recall, residual_recall=residual.recall))
    delta["recall_gain"] = residual.recall - raw.recall
    delta["pilot_candidate"] = ((raw.far <= alpha) & (residual.far <= alpha)
                                 & (raw.coverage >= .95) & (residual.coverage >= .95)
                                 & (raw.coverage == residual.coverage)
                                 & raw.insufficient_resolution.eq(False)
                                 & residual.insufficient_resolution.eq(False)
                                 & (delta.recall_gain >= .05))
    delta.to_csv(run / "pilot_scale_screen.csv")
    return dict(rows=len(metrics), failure_counts=out.failure.value_counts().to_dict(),
                candidate_directions=[f"{a}/{b}" for a, b in delta.index[delta.pilot_candidate]],
                screen="Recall gain >= 5 points with both observed FARs at target or lower, equal coverage >= 95%, and supported thresholds. Candidates need independent replication. The FARs may differ.")


def run_stage(name, data_root, out, args, *, reserve, archive=None, generation_seconds=None):
    print(f"[0–6 h] Audit {name}", flush=True)
    out.mkdir()
    start = perf_counter()
    data, observations, findings = audit(data_root, out / "audit")
    audit_seconds = perf_counter()-start

    print(f"[6–32 h] Fit scores and calibrate {name}", flush=True)
    run = out / "monitor"
    start = perf_counter()
    subprocess.run([sys.executable, str(ROOT / "run_physics_monitor.py"),
                    "--data-root", str(data_root), "--out", str(run),
                    "--target-budgets", *map(str, args.target_budgets),
                    "--few-shot", str(args.few_shot), "--alpha", str(args.alpha),
                    "--stress-calibration", str(reserve)], check=True, cwd=ROOT)
    monitor_seconds = perf_counter()-start
    acgan = dict(status="archive_unavailable")
    if archive:
        from qkd_transfer.acgan_replay import replay
        try:
            acgan = replay(data, archive, out)
        except (OSError, ValueError, KeyError, ImportError) as err:
            acgan = dict(status="unavailable_or_mismatch", reason=str(err))
    save_json(out / "acgan_status.json", acgan)

    print(f"[32–48 h] Verify predictions and write plots for {name}", flush=True)
    start = perf_counter()
    metrics, predictions = verify(run, observations, data)
    plots(metrics, predictions, run)
    status = decision_inventory(metrics, run)
    status.update(audit_findings=findings, acgan=acgan["status"], seconds=dict(
        generation=generation_seconds, audit=audit_seconds, monitor=monitor_seconds,
        verification_and_plots=perf_counter()-start))
    timings = pd.read_csv(run / "timings.csv")
    timings["microseconds_per_session"] = timings.seconds * 1e6 / timings.sessions
    timings.to_csv(run / "timings.csv", index=False)
    save_json(out / "complete.json", status)
    return status


def generate_cases(args, out):
    from qkd_pipeline import Config, generate

    for seed in args.data_seeds:
        for suite in args.generate:
            name = f"{suite}-{seed}"
            root = out / "simulations" / name
            start = perf_counter()
            generate(Config(out=str(root), data_seed=seed, stress_suite=suite,
                            runs_per_class=args.runs_per_class, key_events=args.key_events,
                            calibration_extra_per_class=args.calibration_per_class,
                            stress_per_class=args.stress_runs, device="cpu", smoke=True))
            yield name, root, perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--acgan-run", type=Path, help="Optional archived detector-smoke output")
    parser.add_argument("--stress-root", nargs="+", type=Path, default=[],
                        help="Optional saved three-protocol isolated stress datasets")
    parser.add_argument("--generate", nargs="+", choices=["drift", "visibility"], default=[])
    parser.add_argument("--data-seeds", nargs="+", type=int, default=[2026120103])
    parser.add_argument("--key-events", type=int, default=64)
    parser.add_argument("--runs-per-class", type=int, default=50)
    parser.add_argument("--calibration-per-class", type=int, default=45)
    parser.add_argument("--stress-runs", type=int, default=50)
    parser.add_argument("--stress-reserve", type=int, default=25)
    parser.add_argument("--few-shot", type=int, default=5)
    parser.add_argument("--target-budgets", nargs="+", type=int, default=[25, 50, 100, 200, -1])
    parser.add_argument("--alpha", type=float, default=.05)
    args = parser.parse_args()
    if (args.runs_per_class < 20 or min(args.key_events, args.calibration_per_class,
                                       args.stress_reserve, args.stress_runs) < 1
            or args.stress_reserve >= args.stress_runs):
        parser.error("Require >=20 runs per class, positive budgets and a stress reserve below the stress count")
    if len(set(args.data_seeds)) != len(args.data_seeds) or len(set(args.generate)) != len(args.generate):
        parser.error("Use distinct seeds and stress suites")
    out = args.out.resolve()
    for root in [args.data_root, *args.stress_root]:
        root = root.resolve()
        if root == out or root in out.parents or out in root.parents:
            parser.error("Choose an output directory outside the input datasets")
    out.mkdir(parents=True, exist_ok=False)
    summary = {"saved": run_stage("saved", args.data_root.resolve(), out / "saved", args,
                                   reserve=0, archive=args.acgan_run)}
    for i, root in enumerate(args.stress_root, 1):
        name = f"saved_stress_{i}"
        summary[name] = run_stage(name, root.resolve(), out / name, args, reserve=args.stress_reserve)
    if args.generate:
        audit_data = json.loads((out / "saved/audit/audit.json").read_text())["datasets"]
        used_seeds = {d["config"].get("data_seed") for d in audit_data.values()}
        if used_seeds.intersection(args.data_seeds):
            parser.error("Generated confirmation seeds must differ from the saved datasets")
        for name, root, seconds in generate_cases(args, out):
            summary[name] = run_stage(name, root, out / name, args,
                                      reserve=args.stress_reserve, generation_seconds=seconds)
    save_json(out / "complete.json", summary)
    print(f"Completed pilot in {out}", flush=True)


if __name__ == "__main__":
    main()
