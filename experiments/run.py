"""Run the experiments behind the paper, one stage at a time.

Every stage starts the frozen research code with the archived settings, limited to the
parts that the paper reports. Finished steps are skipped on a second call.

usage: python -m experiments.run STAGE --root RUNS [--dry-run] [--smoke] [--device cpu]

stages
  data            Study 1 sessions, 2,000 key bits, seed 20260913
  short           two sets with 64 key bits (Figure 4b)
  zero_shot       six detectors, source only (Figure 2, Tables S3 and S5)
  qber            the QBER rule (Section 3.1, Table S7)
  repairs         nine configurations and both repairs (Figure 5, Table S7)
  architectures   four further architectures (Table S4)
  replication     BKM07 to E91 on six further datasets (Table S6)
  study2          five datasets with two-way optics (Figures 4c, 6, 7, S1)
  label_budget    pretraining against no pretraining (Figure S2, exploratory)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    *("data", "short", "zero_shot", "qber", "repairs"),
    *("architectures", "replication", "study2", "label_budget"),
)
SEEDS = [0, 1, 2, 3, 4]


def commands(stage, root, device="cpu", workers=4, smoke=False):
    """(output folder, command) for every step of a stage."""
    root = Path(root).resolve()
    study1 = root / "study1"
    seeds = SEEDS[:1] if smoke else SEEDS
    epochs = 2 if smoke else 100
    bootstrap = 20 if smoke else 1000

    def transfer(name, models, schema, normalization, regimes, representations=("latent",)):
        out = root / name
        return out, [
            *("run_transfer_study.py", "run", "--data-root", study1, "--out", out),
            *("--models", *models, "--schemas", schema, "--normalizations", normalization),
            *("--representations", *representations, "--regimes", *regimes, "--seeds", *seeds),
            *("--epochs", epochs, "--bootstrap", bootstrap, "--device", device, "--resume"),
        ]

    detectors = ["logistic", "rf", "boosting", "mlp", "ae_lstm", "jepa_lstm"]
    nine = ["logistic", "rf", "boosting", "mlp", "lstm", "ae_lstm", "jepa_lstm"]
    both = ("latent", "combined")
    small = ["--smoke"] if smoke else []
    generate = ["-m", "experiments.generate_study1", "--workers", workers, *small]

    if stage == "data":
        return [(study1, [*generate, "--out", study1])]
    if stage == "short":
        return [
            (root / f"short_{s}", [*generate, "--short", "--data-seed", s, "--out", root / f"short_{s}"])
            for s in (2026120103, 2026120104)
        ]
    if stage == "zero_shot":
        return [transfer("zero_shot", detectors, "common", "standard", ["within", "zero_shot", "lopo"])]
    if stage == "qber":
        return [transfer("qber", ["qber"], "qber", "raw", ["within", "zero_shot"])]
    if stage == "repairs":
        source = transfer("source_threshold", nine, "common", "standard", ["within", "zero_shot"], both)
        renormalised = transfer("renormalised", nine, "common", "honest", ["within", "reference"], both)
        out = root / "reset"
        reset = [
            *("-m", "qkd_cross_protocol.recalibrate", "--data-root", study1, "--out", out),
            *("--baselines-root", root / "source_threshold", "--bootstrap", bootstrap, "--device", device),
        ]
        return [source, renormalised, (out, reset)]
    if stage == "architectures":
        out = root / "architectures"
        config = ROOT / "configs" / ("cross_protocol_smoke.json" if smoke else "cross_protocol_paper.json")
        run = ["-m", "qkd_cross_protocol.runner", "run", "--data-root", study1, "--out", out]
        return [(out, [*run, "--config", config, "--device", device, "--resume"])]
    if stage == "replication":
        steps = []
        size = []
        if smoke:
            size = ["--train-per-class", 8, "--val-per-class", 4, "--calibration-per-class", 4]
            size += ["--honest-calibration", 24, "--honest-test", 6, "--attack-test", 4]
        for name, extra in (("replication_1", []), ("replication_2", ["--focused"])):
            first = 2026112101 if name == "replication_1" else 2026112401
            data_seeds = [first] if smoke else [first, first + 1, first + 2]
            out = root / name
            steps.append(
                (
                    out,
                    [
                        *("tools/qkd_followup.py", "replicate", *extra, "--data-root", study1),
                        *("--existing-study", root / "zero_shot", "--out", out),
                        *("--data-seeds", *data_seeds, "--model-seeds", *seeds, *size),
                        *("--epochs", epochs, "--bootstrap", bootstrap, "--device", device),
                    ],
                )
            )
        return steps
    if stage == "study2":
        design = json.loads((ROOT / "configs/physics/three_studies.json").read_text())
        size = design["full"]
        if smoke:
            size = dict(windows=5, rounds=1000, calibration=100, per_class=4)
        steps = []
        for s in design["full_seeds"][: 1 if smoke else None]:
            data, out = root / f"study2_data_{s}", root / f"study2_{s}"
            shape = [x for k, v in size.items() for x in ("--" + k.replace("_", "-"), v)]
            steps.append((data, ["-m", "qkd_physics.cohort", "--out", data, "--seed", s, *shape]))
            fit = ["--data-root", data, "--seed", design["model_seed"], "--epochs", epochs]
            steps.append((out, ["-m", "qkd_physics.loss_pilot", *fit, "--out", out, "--scan"]))
            gate = root / f"study2_gate_{s}"
            steps.append((gate, ["-m", "qkd_physics.gate_study", *fit, "--out", gate]))
        return steps
    if stage == "label_budget":
        out = root / "label_budget"
        config = ROOT / "configs/physics" / ("evidence_smoke.json" if smoke else "evidence.json")
        run = ["-m", "qkd_physics.benchmark", "run", "--config", config, "--data-root", study1, "--out", out]
        return [(out, run)]
    raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--root", type=Path, required=True, help="folder for data and results")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=4, help="processes for simulation")
    parser.add_argument("--smoke", action="store_true", help="tiny run that only shows the code works")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    args = parser.parse_args()
    for out, command in commands(args.stage, args.root, args.device, args.workers, args.smoke):
        command = [str(x) for x in command]
        print("python", *command, flush=True)
        if args.dry_run:
            continue
        # Kept next to the output folder, because some programs refuse an existing folder.
        marker = out.with_name(out.name + ".done")
        if marker.exists():
            print("already done", flush=True)
            continue
        if args.stage == "study2" and out.exists():
            # These programs refuse an existing folder. An interrupted one is kept aside.
            number = 1
            while (aside := out.with_name(f"{out.name}.interrupted{number}")).exists():
                number += 1
            out.rename(aside)
            print(f"moved the interrupted folder to {aside.name}", flush=True)
        args.root.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
        marker.touch()


if __name__ == "__main__":
    main()
