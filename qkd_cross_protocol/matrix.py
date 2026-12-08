"""Full staged QKD benchmark: individual native, pairwise transfer, three-protocol.

Uses the ORIGINAL qkd_transfer and qkd_cross_protocol runners; no new data
generation, no mutation of historical experiments, no fabricated results.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from qkd_transfer.data import load_runs

PROTOCOLS = ("bb84", "bkm07", "e91")
BASELINES = ("logistic", "rf", "boosting", "mlp", "lstm", "ae_lstm", "jepa_lstm")
ARCHITECTURES = ("shared", "dann", "shared_private", "moe")
PORTABLE_SCHEMAS = ("common", "common_support", "shared_observables")
PHASES = ("individual", "pairwise", "threeway")

@dataclass(frozen=True)
class Stage:
    name: str
    phase: str
    family: str
    schema: str
    regimes: tuple[str, ...]
    models: tuple[str, ...] = ()
    routing: str = "explicit"
    parent: str = ""

def all_stages(phase="all", ablations=True):
    phases = PHASES if phase == "all" else (phase,)
    stages = []
    if "individual" in phases:
        for schema in ("full", "specific"):
            stages.extend([
                Stage(f"individual_baselines_{schema}", "individual", "baseline",
                      schema, ("within", "joint"), BASELINES),
                Stage(f"individual_architectures_{schema}", "individual", "architecture",
                      schema, ("within", "joint"), ARCHITECTURES),
            ])
            if ablations:
                stages.append(Stage(f"individual_moe_learned_{schema}",
                                    "individual", "architecture", schema,
                                    ("within", "joint"), ("moe",), "learned"))
        stages.append(Stage("individual_qber", "individual", "baseline", "qber",
                            ("within",), ("qber",)))

    if "pairwise" in phases:
        for schema in PORTABLE_SCHEMAS:
            stages.extend([
                Stage(f"pairwise_baselines_{schema}", "pairwise", "baseline", schema,
                      ("within", "zero_shot", "few_shot"), BASELINES),
                Stage(f"pairwise_architectures_{schema}", "pairwise", "architecture",
                      schema, ("within", "zero_shot", "few_shot",
                               "honest_reference"), ARCHITECTURES),
                Stage(f"pairwise_baseline_target_honest_{schema}", "pairwise",
                      "recalibrate", schema, ("honest_reference",), (),
                      parent=f"pairwise_baselines_{schema}"),
            ])
            if ablations:
                stages.append(Stage(f"pairwise_moe_learned_{schema}",
                                    "pairwise", "architecture", schema,
                                    ("within", "zero_shot", "few_shot",
                                     "honest_reference"), ("moe",), "learned"))
        stages.append(Stage("pairwise_qber", "pairwise", "baseline", "qber",
                            ("within", "zero_shot"), ("qber",)))
        stages.append(Stage("pairwise_qber_target_honest", "pairwise", "recalibrate",
                            "qber", ("honest_reference",), (),
                            parent="pairwise_qber"))
        for normalization in ("raw", "honest"):
            stages.extend([
                Stage(f"pairwise_baselines_common_norm_{normalization}", "pairwise",
                      "baseline", "common", ("within", "zero_shot", "reference"),
                      BASELINES),
                Stage(f"pairwise_architectures_common_norm_{normalization}", "pairwise",
                      "architecture", "common", ("within", "zero_shot",
                          "honest_reference"), ARCHITECTURES),
            ])
        if ablations:
            stages.append(Stage("pairwise_tcn_single_scale", "pairwise", "architecture",
                                "common", ("within", "zero_shot", "honest_reference"),
                                ("shared",)))
    if "threeway" in phases:
        for schema in PORTABLE_SCHEMAS:
            stages.extend([
                Stage(f"threeway_baselines_{schema}", "threeway", "baseline",
                      schema, ("lopo", "lopo_few_shot", "joint"), BASELINES),
                Stage(f"threeway_architectures_{schema}", "threeway", "architecture",
                      schema, ("lopo", "lopo_few_shot", "joint"), ARCHITECTURES),
            ])
            if ablations:
                stages.append(Stage(f"threeway_moe_learned_{schema}",
                                    "threeway", "architecture", schema,
                                    ("lopo", "lopo_few_shot", "joint"), ("moe",), "learned"))
        stages.append(Stage("threeway_qber", "threeway", "baseline", "qber",
                            ("lopo", "joint"), ("qber",)))
        for normalization in ("raw", "honest"):
            stages.append(Stage(f"threeway_baselines_common_norm_{normalization}",
                                "threeway", "baseline", "common", ("lopo", "joint"),
                                BASELINES))
        if ablations:
            stages.append(Stage("threeway_dann_lambda_zero", "threeway", "architecture",
                                "common", ("lopo", "joint"), ("dann",)))
            stages.append(Stage("threeway_dann_lambda_half", "threeway", "architecture",
                                "common", ("lopo", "joint"), ("dann",)))
    return stages

def profile(profile):
    if profile == "pilot":
        return dict(seeds=[0], epochs=5, patience=3, bootstrap=100,
                    budgets=[5, -10], representations=["latent"])
    return dict(seeds=[0, 1, 2, 3, 4], epochs=100, patience=10,
                bootstrap=1000, budgets=[5, 20, 100, -10, -1],
                representations=["latent", "combined"])

def architecture_config(stage, p):
    norm=("raw" if stage.name.endswith("norm_raw") else
          "honest" if stage.name.endswith("norm_honest") else "standard")
    scales=[1] if stage.name=="pairwise_tcn_single_scale" else [1,2,4]
    adversarial_weight=(0.0 if stage.name=="threeway_dann_lambda_zero" else
                        .5 if stage.name=="threeway_dann_lambda_half" else .1)
    return dict(schema=stage.schema, normalization=norm,
                hidden=32, scales=scales, epochs=p["epochs"],
                patience=p["patience"], batch_size=32, lr=0.001,
                bootstrap=p["bootstrap"], alpha=0.05,
                domain_lambda=0.1, adversarial_weight=adversarial_weight,
                routing=stage.routing, lora_rank=4,
                modes=list(stage.models), regimes=list(stage.regimes),
                seeds=p["seeds"], budgets=p["budgets"],
                adaptation=["head_only","lora","full"],
                evaluate_stress=True)

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(temp, path)

def stage_cmd(s, args, p):
    root = Path(args.out_root).resolve()
    out = root/"stages"/s.name
    base = ["--data-root", str(Path(args.data_root).resolve()), "--out", str(out)]
    if s.family == "architecture":
        config = root/"configs"/(s.name+".json")
        cmd = [sys.executable, "-u", "-m", "qkd_cross_protocol.runner",
               "run", *base, "--config", str(config),
               "--device", args.device, "--threads", str(args.threads)]
        if (out/"manifest.json").exists():
            cmd.append("--resume")
    elif s.family == "baseline":
        cmd = [sys.executable, "-u", "run_transfer_study.py", "run", *base,
               "--schemas", s.schema,
               "--normalizations", ("raw" if s.schema=="qber" or s.name.endswith("norm_raw") else
                    "honest" if s.name.endswith("norm_honest") else "standard"),
               "--models", *s.models, "--representations",
               *p["representations"], "--regimes", *s.regimes,
               "--seeds", *map(str,p["seeds"]),
               "--budgets", *map(str,p["budgets"]),
               "--epochs", str(p["epochs"]), "--patience", str(p["patience"]),
               "--batch-size", "32", "--bootstrap", str(p["bootstrap"]),
               "--alpha", "0.05", "--device", args.device,
               "--threads", str(args.threads)]
        if (out/"study.json").exists():
            cmd.append("--resume")
    else:
        cmd = [sys.executable, "-u", "-m", "qkd_cross_protocol.recalibrate",
               "--data-root", str(Path(args.data_root).resolve()),
               "--baselines-root", str(root/"stages"/s.parent),
               "--out", str(out), "--device", args.device,
               "--threads", str(args.threads),
               "--bootstrap", str(p["bootstrap"]), "--alpha", "0.05"]
    return cmd

def validation(args):
    root = Path(args.data_root).resolve()
    output = Path(args.out_root).resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Output root must be a separate directory, not nested in source")
    loaded = {p:load_runs(root,p) for p in PROTOCOLS}
    return {p:dict(runs=len(d.labels),
                   splits={k:len(v) for k,v in d.splits.items()},
                   sha256=d.provenance["arrays_sha256"],
                   features_active=sum(bool(d.den[:,:,i].any()) for i in range(d.num.shape[-1])))
            for p,d in loaded.items()}

def handle_lock(path):
    if path.exists():
        pidtext=path.read_text().strip()
        if not pidtext.isdigit():
            raise RuntimeError(f"Malformed running lock: {path}")
        try:
            os.kill(int(pidtext),0)
        except ProcessLookupError:
            raise RuntimeError(f"Stale lock: {path}. Manually verify no other run and rename lock.")
        else:
            raise RuntimeError(f"Already running PID={pidtext}, lock={path}")

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan","run","report"))
    parser.add_argument("--phase", choices=("all",*PHASES), default="all")
    parser.add_argument("--profile", choices=("pilot","full"), default="full")
    parser.add_argument("--data-root", default="out_full_new")
    parser.add_argument("--out-root", default="out_qkd_exhaustive_matrix")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-ablations", action="store_true")
    args=parser.parse_args(argv)
    args.out_root=str(Path(args.out_root).resolve())
    args.data_root=str(Path(args.data_root).resolve())
    selections=all_stages(args.phase, not args.no_ablations)
    p=profile(args.profile)
    if args.command == "report":
        import pandas as pd
        root=Path(args.out_root)
        rows=[]
        for stage in selections:
            csv=root/"stages"/stage.name/"results.csv"
            if csv.exists():
                frame=pd.read_csv(csv)
                frame["stage"]=stage.name
                frame["phase"]=stage.phase
                frame["family"]=stage.family
                rows.append(frame)
        if rows:
            final=pd.concat(rows,ignore_index=True)
            final.to_csv(root/"all_results.csv",index=False)
            print(f"Combined {len(final)} result rows from {len(rows)} stages")
        else:
            print("No completed results.csv files yet")
        return
    info=validation(args)
    root=Path(args.out_root)
    print(json.dumps(dict(profile=args.profile, phase=args.phase,
          stages=[s.name for s in selections], data=info,
          note="Zero shot uses ONLY portable schemas. Full/specific native studies are separate."), indent=2),flush=True)
    if args.command=="plan":
        return
    import torch
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    lock=root/"matrix.lock"
    root.mkdir(parents=True,exist_ok=True)
    # Refuse to combine data/code from different research revisions.
    source=Path(__file__).resolve().parent.parent
    checked=("qkd_cross_protocol/matrix.py","qkd_cross_protocol/runner.py",
             "qkd_cross_protocol/models.py","qkd_cross_protocol/recalibrate.py",
             "qkd_transfer/data.py","qkd_transfer/experiments.py",
             "qkd_transfer/features.py","qkd_transfer/models.py",
             "run_transfer_study.py")
    identity=dict(profile=args.profile, ablations=not args.no_ablations,
                  data_root=args.data_root, data=info,
                  code_hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
                               for name in checked})
    manifest_path=root/"suite_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())!=identity:
            raise ValueError("Suite data/config/code changed. Use a new output root.")
    else:
        atomic_json(manifest_path,identity)
    handle_lock(lock)
    try:
        descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
    except FileExistsError as error:
        raise RuntimeError(f"Another matrix run may be active: {lock}") from error
    os.write(descriptor,str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for index,s in enumerate(selections,1):
            destination=root/"stages"/s.name
            if s.family=="architecture":
                config_path=root/"configs"/(s.name+".json")
                config=architecture_config(s,p)
                if config_path.exists():
                    if json.loads(config_path.read_text()) != config:
                        raise ValueError(f"Existing config mismatch: {config_path}")
                else:
                    atomic_json(config_path,config)
            if (destination/"completion.json").exists() and s.family=="architecture":
                marker=json.loads((destination/"completion.json").read_text())
                if marker.get("completed") is True:
                    print(f"[{index}/{len(selections)}] REUSE completed {s.name}",flush=True)
                    continue
            if s.family=="recalibrate" and (destination/"completion.json").exists():
                print(f"[{index}/{len(selections)}] REUSE completed {s.name}",flush=True)
                continue
            if s.family=="baseline" and (destination/"results.csv").exists():
                print(f"[{index}/{len(selections)}] REUSE completed {s.name}",flush=True)
                continue
            if s.family=="architecture" and (destination/"process.lock").exists():
                raise RuntimeError(f"Stage has process.lock; inspect process before modifying: {destination}")
            cmd=stage_cmd(s,args,p)
            print(f"[{index}/{len(selections)}] RUN {s.name}: {' '.join(cmd)}",flush=True)
            log=(root/"logs"/(s.name+".log"))
            log.parent.mkdir(parents=True,exist_ok=True)
            with log.open("a") as stream:
                stream.write("\n=== STARTED "+time.strftime("%Y-%m-%dT%H:%M:%S")+
                             " ===\n"+' '.join(cmd)+"\n")
                stream.flush()
                process=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,
                                       cwd=Path(__file__).resolve().parent.parent,
                                       check=False)
            if process.returncode:
                print(f"FAILED stage {s.name} exit={process.returncode}; tail -80 {log}",flush=True)
                raise SystemExit(process.returncode)
            if s.family=="architecture" and not (destination/"completion.json").exists():
                raise RuntimeError(f"Missing completion marker: {destination}")
            if s.family=="baseline" and not (destination/"results.csv").exists():
                raise RuntimeError(f"Missing baseline results: {destination}")
            print(f"[{index}/{len(selections)}] COMPLETED {s.name}",flush=True)
        print("ALL CONFIGURED STAGES COMPLETED",flush=True)
    finally:
        lock.unlink(missing_ok=True)

if __name__=="__main__":
    main()
