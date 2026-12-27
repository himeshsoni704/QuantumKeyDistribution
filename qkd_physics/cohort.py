"""Fixed-emission segmented controls, independent sessions and scenario metadata."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import qkd_pipeline as sim
from .diagnostics import fixed_run
from qkd_transfer.data import load_runs

FAMILIES = dict(
    bb84=["intercept_resend", "pns", "blocking", "loss_manipulation", "pns_matched"],
    bkm07=["symmetric_attack", "asymmetric_attack"],
    e91=["intercept_resend", "ancilla", "extra_depolarisation"],
)


def generate(
    out,
    seed=17,
    per_class=10,
    calibration=100,
    windows=50,
    rounds=1000,
    shift=False,
    progress=0,
):
    root = Path(out)
    if min(per_class, calibration, windows, rounds) < 1:
        raise ValueError("positive sizes required")
    root.mkdir(parents=True, exist_ok=False)
    (root / "feature_schema.json").write_text(
        json.dumps(dict(names=list(sim.FEATURES) + ["roundtrip_observed"]))
    )
    for ip, (p, attacks) in enumerate(FAMILIES.items()):
        path = root / p
        path.mkdir()
        records = []
        nums = []
        dens = []
        splits = {}
        for split, size in zip(
            ("train", "val", "cal_A", "cal_B", "test"),
            (per_class, max(2, per_class // 4), 2, calibration, per_class),
        ):
            splits[split] = []
            for i in range(size):
                for label, attack in enumerate(
                    ["honest"] if split == "cal_B" else ["honest"] + attacks
                ):
                    idx = len(records)
                    if progress and idx % progress == 0:
                        print("Generating", seed, p, split, "session", idx, flush=True)
                    context, draw = np.random.SeedSequence([seed, ip, idx]).spawn(2)
                    rng = np.random.default_rng(context)
                    duration = int(
                        rng.choice(
                            [v for v in (1, 2, 5, 10, 25, 50) if v <= windows]
                            + (
                                [windows]
                                if windows not in (1, 2, 5, 10, 25, 50)
                                else []
                            )
                        )
                    )
                    start = int(rng.integers(windows - duration + 1))
                    strength = (
                        float(rng.choice([0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1]))
                        if label
                        else 0.0
                    )
                    noise = dict(
                        error=float(rng.uniform(0.01, 0.05)),
                        visibility=float(rng.uniform(0.88, 0.99)),
                        distance=float(rng.uniform(5, 25)),
                    )
                    if shift and split == "test":
                        noise.update(profile="bursty", distance=35.0)
                    a, b, _ = fixed_run(
                        p,
                        attack,
                        strength,
                        noise,
                        duration,
                        start,
                        draw,
                        windows,
                        rounds,
                        include_roundtrip=True,
                    )
                    nums.append(a)
                    dens.append(b)
                    splits[split].append(idx)
                    records.append(
                        dict(
                            label=label,
                            group_id=f"{seed}-{ip}-{idx}",
                            attack=attack,
                            strength=strength,
                            duration=duration,
                            start=start,
                            **noise,
                        )
                    )
        np.savez_compressed(path / "arrays.npz", num=nums, den=dens)
        pd.DataFrame(records).to_csv(path / "runs.csv", index=False)
        (path / "splits.json").write_text(json.dumps(splits))
        cfg = dict(
            seed=seed,
            protocol=p,
            attacks=attacks,
            rounds=rounds,
            windows=windows,
            segmented=True,
            shift=shift,
            per_class=per_class,
            calibration=calibration,
        )
        if p == "bb84":
            cfg["public_intensities"] = [sim.MU_SIGNAL, sim.MU_DECOY, sim.MU_VACUUM]
        (path / "config.json").write_text(json.dumps(cfg))
        load_runs(root, p)
        print(p, len(records), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    for key, value in dict(
        seed=17, per_class=10, calibration=100, windows=50, rounds=1000
    ).items():
        a.add_argument("--" + key.replace("_", "-"), default=value, type=int)
    a.add_argument("--shift", action="store_true")
    generate(**vars(a.parse_args()))
