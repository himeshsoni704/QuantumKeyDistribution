"""Small fixed-emission physics diagnostics; never rewrite historical datasets.

Segments reset detector memory, a documented limitation of this v1 experiment.
No future duration information or oracle channel parameter is passed to a model.
"""

import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom, wasserstein_distance
from qkd_transfer.evaluation import save_json


def exact_binomial_observability(n, q0, q1, alpha=0.05):
    """Oracle-known simple hypotheses. This is a diagnostic upper reference,
    not a security proof or a bound for composite unknown-noise hypotheses."""
    k = np.arange(n + 1)
    p0 = binom.pmf(k, n, q0)
    p1 = binom.pmf(k, n, q1)
    tv = 0.5 * np.abs(p1 - p0).sum()
    # Choose deterministic threshold on count, with FAR <= alpha under H0.
    threshold = int(binom.ppf(1 - alpha, n, q0))
    return dict(
        n=n,
        q0=q0,
        q1=q1,
        total_variation=float(tv),
        equal_prior_bayes_accuracy=float((1 + tv) / 2),
        threshold=threshold,
        false_alarm=float(binom.sf(threshold, n, q0)),
        recall=float(binom.sf(threshold, n, q1)),
        kl_bernoulli=(
            float(q1 * np.log(q1 / q0) + (1 - q1) * np.log((1 - q1) / (1 - q0)))
            if 0 < q0 < 1 and 0 < q1 < 1
            else None
        ),
    )


def fixed_run(
    protocol,
    attack,
    strength,
    noise,
    duration,
    start,
    seed,
    windows=50,
    rounds_per_window=1000,
    include_roundtrip=False,
):
    import qkd_pipeline as sim

    rng = np.random.default_rng(seed)
    nums = []
    dens = []
    for t in range(windows):
        active = start <= t < start + duration
        s = strength if active else 0.0
        mode = attack if s else "none"
        det = dict(
            drift_amp=noise.get("drift", 0.0),
            noise_profile=noise.get("profile", "stationary"),
        )
        if protocol == "bb84":
            r = sim.simulate_bb84_decoy(
                rounds_per_window,
                noise.get("distance", 10),
                mode,
                s,
                rng=rng,
                detector=det,
                e_detector=noise.get("error", 0.02),
            )
            r = {
                k: r[k]
                for k in ("bit_A", "bit_B", "bas_A", "bas_B", "k", "click", "sift")
            }
        elif protocol == "bkm07":
            det.update(
                optical_model="two_way",
                eta_bob_detector=0.2,
                eta_alice_detector=0.2,
                bob_dark=noise.get("dark", 1.7e-6),
                alice_dark=noise.get("dark", 1.7e-6),
            )
            forward = s * 0.25 if attack == "asymmetric_attack" else s
            r = sim.simulate_bkm07_batch(
                rounds_per_window,
                noise.get("distance", 10),
                mode,
                forward,
                s,
                rng=rng,
                detector=det,
                e_detector=noise.get("error", 0.02),
            )
        else:
            obs = sim.run_e91(
                rounds_per_window,
                V=noise.get("visibility", 0.95),
                eve_mode=mode,
                eve_intensity=s,
                rng=rng,
                drift_amp=det["drift_amp"],
                noise_profile=det["noise_profile"],
                optical_efficiency=0.8,
                dark_count=noise.get("dark", 1e-5),
            )
            r = dict(zip(("a", "b", "ra", "rb"), obs))
        num, den, _ = sim.window_features(protocol, r, 1)
        if include_roundtrip:
            errors = support = 0
            if protocol == "bkm07":
                keep = r["survived"] & (r["round_type"] == "SIFT_KEY")
                errors = np.count_nonzero(keep & (r["bit_A"] != r["bit_A_final"]))
                support = keep.sum()
            num = np.column_stack((num, [errors]))
            den = np.column_stack((den, [support]))
        nums.append(num[0])
        dens.append(den[0])
    return (
        np.asarray(nums),
        np.asarray(dens),
        list(sim.FEATURES) + (["roundtrip_observed"] if include_roundtrip else []),
    )


def run(out, replicates=8, windows=50, rounds=1000, pilot=False):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new diagnostic output directory")
    out.mkdir(parents=True, exist_ok=True)
    families = {
        "bb84": [
            "intercept_resend",
            "pns",
            "pns_matched",
            "blocking",
            "loss_manipulation",
        ],
        "bkm07": ["symmetric_attack", "asymmetric_attack"],
        "e91": ["intercept_resend", "ancilla", "extra_depolarisation"],
    }
    conditions = [
        dict(error=0.02, visibility=0.95, distance=10),
        dict(error=0.06, visibility=0.85, distance=10),
        dict(error=0.02, visibility=0.95, distance=35),
        dict(error=0.02, visibility=0.95, distance=10, profile="bursty"),
    ]
    rows = []
    paired = []
    for p in families:
        for attack, noise_id, strength, duration, position in itertools.product(
            families[p][:1] if pilot else families[p],
            range(1 if pilot else len(conditions)),
            [0.05, 0.3],
            [2] if pilot else [2, windows],
            [0] if pilot else [0, 0.5],
        ):
            start = min(windows - duration, int(position * windows))
            honest = []
            attacked = []
            for seed in range(replicates):
                # Same operating condition and pair id; independent random draws.
                a, den, names = fixed_run(
                    p,
                    attack,
                    strength,
                    conditions[noise_id],
                    duration,
                    start,
                    10000 + seed,
                    windows,
                    rounds,
                )
                h, hd, _ = fixed_run(
                    p,
                    "none",
                    0,
                    conditions[noise_id],
                    duration,
                    start,
                    20000 + seed,
                    windows,
                    rounds,
                )
                ar = np.divide(
                    a.sum(0),
                    den.sum(0),
                    out=np.full(a.shape[1], np.nan),
                    where=den.sum(0) > 0,
                )
                hr = np.divide(
                    h.sum(0),
                    hd.sum(0),
                    out=np.full(h.shape[1], np.nan),
                    where=hd.sum(0) > 0,
                )
                honest.append(hr)
                attacked.append(ar)
                paired.append(
                    dict(
                        protocol=p,
                        attack=attack,
                        condition=noise_id,
                        strength=strength,
                        duration=duration,
                        start=start,
                        pair=seed,
                        **{"attack:" + n: float(v) for n, v in zip(names, ar)},
                        **{"honest:" + n: float(v) for n, v in zip(names, hr)}
                    )
                )
            honest, attacked = np.asarray(honest), np.asarray(attacked)
            for j, name in enumerate(names):
                available = np.isfinite(attacked[:, j]) & np.isfinite(honest[:, j])
                if available.sum() < 2:
                    continue
                av, hv = attacked[available, j], honest[available, j]
                diff = av - hv
                scale = np.sqrt((av.var(ddof=1) + hv.var(ddof=1)) / 2)
                rng = np.random.default_rng(0)
                boot = diff[rng.integers(len(diff), size=(1000, len(diff)))].mean(1)
                rows.append(
                    dict(
                        protocol=p,
                        attack=attack,
                        condition=noise_id,
                        strength=strength,
                        duration=duration,
                        start=start,
                        feature=name,
                        honest_mean=hv.mean(),
                        attack_mean=av.mean(),
                        difference=diff.mean(),
                        available_pairs=len(diff),
                        ci_low=np.quantile(boot, 0.025),
                        ci_high=np.quantile(boot, 0.975),
                        standardized_difference=diff.mean() / scale if scale else None,
                        wasserstein=wasserstein_distance(hv, av),
                    )
                )
            pd.DataFrame(rows).to_csv(out / "feature_effects.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_observations.csv", index=False)
    save_json(
        out / "manifest.json",
        dict(
            version="fixed_emission_segmented_v1",
            replicates=replicates,
            windows=windows,
            rounds_per_window=rounds,
            conditions=conditions,
            pilot=pilot,
            limitations=[
                "Detector/drift state resets each window",
                "Operating-condition pairs use independent random draws",
                "Not exact-K historical data",
                "Default ancilla lam retained",
                "No inference of Eve information from class label",
                "Multiple comparisons exploratory; intervals unadjusted",
            ],
        ),
    )


def pooling_demo(out):
    """Frozen identity encoder; toy observation noise, explicitly not QKD simulation."""
    from .models import Pool
    import torch

    rng = np.random.default_rng(19)
    rows = []
    honest = rng.normal(0, 1, (2000, 50, 1)).astype("float32")
    attack = rng.normal(0, 1, (1000, 50, 1)).astype("float32")
    for duration in [2, 5, 25, 50]:
        x = attack.copy()
        start = min(20, 50 - duration)
        x[:, start : start + duration, 0] += 2
        for kind in ("mean", "max", "topk", "lse", "change"):
            pool = Pool(1, kind)
            with torch.no_grad():
                h = (
                    pool(torch.tensor(honest), torch.ones((2000, 50), dtype=torch.bool))
                    .numpy()
                    .ravel()
                )
                a = (
                    pool(torch.tensor(x), torch.ones((1000, 50), dtype=torch.bool))
                    .numpy()
                    .ravel()
                )
            threshold = np.quantile(h[:1000], 0.95, method="higher")
            rows.append(
                dict(
                    pooling=kind,
                    requested_duration=duration,
                    actual_duration=duration,
                    recall=float((a > threshold).mean()),
                    false_alarm=float((h[1000:] > threshold).mean()),
                )
            )
    Path(out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(out) / "toy_fixed_encoder_pooling.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["physics", "pooling", "analytic"])
    p.add_argument("--out", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--replicates", type=int, default=8)
    p.add_argument("--rounds", type=int, default=1000)
    a = p.parse_args()
    if a.command == "physics":
        run(a.out, a.replicates, rounds=a.rounds, pilot=a.pilot)
    elif a.command == "pooling":
        pooling_demo(a.out)
    else:
        save_json(
            Path(a.out) / "binomial_observability.json",
            [
                exact_binomial_observability(n, 0.02, 0.02 + 0.25 * f * (1 - 0.04))
                for n in [40, 2000]
                for f in [0.01, 0.05, 0.2, 1.0]
            ],
        )
