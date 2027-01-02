"""Simulated sessions with a fixed number of rounds and a free attack schedule.

The physics is that of Study 2 (``qkd_physics.diagnostics.fixed_run``). This version allows a
different attack, strength and channel in every window.
"""

import json
import shutil

import numpy as np
import pandas as pd

import qkd_pipeline as sim
from qkd_transfer.data import load_runs

from .common import ATTACKS, PROTOCOLS, parallel

STRENGTHS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0)
DURATIONS = (1, 2, 5, 10, 25, 50)
# The matched splitting attack can hide its loss only beyond this distance.
MATCHED_PNS_KM = 14.1


def draw_noise(rng):
    """Honest settings of Study 2."""
    return dict(
        error=float(rng.uniform(0.01, 0.05)),
        visibility=float(rng.uniform(0.88, 0.99)),
        distance=float(rng.uniform(5, 25)),
    )


def record(protocol, attack, strength, noise, rng, rounds):
    """Raw observations of one window."""
    mode = attack if strength else "none"
    if protocol == "bb84":
        r = sim.simulate_bb84_decoy(
            rounds, noise["distance"], mode, strength, rng=rng, detector={}, e_detector=noise["error"]
        )
        return {k: r[k] for k in ("bit_A", "bit_B", "bas_A", "bas_B", "k", "click", "sift")}
    if protocol == "bkm07":
        detector = dict(optical_model="two_way", eta_bob_detector=0.2, eta_alice_detector=0.2)
        detector.update(bob_dark=1.7e-6, alice_dark=1.7e-6)
        # "return_attack" leaves the forward leg alone. Only B1 uses it.
        share = dict(asymmetric_attack=0.25, return_attack=0.0)
        forward = share.get(attack, 1.0) * strength
        return sim.simulate_bkm07_batch(
            *(rounds, noise["distance"], mode, forward, strength),
            rng=rng,
            detector=detector,
            e_detector=noise["error"],
        )
    observed = sim.run_e91(
        rounds,
        V=noise["visibility"],
        eve_mode=mode,
        eve_intensity=strength,
        rng=rng,
        optical_efficiency=noise.get("efficiency", 0.8),
        dark_count=1e-5,
    )
    return dict(zip(("a", "b", "ra", "rb"), observed))


def simulate(job):
    """Counts of one session, two arrays of windows by features.

    ``plan`` is a list with (attack, strength) per window. ``noise`` is one dictionary or a list
    with one per window.
    """
    protocol, plan, noise, seed, rounds = job
    rng = np.random.default_rng(seed)
    num, den = [], []
    for t, (attack, strength) in enumerate(plan):
        settings = noise[t] if isinstance(noise, list) else noise
        a, b, _ = sim.window_features(protocol, record(protocol, attack, strength, settings, rng, rounds), 1)
        num.append(a[0])
        den.append(b[0])
    return np.asarray(num, "float32"), np.asarray(den, "float32")


def simulate_chunk(jobs):
    return [simulate(job) for job in jobs]


def simulate_all(jobs, workers, chunk=100):
    """Counts of all sessions as two arrays, sessions by windows by features."""
    parts = [jobs[i : i + chunk] for i in range(0, len(jobs), chunk)]
    out = [session for part in parallel(simulate_chunk, parts, workers) for session in part]
    return np.stack([x[0] for x in out]), np.stack([x[1] for x in out])


def block(attack, strength, start, duration, windows):
    """One attack of constant strength in consecutive windows."""
    return [(attack, strength if start <= t < start + duration else 0.0) for t in range(windows)]


def draw_block(rng, attack, windows):
    durations = [d for d in DURATIONS if d <= windows]
    duration = int(rng.choice(durations))
    start = int(rng.integers(windows - duration + 1))
    strength = float(rng.choice(STRENGTHS)) if attack != "none" else 0.0
    return dict(strength=strength, start=start, duration=duration)


def write_dataset(folder, protocol, num, den, rows, splits, config):
    """Store one protocol in the format that ``qkd_transfer.data.load_runs`` reads."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "arrays.npz", num=num, den=den)
    pd.DataFrame(rows).to_csv(folder / "runs.csv", index=False)
    (folder / "splits.json").write_text(json.dumps(splits))
    if protocol == "bb84":
        config = dict(config, public_intensities=[sim.MU_SIGNAL, sim.MU_DECOY, sim.MU_VACUUM])
    (folder / "config.json").write_text(json.dumps(dict(config, protocol=protocol, data_origin="SIMULATED")))


def cohort(root, seed, counts, windows, rounds, workers):
    """Independent dataset of all three protocols. Finished protocols are reused.

    ``counts`` gives, per split, the number of honest sessions and of sessions per attack.
    Matched photon-number splitting occurs in the test split only and beyond 14.1 km. It would
    otherwise teach a detector that long links are attacked.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "feature_schema.json").write_text(json.dumps(dict(names=list(sim.FEATURES))))
    for number, protocol in enumerate(PROTOCOLS):
        folder = root / protocol
        if folder.exists():
            continue
        jobs, rows, splits = [], [], {}
        for split, (honest, attacked) in counts.items():
            splits[split] = []
            for label, attack in enumerate(["none", *ATTACKS[protocol]]):
                if attack == "pns_matched" and split != "test":
                    continue
                for _ in range(attacked if label else honest):
                    index = len(jobs)
                    settings, draws = np.random.SeedSequence([seed, number, index]).spawn(2)
                    rng = np.random.default_rng(settings)
                    noise = draw_noise(rng)
                    if attack == "pns_matched":
                        noise["distance"] = float(rng.uniform(MATCHED_PNS_KM, 25))
                    where = draw_block(rng, attack, windows)
                    plan = block(attack, where["strength"], where["start"], where["duration"], windows)
                    jobs.append((protocol, plan, noise, draws, rounds))
                    splits[split].append(index)
                    rows.append(
                        dict(
                            label=label, group_id=f"{seed}-{number}-{index}", attack=attack, **where, **noise
                        )
                    )
        print(f"  simulating {root.name} {protocol}, {len(jobs)} sessions", flush=True)
        num, den = simulate_all(jobs, workers)
        partial = root / f".{protocol}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        write_dataset(
            partial, protocol, num, den, rows, splits, dict(seed=seed, rounds=rounds, windows=windows)
        )
        partial.rename(folder)
    return root


def load(root):
    return {p: load_runs(root, p) for p in PROTOCOLS}


def table(root, protocol):
    """Settings of every session: attack, strength, start, duration and channel."""
    return pd.read_csv(root / protocol / "runs.csv")
