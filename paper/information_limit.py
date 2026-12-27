"""Recall of a detector that knows everything about the attack (supplement, exploratory).

A likelihood-ratio test is told the channel, the attack family, its strength, its start and
its duration. The table averages its recall at 1% false alarms over the strengths and
durations of Study 2 and over three channel settings per protocol. This is an indication of
how much information the counts carry, not a bound for the full random mix of Study 2.

BB84 and E91 use closed-form outcome probabilities. BKM07, and the E91 correlations under
attack, come from large simulated samples. Takes a few minutes.

usage: python -m paper.information_limit [--out build/exploratory] [--samples 4000]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import qkd_pipeline as sim

from .common import ATTACKS, PROTOCOLS, ROOT

STRENGTHS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
WINDOWS = [1, 2, 5, 10, 25, 50]
ROUNDS = 2000
DISTANCES = (8, 15, 22)
VISIBILITIES = (0.9, 0.935, 0.97)
MISALIGNMENT = 0.03


def power(honest, attacked, n, samples, rng, alpha=0.01):
    """Recall of the likelihood-ratio test on n independent rounds."""
    keep = honest + attacked > 0
    honest, attacked = honest[keep] / honest.sum(), attacked[keep] / attacked.sum()
    weight = np.log(np.maximum(attacked, 1e-15) / np.maximum(honest, 1e-15))
    # The tiny random term breaks ties.
    score = lambda p: rng.multinomial(n, p, samples) @ weight + rng.random(samples) * 1e-9
    limit = np.quantile(score(honest), 1 - alpha)
    return (score(attacked) > limit).mean()


def bb84(distance, attack, s):
    """Probability of no click, click without key bit, correct bit, wrong bit; per intensity."""
    bob, dark = 0.045, 1.7e-6
    eta = 10 ** (-0.21 * distance / 10) * bob
    signal = 0.48
    poisson = lambda mu, n: math.exp(-mu) * mu**n / math.factorial(n)
    # Eve keeps one photon and forwards the rest; she passes the share that preserves the gain.
    forwarded = sum(poisson(signal, k) * (1 - (1 - bob) ** (k - 1)) for k in range(2, 15))
    share = min(1, (1 - math.exp(-signal * eta)) / forwarded)
    out = []
    for mu, weight in ((signal, 0.7), (0.05, 0.25), (0.0, 0.05)):
        n = np.arange(16)
        photons = np.array([poisson(mu, k) for k in n])
        click = 1 - (1 - eta) ** n
        after_split = 1 - (1 - bob) ** np.maximum(n - 1, 0)

        def outcome(yields, extra_error=0.0):
            real = (photons * yields).sum()
            background = (1 - real) * dark
            wrong = real * (MISALIGNMENT + extra_error * (1 - 2 * MISALIGNMENT)) + background / 2
            total = real + background
            return np.array([1 - total, total / 2, (total - wrong) / 2, wrong / 2]) * weight

        mix = lambda attacked: (1 - s) * outcome(click) + s * attacked
        if attack == "none":
            out.append(outcome(click))
        elif attack == "intercept_resend":
            out.append(mix(outcome(click, 0.25)))
        elif attack == "pns":
            out.append(mix(outcome(np.where(n >= 2, share * after_split, 0))))
        elif attack == "blocking":
            out.append(mix(outcome(0 * click)))
        elif attack == "loss_manipulation":
            raised = 1 - (1 - min(eta / max(1 - s, 1e-6), bob)) ** n
            out.append((1 - s) * outcome(raised) + s * outcome(0 * click))
        elif attack == "pns_matched":
            out.append(mix(outcome(np.where(n >= 2, np.minimum(click, after_split), click))))
    return np.concatenate(out)


def e91_correlations(attack, pairs=4_000_000):
    """Simulated correlation of all nine setting pairs at visibility 0.95 and full strength."""
    a, b, ra, rb = (
        np.asarray(x)
        for x in sim.run_e91(pairs, V=0.95, eve_mode=attack, eve_intensity=1.0, rng=np.random.default_rng(6))
    )
    keep = (ra != 0) & (rb != 0)
    return np.array(
        [(ra * rb)[keep & (a == x) & (b == y)].mean() for x in np.unique(a) for y in np.unique(b)]
    )


def e91(visibility, attack, s, attacked):
    r = 1 / math.sqrt(2)
    c = visibility * np.array([-r, 0, r, -1, -r, 0, -r, -1, -r])
    if attack == "extra_depolarisation":
        c = c * (1 - s * min(0.35, 0.5 * s))
    elif attack != "none":
        c = (1 - s) * c + s * attacked[attack] * visibility / 0.95
    pairs = 0.8**2
    return np.concatenate([[1 - pairs], pairs * (1 + c) / 18, pairs * (1 - c) / 18])


def bkm07(distance, attack, pairs=3_000_000, repeats=3):
    """Honest outcome probabilities, and a quadratic in the strength fitted at 0, 0.5 and 1."""
    receiver = dict(
        optical_model="two_way",
        eta_bob_detector=0.2,
        eta_alice_detector=0.2,
        bob_dark=1.7e-6,
        alice_dark=1.7e-6,
    )

    def outcome(s, seed):
        counts = np.zeros(20)
        for i in range(repeats):
            r = sim.simulate_bkm07_batch(
                pairs,
                distance,
                attack if s else "none",
                s * (0.25 if attack == "asymmetric_attack" else 1),
                s,
                rng=np.random.default_rng(seed + i),
                detector=receiver,
                e_detector=MISALIGNMENT,
            )
            kinds = ["CTRL_Z", "CTRL_X", "SIFT_KEY", "SIFT_MONITOR"]
            kind = np.select([r["round_type"] == k for k in kinds], range(4))
            sent, bob, returned = r["bit_A"], r["bit_B"], r["bit_A_final"]
            sift = 5 + 8 * (kind == 3) + 4 * (sent != bob) + 2 * (sent != returned)
            cell = np.where(kind < 2, 1 + 2 * kind + (sent != returned), sift)
            counts += np.bincount(np.where(r["survived"], cell, 0), minlength=20)
        return counts / counts.sum()

    honest, half, full = outcome(0, 1), outcome(0.5, 101), outcome(1, 201)
    square = 2 * (full + honest - 2 * half)
    linear = full - honest - square
    return honest, lambda s: np.maximum(honest + linear * s + square * s * s, 0)


def recall(protocol, attack, samples, rng, correlations=None):
    values = []
    for setting in VISIBILITIES if protocol == "e91" else DISTANCES:
        if protocol == "bb84":
            honest, attacked = bb84(setting, "none", 0), lambda s: bb84(setting, attack, s)
        elif protocol == "e91":
            honest = e91(setting, "none", 0, None)
            attacked = lambda s: e91(setting, attack, s, correlations)
        else:
            honest, attacked = bkm07(setting, attack)
        values += [power(honest, attacked(s), ROUNDS * w, samples, rng) for s in STRENGTHS for w in WINDOWS]
    return np.mean(values)


def table(samples=4000):
    rows = []
    for p in PROTOCOLS:
        rng = np.random.default_rng(0)
        names = ("intercept_resend", "ancilla")
        correlations = {a: e91_correlations(a) for a in names} if p == "e91" else None
        for attack in ATTACKS[p]:
            rows.append(dict(protocol=p, attack=attack, recall=recall(p, attack, samples, rng, correlations)))
        rows.append(
            dict(protocol=p, attack="all", recall=np.mean([r["recall"] for r in rows if r["protocol"] == p]))
        )
        print(f"{p}: {100 * rows[-1]['recall']:.1f}% of attacked sessions", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "exploratory")
    parser.add_argument("--samples", type=int, default=4000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.samples).to_csv(args.out / "information_limit.csv", index=False)


if __name__ == "__main__":
    main()
