"""Compare simulated statistics with closed forms (supplement, "Simulator checks").

usage: python -m paper.simulator_checks [--rounds 4000000]
"""

import argparse
import math

import numpy as np
import pandas as pd

import qkd_pipeline as sim

from .error_model import bb84_qber, bkm07_qber, e91_qber

GAIN = 1 - (1 - 1.7e-6) * math.exp(-0.48 * 0.045 * 10 ** (-0.21))
# Probability that a round in which Bob reflects gives a detection at Alice, at 10 km.
RETURNED_BOTH_LEGS = 10 ** (-0.21 * 2) * 0.045**2
RETURNED_TWO_WAY = 0.98 * 10 ** (-0.21 * 2) * 0.045


def _rate(events):
    events = np.asarray(events, float)
    p = events.mean()
    return p, math.sqrt(max(p * (1 - p), 1 / len(events)) / len(events))


def checks(rounds=4_000_000):
    """Rows of simulated value, standard error, closed form and z score, at 10 km unless noted."""
    rng, rows = (lambda seed: np.random.default_rng(seed)), []

    def add(name, value, error, expected):
        rows.append(
            dict(quantity=name, simulated=value, se=error, expected=expected, z=(value - expected) / error)
        )

    r = sim.simulate_bb84_decoy(rounds, 10, "none", 0, rng=rng(1))
    add("BB84 signal gain", *_rate(r["click"][r["k"] == 0]), GAIN)
    # Intercept-resend adds an error of 1/4 to the attacked fraction.
    for f in (0.0, 0.5, 1.0):
        r = sim.simulate_bb84_decoy(rounds, 10, "intercept_resend" if f else "none", f, rng=rng(2))
        signal = r["sift"] & (r["k"] == 0)
        e = bb84_qber(10)
        name = "BB84 QBER" + (f", intercept-resend {f:.0%}" if f else "")
        add(name, *_rate((r["bit_A"] != r["bit_B"])[signal]), e + f / 4 * (1 - 2 * e))

    # Two independent flips make the key error. Returned photons follow the optical model,
    # with a reflection efficiency of 0.98 in two-way optics. Bob reflects half of the rounds,
    # so the rate per round is half the rate per reflected photon.
    two_way = dict(optical_model="two_way", eta_bob_detector=0.045, eta_alice_detector=0.045)
    for name, detector, returned in (
        ("efficiency on both legs (Study 1)", None, RETURNED_BOTH_LEGS),
        ("two-way optics (Study 2)", two_way, RETURNED_TWO_WAY),
    ):
        r = sim.simulate_bkm07_batch(rounds, 10, "none", 0.0, 0.0, rng=rng(4), detector=detector)
        back = r["survived"] & np.isin(r["round_type"], ["CTRL_Z", "CTRL_X"])
        # The key error does not depend on distance. Without fibre there are more key bits.
        r = sim.simulate_bkm07_batch(rounds, 0, "none", 0.0, 0.0, rng=rng(5), detector=detector)
        key = r["survived"] & (r["round_type"] == "SIFT_KEY")
        add(f"BKM07 rounds reflected and detected, {name}", *_rate(back), returned / 2)
        add(f"BKM07 key error, {name}", *_rate((r["bit_B"] != r["bit_A_final"])[key]), bkm07_qber())

    for v in (0.85, 0.95):
        a, b, ra, rb = (np.asarray(x) for x in sim.run_e91(rounds, V=v, rng=rng(6)))
        key = ((a == "a2") & (b == "b1")) | ((a == "a3") & (b == "b2"))
        add(f"E91 key error, V={v}", *_rate((ra == rb)[key]), float(e91_qber(v)))
        s = float(sim.window_chsh(a, b, ra, rb, 0, len(a)))
        # Four correlations of rounds/9 pairs each, with variance 1 - V^2/2.
        add(f"E91 |S|, V={v}", abs(s), math.sqrt(4 * (1 - v * v / 2) * 9 / rounds), 2 * math.sqrt(2) * v)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rounds", type=int, default=4_000_000)
    print(checks(parser.parse_args().rounds).to_string(index=False, float_format=lambda x: f"{x:.5g}"))


if __name__ == "__main__":
    main()
