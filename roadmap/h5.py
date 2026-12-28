"""H5: what does a monitor cost in key?

The key length follows the finite-key bound for two decoy states of Lim, Curty, Walenta, Xu and
Zbinden, Phys. Rev. A 89, 022307 (2014), arXiv:1311.7129. The first basis makes the key and the
second one tests it. A share of the key basis is disclosed to the monitor and lost to the key.

A block needs 10^8 pulses or more, so the counts are drawn from their exact distribution
under the simulator's model instead of pulse by pulse. A test compares both.
"""

import numpy as np
import pandas as pd

import qkd_pipeline as sim

from .common import parallel, threshold, write_table

SEED = 2027050100
MU = np.array([sim.MU_SIGNAL, sim.MU_DECOY, sim.MU_VACUUM])
P = np.array(sim.DECOY_PROBS)
EPS_SECRECY, EPS_CORRECT, F_EC = 1e-9, 1e-15, 1.16
PULSES = (10**5, 10**8, 10**9, 10**10)
DISCLOSED = (0.05, 0.10, 0.20)
STRENGTHS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)
ALPHAS = (0.01, 0.05)


def h2(x):
    x = np.clip(x, 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def key_length(n, m_key, n_test, m_test, leak=None):
    """Secret bits from detections ``n`` and errors per intensity, in the order of ``MU``.

    Arrays are sessions by intensities. The Hoeffding terms use the natural logarithm. The
    default leakage is 1.16 times the entropy of the error rate, as in the publication.
    """
    n, n_test, m_test = (np.asarray(x, float) for x in (n, n_test, m_test))
    beta = np.log(21 / EPS_SECRECY)
    tau = lambda j: (P * np.exp(-MU) * MU**j).sum()
    weight = np.exp(MU) / P

    def bounds(x):
        delta = np.sqrt(x.sum(-1, keepdims=True) / 2 * beta)
        return weight * np.maximum(x - delta, 0), weight * (x + delta)

    def photons(x):
        """Lower bounds on detections from empty and from single-photon pulses."""
        low, high = bounds(x)
        empty = tau(0) * np.maximum(MU[1] * low[:, 2] - MU[2] * high[:, 1], 0) / (MU[1] - MU[2])
        slope = (MU[1] ** 2 - MU[2] ** 2) / MU[0] ** 2
        single = low[:, 1] - high[:, 2] - slope * (high[:, 0] - empty / tau(0))
        single *= tau(1) * MU[0] / (MU[0] * (MU[1] - MU[2]) - MU[1] ** 2 + MU[2] ** 2)
        return empty, np.maximum(single, 0)

    s0, s1 = photons(n)
    _, t1 = photons(n_test)
    low, high = bounds(m_test)
    wrong = tau(1) * np.maximum(high[:, 1] - low[:, 2], 0) / (MU[1] - MU[2])
    usable = (s1 > 0) & (t1 > 0)
    c, d = np.where(usable, t1, 1), np.where(usable, s1, 1)
    b = np.clip(wrong / c, 1e-12, 0.5)
    spread = (c + d) * (1 - b) * b / (c * d * np.log(2))
    inside = (c + d) / (c * d * (1 - b) * b) * 21**2 / EPS_SECRECY**2
    phase = np.minimum(b + np.sqrt(spread * np.log2(np.maximum(inside, 1))), 0.5)
    total = n.sum(-1)
    if leak is None:
        leak = F_EC * total * h2(np.asarray(m_key) / np.maximum(total, 1))
    length = s0 + s1 * (1 - h2(phase)) - leak
    length -= 6 * np.log2(21 / EPS_SECRECY) + np.log2(2 / EPS_CORRECT)
    return np.where(usable, np.maximum(np.floor(length), 0), 0)


def block(rng, pulses, distance, error, strength):
    """Detections and errors by basis and intensity. Intercept-resend acts on a share of pulses."""
    background = sim.GYS["Y0"]
    eta = sim.channel_model(distance)["eta"]
    signal = 1 - np.exp(-eta[:, None] * MU)
    click = signal + background - signal * background
    # Half of the intercepted pulses are measured in the wrong basis and become random.
    wrong = error + strength * 0.25 * (1 - 2 * error)
    rate = (signal * wrong[:, None] + (1 - signal) * background * 0.5) / click
    detected = rng.binomial(pulses, P * 0.25 * click, size=(2, len(distance), 3))
    return detected, rng.binomial(detected, rate)


def cell(job):
    index, pulses, strength, disclosed, count, calibration = job
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
    rows = []

    def attempt(size, strength):
        distance, error = rng.uniform(5, 25, size), rng.uniform(0.01, 0.05, size)
        (n, n_test), (m, m_test) = block(rng, pulses, distance, error, strength)
        shown = rng.binomial(n, disclosed)
        # Errors among the disclosed bits: a random sample of the key basis.
        wrong = rng.hypergeometric(m, n - m, shown)
        rate = wrong.sum(1) / shown.sum(1).clip(1)
        with_monitor = key_length(n - shown, (m - wrong).sum(1), n_test, m_test)
        without = key_length(n, m.sum(1), n_test, m_test)
        return rate, with_monitor, without

    reference = attempt(calibration, 0.0)[0]
    rate, with_monitor, without = attempt(count, strength)
    keys = dict(pulses=pulses, disclosed=disclosed, strength=strength, attempts=count)
    # The standard rule: abort when the bound gives no key. No bit is disclosed for a monitor.
    base = dict(keys, rule="no monitor", alpha=np.nan, alarm_rate=0.0, key_per_attempt=without.mean())
    rows.append(dict(base, share_with_key=(without > 0).mean()))
    for alpha in ALPHAS:
        tau = threshold(reference, alpha)
        kept = np.where(rate > tau, 0, with_monitor)
        row = dict(keys, rule="QBER monitor", alpha=alpha, alarm_rate=(rate > tau).mean())
        rows.append(dict(row, key_per_attempt=kept.mean(), share_with_key=(kept > 0).mean()))
    row = dict(keys, rule="disclosure only", alpha=np.nan, alarm_rate=0.0)
    rows.append(dict(row, key_per_attempt=with_monitor.mean(), share_with_key=(with_monitor > 0).mean()))
    return rows


def run(run):
    count, calibration = run.size((4000, 2000), (200, 200))
    grid = [(n, s, d) for n in PULSES for s in STRENGTHS for d in DISCLOSED]
    jobs = [(i, *g, count, calibration) for i, g in enumerate(grid)]
    frame = pd.DataFrame([r for part in parallel(cell, jobs, run.workers) for r in part])
    base = frame[frame.rule == "no monitor"].set_index(["pulses", "disclosed", "strength"]).key_per_attempt
    reference = base.reindex(pd.MultiIndex.from_frame(frame[["pulses", "disclosed", "strength"]])).to_numpy()
    frame["key_relative_to_no_monitor"] = frame.key_per_attempt / np.where(reference > 0, reference, np.nan)
    write_table(run, "H5", "key_per_attempt", frame)
