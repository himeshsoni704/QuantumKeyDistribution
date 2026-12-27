"""Closed-form false-alarm rate of a transferred QBER threshold (equations 1 to 5).

An honest target session with settings theta compares n key bits, of which
K ~ Bin(n, Q(theta)) are wrong. A threshold tau taken from another protocol flags it
when K > n * tau. The rate is averaged over the honest settings. Nothing is fitted.
"""

import numpy as np
from scipy.stats import binom

# Fibre link of the simulator (qkd_pipeline.GYS and MU_SIGNAL).
MU, NU = 0.48, 0.05
ATTENUATION_DB_KM = 0.21
BOB_EFFICIENCY = 0.045
BACKGROUND = 1.7e-6
MISALIGNMENT = 0.033


def bb84_qber(distance, error=MISALIGNMENT, mu=MU):
    """Equation (1): decoy-state signal QBER at a distance in km."""
    transmittance = 10 ** (-ATTENUATION_DB_KM * np.asarray(distance) / 10)
    signal = 1 - np.exp(-transmittance * BOB_EFFICIENCY * mu)
    return (0.5 * BACKGROUND + error * signal) / (BACKGROUND + signal)


def bkm07_qber(error=MISALIGNMENT):
    """Equation (2): the key bit is wrong when exactly one of two steps flips it."""
    return 2 * error * (1 - error)


def e91_qber(visibility):
    """Equation (3): Werner state measured with aligned settings."""
    return (1 - np.asarray(visibility)) / 2


def far(q, n, tau):
    """Equation (5), averaged over an equally weighted grid of honest settings."""
    n = np.asarray(n)
    largest_accepted = np.floor(np.round(n * tau, 9))
    return float(np.mean(binom.sf(largest_accepted, n, q)))


def predicted_threshold(q, n, alpha):
    """Threshold that gives a false-alarm rate of alpha on its own protocol."""
    low, high = 0.0, 0.5
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if far(q, n, middle) > alpha else (low, middle)
    return high


def _grid(points):
    return (np.arange(points) + 0.5) / points


def study1(n=2000):
    """(QBER grid, key bits) of honest Study 1 sessions. Within-session drift is ignored."""
    u = _grid(4000)
    return dict(
        bb84=(bb84_qber(100 * u), n),
        bkm07=(np.full(len(u), bkm07_qber()), n),
        e91=(e91_qber(0.85 + 0.14 * u), n),
    )


def study2(rounds=100_000):
    """The same for Study 2, where rounds are fixed and n is the expected key length."""
    u = _grid(200)
    error, distance = (a.ravel() for a in np.meshgrid(0.01 + 0.04 * u, 5 + 20 * u))
    transmittance = 10 ** (-ATTENUATION_DB_KM * distance / 10)
    # Signal pulses (0.70) with matching bases (0.5) that give a click.
    bb84_bits = rounds * 0.70 * 0.5 * (1 - np.exp(-BOB_EFFICIENCY * transmittance * MU))
    # Usable Z rounds (0.25) detected on both legs with receiver efficiency 0.2.
    bkm07_bits = rounds * 0.25 * (transmittance * 0.2) * 0.95 * (transmittance * 0.2)
    # Both photons detected (0.8 squared) and one of two key pairs out of nine.
    e91_bits = round(rounds * 0.64 * 2 / 9)
    return dict(
        bb84=(bb84_qber(distance, error), bb84_bits.round()),
        bkm07=(bkm07_qber(error), bkm07_bits.round()),
        e91=(e91_qber(0.88 + 0.11 * _grid(4000)), e91_bits),
    )
