"""H2: can a threshold keep its false-alarm rate when the honest link changes slowly?

Each sequence has a calibration part and a monitored part. During the monitored part the link
drifts, alone in one setting or in both. In half of the sequences an attack also grows slowly.

Methods and what they assume:
  fixed      the monitored sessions are exchangeable with the calibration sessions
  rolling    neighbouring sessions are nearly exchangeable. All past scores are used
  accepted   as rolling, but sessions that raised an alarm are left out
  adaptive   nothing about the drift. The long-run alarm rate is controlled, not the rate at
             any time (adaptive conformal inference, Gibbs and Candes 2021). It uses the
             truth "this session was honest" after each session, which an operator lacks
  oracle     knows the current honest settings and uses the error formula (QBER rule only)
"""

import numpy as np
import pandas as pd

from paper.error_model import bb84_qber, bkm07_qber, e91_qber, predicted_threshold
from qkd_physics.evidence import column
from qkd_physics.observation_law import measurements
from qkd_physics.session_scan import scan
from qkd_transfer.data import Runs

import qkd_pipeline as sim

from . import sessions
from .common import PROTOCOLS, parallel, threshold, write_table

SEED = 2027040100
ALPHA = 0.05
GAMMA = 0.01
WINDOW = 200
DRIFTS = ("none", "error", "loss", "both")
ATTACK = dict(bb84="intercept_resend", bkm07="symmetric_attack", e91="intercept_resend")
LARGEST_ATTACK = 0.4


def channel(protocol, drift, progress):
    """Honest settings after a share ``progress`` of the drift."""
    error = progress if drift in ("error", "both") else 0.0
    loss = progress if drift in ("loss", "both") else 0.0
    noise = dict(error=0.02 + 0.02 * error, visibility=0.96 - 0.05 * error, distance=10 + 10 * loss)
    noise["efficiency"] = 0.8 - 0.2 * loss
    return noise


def oracle(protocol, noise, n):
    q = dict(
        bb84=bb84_qber(noise["distance"], noise["error"]),
        bkm07=bkm07_qber(noise["error"]),
        e91=e91_qber(noise["visibility"]),
    )[protocol]
    return predicted_threshold(np.array([q]), max(int(n), 1), ALPHA)


def sequence(job):
    """Scores of one sequence of sessions."""
    protocol, drift, attacked, number, calibration, length, windows, rounds = job
    code = [PROTOCOLS.index(protocol), DRIFTS.index(drift), int(attacked), number]
    seeds = np.random.SeedSequence([SEED, *code]).spawn(calibration + length)
    num, den, truth, limits = [], [], [], []
    for i, seed in enumerate(seeds):
        progress = max(0.0, (i - calibration) / length)
        rng = np.random.default_rng(seed)
        noise = channel(protocol, drift, progress)
        # Small natural variation between sessions.
        noise["error"] *= rng.uniform(0.9, 1.1)
        noise["visibility"] = 1 - (1 - noise["visibility"]) * rng.uniform(0.9, 1.1)
        # The attack starts halfway and grows linearly.
        strength = LARGEST_ATTACK * max(0.0, 2 * progress - 1) if attacked else 0.0
        a, b = sessions.simulate((protocol, [(ATTACK[protocol], strength)] * windows, noise, rng, rounds))
        num.append(a)
        den.append(b)
        truth.append(strength)
    config = dict(public_intensities=[sim.MU_SIGNAL, sim.MU_DECOY, sim.MU_VACUUM])
    ids = np.arange(len(num))
    d = Runs(
        *(protocol, np.stack(num), np.stack(den), np.zeros(len(num), int), ids.astype(str)),
        *(dict(test=ids), list(sim.FEATURES), dict(config=config)),
    )
    obs, (k, n) = measurements(d), column(d, "qber_key")
    j = obs.error_cols
    scores = dict(
        qber=k.sum(1) / n.sum(1).clip(1),
        scan=np.maximum(scan(obs.k[..., :j], obs.n[..., :j]), scan(obs.k[..., j:], obs.n[..., j:])),
    )
    for i in ids:
        progress = max(0.0, (i - calibration) / length)
        limits.append(oracle(protocol, channel(protocol, drift, progress), n[i].sum()))
    return scores, np.array(truth), np.array(limits)


def decide(scores, truth, calibration, method, limits=None):
    """Alarm (1), no alarm (0) or abstention (-1) for every monitored session."""
    past = list(scores[:calibration])
    level, out = ALPHA, []
    fixed = threshold(past, ALPHA)
    for i in range(calibration, len(scores)):
        value = scores[i]
        if method == "fixed":
            tau = fixed
        elif method == "oracle":
            tau = limits[i]
        elif method == "adaptive":
            if level >= 1:
                tau = -np.inf
            else:
                tau = threshold(past[-WINDOW:], level) if level > 0 else None
        else:
            tau = threshold(past[-WINDOW:], ALPHA)
        # Without a finite threshold the monitor cannot decide.
        alarm = -1 if tau is None else int(value > tau)
        out.append(alarm)
        if method == "adaptive":
            honest = truth[i] == 0
            # Feedback counts honest alarms only. An attack that passes looks honest.
            missed = alarm == 1 and honest
            level += GAMMA * (ALPHA - missed)
        if method != "accepted" or alarm != 1:
            past.append(value)
    return np.array(out)


def longest_run(alarms):
    best = now = 0
    for a in alarms:
        now = now + 1 if a == 1 else 0
        best = max(best, now)
    return best


def run(run):
    repeats, calibration, length = run.size(10, 2), run.size(300, 60), run.size(600, 60)
    windows, rounds = run.size((50, 2000), (10, 1000))
    shape = (calibration, length, windows, rounds)
    jobs = [
        (protocol, drift, attacked, number, *shape)
        for protocol in PROTOCOLS
        for drift in DRIFTS
        for attacked in (False, True)
        for number in range(repeats)
    ]
    print(f"  simulating {len(jobs)} sequences of {calibration + length} sessions", flush=True)
    results = parallel(sequence, jobs, run.workers)
    rows, curves = [], []
    for (protocol, drift, attacked, number, *_), (scores, truth, limits) in zip(jobs, results):
        for name, values in scores.items():
            methods = ["fixed", "rolling", "accepted", "adaptive"] + ["oracle"] * (name == "qber")
            for method in methods:
                alarm = decide(values, truth, calibration, method, limits)
                active = truth[calibration:] > 0
                honest, hit = alarm[~active], alarm[active]
                keys = dict(protocol=protocol, drift=drift, attack=attacked, score=name, method=method)
                keys["sequence"] = number
                row = dict(keys, honest_sessions=len(honest), far=(honest == 1).mean())
                row.update(longest_false_run=longest_run(honest), abstained=(alarm == -1).mean())
                row["recall"] = (hit == 1).mean() if len(hit) else np.nan
                found = np.flatnonzero(hit == 1)
                row["first_alarm_strength"] = truth[calibration:][active][found[0]] if len(found) else np.nan
                rows.append(row)
                if not attacked:
                    for part, block in enumerate(np.array_split(alarm, 10)):
                        curves.append(dict(keys, tenth=part + 1, far=(block == 1).mean()))
    write_table(run, "H2", "sequences", rows)
    keys = ["protocol", "drift", "attack", "score", "method"]
    values = ["far", "longest_false_run", "abstained", "recall", "first_alarm_strength"]
    frame = pd.DataFrame(rows)
    table = frame.groupby(keys, as_index=False)[values].mean()
    table["sd_far"] = frame.groupby(keys).far.std().to_numpy()
    write_table(run, "H2", "means", table)
    over_time = pd.DataFrame(curves).groupby([*keys, "tenth"], as_index=False).far.mean()
    write_table(run, "H2", "far_over_time", over_time)
