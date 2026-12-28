"""L3: a small game between a monitor and an attacker, with a PROXY payoff.

This is not a security result. A full game needs a payoff that joins Eve's information with a
key account that holds against every attack. That does not exist here. The module solves a
matrix game exactly, checks the solver on games with known values, and applies it to a proxy:

  payoff to the attacker = information per bit of an accepted session (from O3)
                           + price * false-alarm rate

The defender mixes over thresholds and the attacker over the attacks of the O3 grid. The
price of a false alarm is a free parameter, so the table shows how the answer depends on it.
"""

import joblib
import numpy as np
from scipy.optimize import linprog

from . import e1, o1, o3, sessions
from .common import parallel, threshold, write_table

NOTE = "PROXY payoff, not a security result"
TARGETS = (0.01, 0.02, 0.05, 0.1, 0.2)
PRICES = (0.0, 0.01, 0.05, 0.1, 0.5, 1.0)


def solve(payoff):
    """Value and optimal mixtures of a zero-sum game. Rows minimise, columns maximise."""
    payoff = np.asarray(payoff, float)
    m, n = payoff.shape

    def side(matrix, size):
        # Minimise v such that every pure answer of the opponent gives at most v.
        result = linprog(
            np.r_[np.zeros(size), 1],
            A_ub=np.column_stack([matrix, -np.ones(len(matrix))]),
            b_ub=np.zeros(len(matrix)),
            A_eq=[np.r_[np.ones(size), 0]],
            b_eq=[1],
            bounds=[(0, 1)] * size + [(None, None)],
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.x[:-1], result.x[-1]

    defender, value = side(payoff.T, m)
    attacker, negative = side(-payoff, n)
    return value, defender, attacker, abs(value + negative)


def solver_check():
    games = {
        "matching pennies": ([[1, -1], [-1, 1]], 0.0),
        "rock paper scissors": ([[0, 1, -1], [-1, 0, 1], [1, -1, 0]], 0.0),
        "two by two, mixed": ([[3, 0], [1, 2]], 1.5),
    }
    rows = []
    for name, (matrix, exact) in games.items():
        value, *_, gap = solve(matrix)
        rows.append(dict(game=name, exact_value=exact, found_value=value, duality_gap=gap))
    return rows


def alarm_rates(job):
    """Detection probability of one attack at every threshold."""
    frozen, limits, family, strength, share, count, windows, rounds = job
    monitor = joblib.load(frozen)
    duration = max(1, round(share * windows))
    jobs = []
    for settings, draws in (s.spawn(2) for s in np.random.SeedSequence([o3.SEED, 3]).spawn(count)):
        rng = np.random.default_rng(settings)
        noise = sessions.draw_noise(rng)
        noise["distance"] = float(rng.uniform(sessions.MATCHED_PNS_KM, 25))
        start = int(rng.integers(windows - duration + 1))
        jobs.append(
            ("bb84", sessions.block(family, strength, start, duration, windows), noise, draws, rounds)
        )
    num, den = sessions.simulate_all(jobs, 1)
    score = monitor["head"].decision_function(o1.scan_input(monitor["view"], num, den))
    known = 0.0
    if strength:
        distance = np.array([j[2]["distance"] for j in jobs])
        known = o3.information(family, strength, duration / windows, distance).mean()
    return [(score > t).mean() for t in limits], known


def run(run):
    write_table(run, "L3", "solver_check", solver_check())
    _, windows, rounds = e1.shape(run)
    frozen = run.folder("o3") / "frozen_monitor.joblib"
    if not frozen.exists():
        raise FileNotFoundError("run O3 first, it trains the monitor")
    monitor = joblib.load(frozen)
    view = monitor["view"]
    honest = monitor["head"].decision_function(view.scan_features)[view.ids("cal_B", honest=True)]
    limits = [threshold(honest, a) for a in TARGETS]
    # Detectable families only. Matched splitting defeats every monitor and would decide the game.
    strengths, shares = run.size((o3.STRENGTHS, o3.SHARES), ((0.1, 1.0), (1.0,)))
    attacks = [("none", 0.0, 1.0)]
    attacks += [(f, s, d) for f in ("intercept_resend", "pns") for s in strengths for d in shares]
    jobs = [(frozen, limits, *a, run.size(400, 10), windows, rounds) for a in attacks]
    results = parallel(alarm_rates, jobs, run.workers)
    detected = np.array([r[0] for r in results]).T
    known = np.array([r[1] for r in results])
    false_alarm = detected[:, [0]]
    rows = []
    for price in PRICES:
        payoff = (1 - detected) * known + price * false_alarm
        value, defender, attacker, gap = solve(payoff)
        best = int(attacker.argmax())
        row = dict(price=price, proxy_value=value, duality_gap=gap)
        row.update({f"weight_threshold_{a}": w for a, w in zip(TARGETS, defender)})
        row["likeliest_attack"] = "{} strength {} share {}".format(*attacks[best])
        rows.append(dict(row, attack_probability=attacker[best]))
    write_table(run, "L3", "PROXY_game", rows, note=NOTE)
