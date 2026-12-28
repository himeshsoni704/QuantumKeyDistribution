"""O3: how much can an attacker learn while a fixed monitor stays silent? BB84 only.

The scan monitor is trained and calibrated on the first E1 dataset and then frozen. The
attacker chooses family, strength and duration. The result is the best response to this one
monitor. It is not an equilibrium.

The reward is the expected share of the sifted signal bits that Eve knows. An intercepted bit counts
one half: she measures in the right basis half of the time and otherwise learns nothing. A
split multi-photon pulse counts one, because she measures the stored photon after the bases
are announced. Privacy amplification is not included, so this is no statement about the key.
"""

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binom

import qkd_pipeline as sim

from . import e1, monitors, o1, sessions
from .common import binomial_interval, parallel, threshold, write_table

SEED = 2027070100
ALPHA = 0.01
FAMILIES = ("intercept_resend", "pns", "pns_matched")
STRENGTHS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
SHARES = (0.02, 0.1, 0.2, 0.5, 1.0)
BUDGETS = (0.02, 0.05, 0.1, 0.2, 0.5)


def information(family, strength, share, distance):
    """Expected share of the sifted signal bits known to Eve, for attacks on ``share`` of the session."""
    distance = np.atleast_1d(distance)
    if family == "intercept_resend":
        return np.full(len(distance), 0.5 * strength * share)
    mu, n = sim.MU_SIGNAL, np.arange(15)
    weight = np.exp(-mu) * mu**n / np.cumprod(np.r_[1, n[1:]])
    out = []
    for km in distance:
        channel, eta_bob = sim.channel_model(km), sim.GYS["eta_bob"]
        honest = 1 - (1 - channel["eta"]) ** n
        stored = 1 - (1 - eta_bob) ** np.maximum(n - 1, 0)
        if family == "pns":
            split = weight * (n >= 2) * sim.make_pns_strategy(km, mu)["t_fwd"] * stored
            attacked = split.sum()
        else:
            split = weight * (n >= 2) * np.minimum(honest, stored)
            attacked = split.sum() + (weight * (n < 2) * honest).sum()
        active = strength * share
        total = active * attacked + (1 - active) * (weight * honest).sum() + channel["Y0"]
        out.append(active * split.sum() / total)
    return np.array(out)


def detection(job):
    """Alarm rate of the frozen monitor for one attack, and Eve's information."""
    frozen, family, strength, share, count, windows, rounds, seed = job
    monitor = joblib.load(frozen)
    duration = max(1, round(share * windows))
    jobs, distances = [], []
    for settings, draws, place in (s.spawn(3) for s in np.random.SeedSequence([SEED, seed]).spawn(count)):
        rng = np.random.default_rng(settings)
        noise = sessions.draw_noise(rng)
        # Matched splitting is possible only on longer links. All families use the same range.
        noise["distance"] = float(rng.uniform(sessions.MATCHED_PNS_KM, 25))
        start = int(np.random.default_rng(place).integers(windows - duration + 1))
        plan = sessions.block(family, strength, start, duration, windows)
        jobs.append(("bb84", plan, noise, draws, rounds))
        distances.append(noise["distance"])
    num, den = sessions.simulate_all(jobs, 1)
    score = monitor["head"].decision_function(o1.scan_input(monitor["view"], num, den))
    alarms = int((score > monitor["threshold"]).sum())
    low, high = binomial_interval(alarms, count)
    row = dict(family=family, strength=strength, share=duration / windows, sessions=count, alarms=alarms)
    known = information(family, strength, duration / windows, np.array(distances)).mean()
    return dict(row, detection=alarms / count, lo=low, hi=high, information=known)


def search(evaluate, budget, rng, rounds, size, keep=0.25):
    """Cross-entropy search over strength and share in (0, 1] on a log scale.

    ``evaluate`` maps a list of (strength, share) to (information, detection) pairs. Attacks
    above the detection budget are penalised in proportion to the excess.
    """
    mean, spread = np.array([-1.0, -0.5]), np.array([0.7, 0.5])
    history = []
    for _ in range(rounds):
        points = 10 ** np.minimum(mean + spread * rng.normal(size=(size, 2)), 0)
        values = np.array(evaluate([tuple(p) for p in points]))
        reward = values[:, 0] - 10 * np.maximum(values[:, 1] - budget, 0)
        best = np.argsort(-reward)[: max(2, int(keep * size))]
        mean = np.log10(points[best]).mean(0)
        spread = np.log10(points[best]).std(0) + 0.03
        history += [(*p, *v) for p, v in zip(points, values)]
    allowed = [h for h in history if h[3] <= budget]
    return max(allowed, key=lambda h: h[2]) if allowed else (0.0, 0.0, 0.0, 0.0)


def known_answer(budget=0.2, bits=2000, error=0.03):
    """A problem with an exact solution: intercept-resend against one binomial QBER test.

    Only the product of strength and share matters there. The largest allowed product follows
    from bisection, and the search has to find the same reward.
    """
    tau = binom.isf(ALPHA, bits, error)
    power = lambda x: binom.sf(tau, bits, error + 0.25 * x * (1 - 2 * error))
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if power(middle) <= budget else (low, middle)
    problem = lambda points: [(0.5 * s * d, power(s * d)) for s, d in points]
    found = search(problem, budget, np.random.default_rng(0), 25, 60)
    return dict(problem="binomial test", exact_information=0.5 * low, found_information=found[2])


def run(run):
    _, windows, rounds = e1.shape(run)
    roots = e1.datasets(run)
    folder = run.folder("o3")
    frozen = folder / "frozen_monitor.joblib"
    if not frozen.exists():
        view = monitors.static_view(sessions.load(next(iter(roots.values())))["bb84"])
        head = monitors.fit_head(view.scan_features, view)
        tau = threshold(head.decision_function(view.scan_features)[view.ids("cal_B", honest=True)], ALPHA)
        # Trial runs have too few sessions for 1%.
        if tau is None:
            raise ValueError("too few honest sessions to calibrate the monitor")
        joblib.dump(dict(view=view, head=head, threshold=tau), frozen)
    check = known_answer()
    check["relative_error"] = check["found_information"] / check["exact_information"] - 1
    write_table(run, "O3", "optimiser_check", [check])
    count = run.size(400, 10)
    shape = (count, windows, rounds)
    families, strengths, shares = run.size(
        (FAMILIES, STRENGTHS, SHARES), (FAMILIES, STRENGTHS[3::4], SHARES[2::2])
    )
    jobs = [(frozen, "none", 0.0, 1.0, *shape, 0)]
    jobs += [(frozen, f, s, d, *shape, 0) for f in families for s in strengths for d in shares]
    rng = np.random.default_rng(SEED)
    for _ in range(run.size(40, 3)):
        jobs.append(
            (frozen, str(rng.choice(families)), float(rng.uniform()), float(rng.uniform()), *shape, 0)
        )
    kinds = ["zero attack"] + ["grid"] * (len(jobs) - 1 - run.size(40, 3)) + ["random"] * run.size(40, 3)
    grid = pd.DataFrame(parallel(detection, jobs, run.workers)).assign(attacker=kinds)
    write_table(run, "O3", "grid", grid)
    rows = []
    # The information of matched splitting is not limited by detection, so it needs no search.
    for family in ("intercept_resend", "pns"):
        for budget in run.size(BUDGETS, BUDGETS[-1:]):

            def problem(points):
                batch = [(frozen, family, s, d, *shape, 1) for s, d in points]
                return [(r["information"], r["detection"]) for r in parallel(detection, batch, run.workers)]

            strength, share, known, seen = search(
                *(problem, budget, np.random.default_rng([SEED, 1]), *run.size((6, 16), (1, 4)))
            )
            row = dict(family=family, budget=budget, strength=strength, share=share)
            row.update(information=known, detection_in_search=seen)
            # The search selects lucky draws. New sessions give an unbiased detection rate.
            if strength:
                fresh = detection(
                    (frozen, family, strength, share, *run.size((2000,), (10,)), windows, rounds, 2)
                )
                row.update(detection=fresh["detection"], lo=fresh["lo"], hi=fresh["hi"])
            allowed = grid[(grid.family == family) & (grid.attacker == "grid") & (grid.detection <= budget)]
            row["best_grid_information"] = allowed.information.max() if len(allowed) else 0.0
            rows.append(row)
    write_table(run, "O3", "best_response", rows)
