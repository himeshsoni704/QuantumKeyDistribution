"""O1: which monitors detect attacks that were absent from training?

One attack family is left out of the training data at a time. New sessions add attacks that
grow, that switch on and off, and that combine two families. A last table checks that the
number of comparisons alone does not give an attack away.
"""

import numpy as np
import pandas as pd

from qkd_physics.loss_pilot import classifier

from . import e1, monitors, sessions
from .common import ATTACKS, PROTOCOLS, alarm_row, auc, parallel, threshold, write_table

SEED = 2027060100
ALPHA = 0.01
SCHEDULES = ("gradual", "intermittent", "combined")
PAIRS = dict(
    bb84=("intercept_resend", "blocking"),
    bkm07=("symmetric_attack", "asymmetric_attack"),
    e91=("intercept_resend", "extra_depolarisation"),
)


def schedule(kind, family, strength, windows, pair):
    """Attack plan of one session."""
    if kind == "gradual":
        return [(family, strength * (t + 1) / windows) for t in range(windows)]
    if kind == "intermittent":
        return [(family, strength if t % 4 == 0 else 0.0) for t in range(windows)]
    return [(pair[t >= windows // 2], strength) for t in range(windows)]


def simulate_new(protocol, count, windows, rounds, workers):
    jobs, rows = [], []
    code = PROTOCOLS.index(protocol)
    cases = [(kind, a) for kind in SCHEDULES[:2] for a in monitors.POOLED[protocol]]
    for kind, family in [*cases, ("combined", "+".join(PAIRS[protocol]))]:
        for strength in (0.05, 0.1, 0.2, 0.4):
            for _ in range(count):
                settings, draws = np.random.SeedSequence([SEED, code, len(jobs)]).spawn(2)
                noise = sessions.draw_noise(np.random.default_rng(settings))
                plan = schedule(kind, family, strength, windows, PAIRS[protocol])
                jobs.append((protocol, plan, noise, draws, rounds))
                rows.append(dict(schedule=kind, family=family, strength=strength))
    num, den = sessions.simulate_all(jobs, workers)
    return num, den, pd.DataFrame(rows)


def scan_input(view, num, den):
    """Scan features of new sessions relative to the reference of an existing view."""
    from dataclasses import replace

    from qkd_physics.loss_pilot import signature
    from qkd_physics.observation_law import measurements
    from qkd_physics.session_scan import scan

    zeros = np.zeros(len(num), int)
    obs = measurements(
        replace(view.data, num=num, den=den, labels=zeros, groups=zeros.astype(str), splits={})
    )
    x, _ = signature(obs, view.base)
    j = obs.error_cols
    parts = [
        x[:, [0, 1, 2, 4, 5, 6]],
        scan(obs.k[..., :j], obs.n[..., :j]),
        scan(obs.k[..., j:], obs.n[..., j:]),
    ]
    return np.column_stack(parts)


def evaluate(job):
    seed, root, folder = job
    data = sessions.load(root)
    known, held, fresh, leak = [], [], [], []
    for protocol, d in data.items():
        view = monitors.static_view(d)
        x, head = view.scan_features, view.head
        cal, test = view.ids("cal_B", honest=True), d.splits["test"]
        names = ATTACKS[protocol]
        details = sessions.table(root, protocol).iloc[test]
        with np.load(folder / f"new_{protocol}.npz") as z:
            new = scan_input(view, z["num"], z["den"])
        plan = pd.read_csv(folder / f"new_{protocol}.csv")
        score = classifier(x[head], d.binary[head]).decision_function
        scorers = {"all families": score, "honest sessions only": lambda v: v[:, 6:8].max(1)}
        for family in monitors.POOLED[protocol]:
            rest = head[d.labels[head] != names.index(family) + 1]
            scorers[f"without {family}"] = classifier(x[rest], d.binary[rest]).decision_function
        for training, function in scorers.items():
            value = np.where(view.valid, function(x), np.inf)
            tau = threshold(value[cal], ALPHA)
            if tau is None:
                continue
            alarm = value[test] > tau
            keys = dict(dataset=seed, protocol=protocol, training=training)
            known.append(alarm_row(alarm, d.labels[test], names, monitors.POOLED[protocol], **keys))
            attacked = details.assign(alarm=alarm)[details.label > 0]
            for (family, strength, duration), g in attacked.groupby(["attack", "strength", "duration"]):
                extra = dict(family=family, strength=strength, duration=duration)
                held.append(dict(keys, **extra, sessions=len(g), alarms=int(g.alarm.sum())))
            plan["alarm"] = function(new) > tau
            for (kind, family, strength), g in plan.groupby(["schedule", "family", "strength"]):
                extra = dict(schedule=kind, family=family, strength=strength)
                fresh.append(dict(keys, **extra, sessions=len(g), recall=g.alarm.mean()))
        # Numbers of comparisons only, without any error rate.
        counts = np.log1p(view.obs.n.sum(1))
        fit = classifier(counts[head], d.binary[head]).decision_function(counts[test])
        for i, family in enumerate(names, 1):
            pair = np.isin(d.labels[test], [0, i])
            area = auc(d.labels[test][pair] > 0, fit[pair])
            leak.append(dict(dataset=seed, protocol=protocol, family=family, auc_from_counts=area))
    return known, held, fresh, leak


def run(run):
    roots = e1.datasets(run)
    _, windows, rounds = e1.shape(run)
    folder = run.folder("o1")
    for protocol in PROTOCOLS:
        if not (folder / f"new_{protocol}.npz").exists():
            num, den, plan = simulate_new(protocol, run.size(100, 4), windows, rounds, run.workers)
            plan.to_csv(folder / f"new_{protocol}.csv", index=False)
            np.savez_compressed(folder / f"new_{protocol}.npz", num=num, den=den)
    parts = parallel(evaluate, [(s, r, folder) for s, r in roots.items()], run.workers)
    known, held, fresh, leak = ([r for part in parts for r in part[i]] for i in range(4))
    write_table(run, "O1", "left_out_families", known)
    keys = ["protocol", "training", "family", "strength", "duration"]
    counts = pd.DataFrame(held).groupby(keys, as_index=False)[["sessions", "alarms"]].sum()
    write_table(run, "O1", "by_strength_and_duration", counts.assign(recall=counts.alarms / counts.sessions))
    keys = ["protocol", "training", "schedule", "family", "strength"]
    write_table(run, "O1", "new_schedules", pd.DataFrame(fresh).groupby(keys, as_index=False).recall.mean())
    write_table(run, "O1", "counts_only", leak)
