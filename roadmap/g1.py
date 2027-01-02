"""G1: the game between a monitor and an attacker when the monitor comes from another protocol.

The defender picks one alarm rule per session, at random if that helps, and may flag at most a
fixed share of honest sessions. The attacker knows the rules and their probabilities, but not
which one is drawn, and picks family, strength and duration. The attacker gets

    probability that the session is accepted * Eve's information per raw key bit

and the defender wants to keep this small. The question is how much worse the defender does with
a monitor that was built on another protocol. This is the cost of transfer.

Only measure-and-resend attacks count, because they exist in all three protocols and have one
common measure: the information that Eve's outcomes give about a raw key bit, without channel
noise. Photon splitting on BB84 is an additional table. The payoff is a PROXY. It contains no
key length and no general attack, so nothing here is a statement about security.

Each of the E1 datasets gives its own monitors and gets its own new sessions. The mixtures are found
on one half of the new sessions and judged on the other half, and then the other way round.
"""

from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from paper.error_model import predicted_threshold, study2
from qkd_physics.evidence import column

from . import e1, monitors, o1, o3, sessions
from .common import PROTOCOLS, holm, paired_t, parallel, threshold, write_table

SEED = 2027080100
NOTE = "PROXY payoff, simulated data, not a security result"
ALPHAS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
BUDGETS = (0.01, 0.05)
STRENGTHS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
SHARES = (0.1, 0.25, 0.5, 1.0)
MODELS = ("qber", "scan", "one_class_svm")
RESEND = dict(
    bb84=("intercept_resend",), bkm07=("symmetric_attack", "asymmetric_attack"), e91=("intercept_resend",)
)
ATTACK_SETS = {"measure and resend": ("bb84", "bkm07", "e91"), "with photon splitting": ("bb84",)}
CHUNK = 200


def information(protocol, family, strength, share, distance=None):
    """Mean information of Eve about a raw key bit, in bits, without channel noise.

    BB84: her basis is right half of the time. BKM07: she knows the bit if she measured in the key
    basis on at least one leg. E91: she picks one of four angles, and an angle next to the key
    angle gives a part of the bit.
    """
    if family == "pns":
        return float(o3.information(family, strength, share, distance).mean())
    if protocol == "bb84":
        return 0.5 * strength * share
    if protocol == "bkm07":
        forward = 0.25 * strength if family == "asymmetric_attack" else strength
        return share * (1 - (1 - 0.5 * forward) * (1 - 0.5 * strength))
    right = (1 + np.cos(np.pi / 4)) / 2
    partly = 1 + right * np.log2(right) + (1 - right) * np.log2(1 - right)
    return strength * share * (1 + 2 * partly) / 4


def solve(payoff, far, budget):
    """Best mixture of alarm rules (rows) against every attack (columns), at most ``budget`` false alarms.

    Returns the value, both mixtures and the gap between the defender's and the attacker's bound.
    """
    payoff, far = np.asarray(payoff, float), np.asarray(far, float)
    m, n = payoff.shape
    result = linprog(
        np.r_[np.zeros(m), 1],
        A_ub=np.vstack([np.column_stack([payoff.T, -np.ones(n)]), np.r_[far, 0]]),
        b_ub=np.r_[np.zeros(n), budget],
        A_eq=[np.r_[np.ones(m), 0]],
        b_eq=[1],
        bounds=[(0, 1)] * m + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    dual = np.maximum(-result.ineqlin.marginals, 0)
    attacker, price = dual[:n] / dual[:n].sum(), dual[n]
    bound = (payoff @ attacker + price * far).min() - price * budget
    return result.x[-1], result.x[:-1], attacker, abs(result.x[-1] - bound)


def solver_check():
    """Games with known values."""
    alarm = [[1, 1], [0, 0]]
    games = {
        "matching pennies, free alarms": ([[1, -1], [-1, 1]], [0, 0], 1.0, 0.0),
        "two by two, mixed, free alarms": ([[3, 0], [1, 2]], [0, 0], 1.0, 1.5),
        # Always or never flag: a share B is flagged, the best attack keeps 1 - B.
        "never or always flag": (alarm, [0, 1], 0.05, 0.95),
        # A perfect rule with 10% false alarms, allowed 1%: it is used one time in ten.
        "perfect rule, too many alarms": ([[1, 0.5], [0, 0]], [0, 0.1], 0.01, 0.9),
    }
    rows = []
    for name, (payoff, far, budget, exact) in games.items():
        value, _, _, gap = solve(payoff, far, budget)
        rows.append(dict(game=name, exact_value=exact, found_value=value, gap=gap))
    return rows


def slim(view):
    """What is needed to score new sessions, without the sessions themselves."""
    d = view.data
    empty = dict.fromkeys(("obs", "errors", "delivery", "error_scan", "delivery_scan", "qber", "valid", "head"))
    return replace(view, data=replace(d, num=d.num[:1], den=d.den[:1], splits={}), **empty)


def freeze(job):
    """Train the monitors of one E1 dataset and store all alarm rules for every target."""
    root, path, rounds = job
    views = {p: monitors.static_view(d) for p, d in sessions.load(root).items()}
    fitted = {}
    for p, view in views.items():
        honest = view.scan_features[view.ids("train", honest=True)]
        svm = make_pipeline(StandardScaler(), OneClassSVM(nu=0.05, gamma="scale")).fit(honest)
        fitted[p] = dict(scan=monitors.fit_head(view.scan_features, view), one_class_svm=svm)
    limit = lambda value, a: np.inf if (t := threshold(value, a)) is None else t
    settings, rules = study2(rounds), {}
    calibration = {
        (source, target): scores(fitted[source], v.qber, v.scan_features, v.valid, v.ids("cal_B", honest=True))
        for source in PROTOCOLS
        for target, v in views.items()
    }
    for target in PROTOCOLS:
        out = []
        for a in ALPHAS:
            tau = predicted_threshold(*settings[target], a)
            out.append(dict(source="formula", model="qber", procedure="formula", alpha=a, threshold=tau))
            for source in PROTOCOLS:
                for model in MODELS:
                    keys = dict(source=source, model=model, alpha=a)
                    own = limit(calibration[source, source][model], a)
                    if source == target:
                        out.append(dict(keys, procedure="own monitor", threshold=own))
                        continue
                    new = limit(calibration[source, target][model], a)
                    out.append(dict(keys, procedure="source threshold", threshold=own))
                    out.append(dict(keys, procedure="threshold reset", threshold=new))
        rules[target] = pd.DataFrame(out)
    joblib.dump(dict(views={p: slim(v) for p, v in views.items()}, fitted=fitted, rules=rules), path)


def scores(fitted, qber, x, valid, rows=slice(None)):
    """Scores of the three monitors. A session without any comparison is flagged."""
    x, valid = np.nan_to_num(x[rows]), valid[rows]
    out = dict(
        qber=qber[rows],
        scan=monitors.score(fitted["scan"], x),
        one_class_svm=-fitted["one_class_svm"].decision_function(x),
    )
    return {k: np.where(valid, v, np.inf) for k, v in out.items()}


def alarm_rates(job):
    """Share of flagged sessions under every rule, in both halves, and Eve's information."""
    path, seed, target, number, attack, count, windows, rounds = job
    frozen = joblib.load(path)
    family, strength, share = attack
    duration = max(1, round(share * windows))
    plans, distance = [], []
    sequence = np.random.SeedSequence([SEED, seed, PROTOCOLS.index(target), number])
    for settings, draws, place in (s.spawn(3) for s in sequence.spawn(count)):
        noise = sessions.draw_noise(np.random.default_rng(settings))
        start = int(np.random.default_rng(place).integers(windows - duration + 1))
        plan = sessions.block(family, strength, start, duration, windows)
        plans.append((target, plan, noise, draws, rounds))
        distance.append(noise["distance"])
    num, den = sessions.simulate_all(plans, 1)
    view = frozen["views"][target]
    x = o1.scan_input(view, num, den)
    k, n = column(replace(view.data, num=num, den=den), "qber_key")
    valid, qber = n.sum(1) > 0, k.sum(1) / n.sum(1).clip(1)
    table = {s: scores(frozen["fitted"][s], qber, x, valid) for s in PROTOCOLS}
    flagged = []
    for rule in frozen["rules"][target].itertuples():
        value = qber if rule.source == "formula" else table[rule.source][rule.model]
        flagged.append(np.where(valid, value, np.inf) > rule.threshold)
    flagged = np.array(flagged)
    known = 0.0
    if strength:
        known = information(target, family, strength, duration / windows, np.array(distance))
    # Even and odd sessions are the two halves.
    return np.stack([flagged[:, ::2].mean(1), flagged[:, 1::2].mean(1)]), known


def rule_sets(rules):
    """The choices of the defender: one monitor with any threshold, or all three together."""
    for (source, procedure), g in rules.groupby(["source", "procedure"]):
        for model, h in g.groupby("model"):
            yield source, procedure, model, h.index.to_numpy()
        if source != "formula":
            yield source, procedure, "all three", g.index.to_numpy()


def play(rows, detected, far, known, budget):
    """Solve on one half, judge on the other half, and average both directions."""
    # Two more choices: never flag and always flag. They keep every budget possible.
    full = lambda d: np.vstack([d[rows], np.zeros(d.shape[1]), np.ones(d.shape[1])])
    alarms = lambda f: np.r_[f[rows], 0, 1]
    out = []
    for a, b in ((0, 1), (1, 0)):
        payoff, test = (1 - full(detected[a])) * known, (1 - full(detected[b])) * known
        value, defender, attacker, gap = solve(payoff, alarms(far[a]), budget)
        allowed = alarms(far[a]) <= budget + 1e-12
        out.append(
            dict(
                value=defender @ test @ attacker,
                worst_attack_value=(defender @ test).max(),
                search_value=value,
                best_single_rule=payoff[allowed].max(1).min(),
                far=defender @ alarms(far[b]),
                never_flag=defender[-2],
                always_flag=defender[-1],
                gap=gap,
                attack=int(attacker.argmax()),
                attack_probability=attacker.max(),
            )
        )
    best = out[0].pop("attack"), out[1].pop("attack")
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}, best[0]


def cost(results):
    """Value with a moved monitor minus the value with the target's own monitor, paired by dataset."""
    keys = ["attack_set", "budget", "target", "model"]
    own = results[results.procedure == "own monitor"].set_index([*keys, "dataset"]).value.sort_index()
    rows = []
    moved = results[results.procedure != "own monitor"]
    for key, g in moved.groupby([*keys, "source", "procedure"]):
        base = own.loc[key[:4]].reindex(g.dataset).to_numpy()
        row = dict(zip([*keys, "source", "procedure"], key), datasets=len(g))
        row.update(value=g.value.mean(), own_value=base.mean(), no_monitor=g.no_monitor.mean())
        mean, low, high, p = paired_t(g.value.to_numpy() - base)
        rows.append(dict(row, cost=mean, lo=low, hi=high, p=p))
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    # One family: all moved monitors against measure-and-resend attacks with 1% false alarms.
    family = (table.attack_set == "measure and resend") & (table.budget == BUDGETS[0]) & table.p.notna()
    if family.any():
        table.loc[family, "p_holm"] = holm(table.p[family])
    return table


def run(run):
    write_table(run, "G1", "solver_check", solver_check())
    roots = e1.datasets(run)
    _, windows, rounds = e1.shape(run)
    folder = run.folder("g1")
    paths = {s: folder / f"monitors_{s}.joblib" for s in roots}
    parallel(freeze, [(roots[s], paths[s], windows * rounds) for s in roots], run.workers)

    strengths, shares = run.size((STRENGTHS, SHARES), ((0.1, 0.3, 1.0), (0.5, 1.0)))
    honest, attacked = run.size((20, CHUNK), (2, 20))
    jobs, keys = [], []
    for seed in roots:
        for target in PROTOCOLS:
            families = RESEND[target] + (("pns",) if target == "bb84" else ())
            attacks = [(f, a, b) for f in families for a in strengths for b in shares]
            plan = [("none", 0.0, 1.0)] * honest + attacks
            for number, attack in enumerate(plan):
                count = run.size(CHUNK, 60) if attack[0] == "none" else attacked
                jobs.append((paths[seed], seed, target, number, attack, count, windows, rounds))
                keys.append((seed, target, *attack))
    print(f"  {sum(j[5] for j in jobs)} new sessions in {len(jobs)} groups", flush=True)
    found = dict(zip(keys, [None] * len(keys)))
    for key, value in zip(keys, parallel(alarm_rates, jobs, run.workers)):
        found[key] = [*(found[key] or []), value]

    results, detection = [], []
    for seed in roots:
        frozen = joblib.load(paths[seed])
        for target in PROTOCOLS:
            rules = frozen["rules"][target]
            here = {k[2:]: v for k, v in found.items() if k[:2] == (seed, target)}
            far = np.mean([v[0] for v in here.pop(("none", 0.0, 1.0))], axis=0)
            for (family, strength, share), v in here.items():
                rate = v[0][0].mean(0)
                extra = dict(family=family, strength=strength, share=share, information=v[0][1])
                block = rules.assign(dataset=seed, target=target, **extra, far=far.mean(0), detection=rate)
                detection.append(block)
            for name, targets in ATTACK_SETS.items():
                if target not in targets:
                    continue
                attacks = [a for a in here if a[0] != "pns" or name == "with photon splitting"]
                detected = np.stack([here[a][0][0] for a in attacks], axis=2)
                known = np.array([here[a][0][1] for a in attacks])
                for source, procedure, model, rows in rule_sets(rules):
                    for budget in BUDGETS:
                        row = dict(dataset=seed, attack_set=name, budget=budget, target=target)
                        row.update(source=source, procedure=procedure, model=model)
                        outcome, best = play(rows, detected, far, known, budget)
                        likely = "{} strength {} share {}".format(*attacks[best])
                        row.update(outcome, likeliest_attack=likely, no_monitor=known.max())
                        results.append(row)
    results = write_table(run, "G1", "PROXY_all_results", results, note=NOTE)
    write_table(run, "G1", "PROXY_cost_of_transfer", cost(results), note=NOTE)
    keys = ["attack_set", "budget", "target", "source", "procedure", "model"]
    columns = ["value", "worst_attack_value", "search_value", "best_single_rule", "far", "never_flag"]
    mean = results.groupby(keys, as_index=False)[[*columns, "always_flag", "gap", "no_monitor"]].mean()
    write_table(run, "G1", "PROXY_means", mean, note=NOTE)
    keys = ["target", "source", "model", "procedure", "alpha", "family", "strength", "share"]
    table = pd.concat(detection).groupby(keys, as_index=False)
    write_table(run, "G1", "detection", table[["information", "far", "detection"]].mean())
