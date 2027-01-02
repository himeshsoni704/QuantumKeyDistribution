"""B1: does the transfer result for BKM07 depend on how its key error is counted?

All earlier experiments compare Bob's bit with the qubit that Alice measures after its return.
That error is made on two legs. The original protocol takes the bit that Alice sent as the key and
checks the reflected (CTRL) rounds separately. B1 repeats the threshold transfer, the detectors on
shared inputs and the game G1 for BKM07 on new data with these error rates:

    returned       Bob's bit against Alice's returned bit, as in all earlier experiments
    sent           Bob's bit against the bit that Alice sent
    ctrl           Alice's sent against her returned bit in reflected rounds
    sent or ctrl   alarm if one of the last two is too high, as in the original protocol

BB84 and E91 have one key error and do not change. The plan is in
``docs/BKM07_DEFINITION_PLAN.md`` and the predictions are in ``configs/b1_predictions.csv``.
Both were committed before any B1 session existed. The results of E1 and G1 are not touched.
"""

import json
import shutil

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binom

import qkd_pipeline as sim
from paper.error_model import ATTENUATION_DB_KM, predicted_threshold, study2

from . import e1, g1, monitors, sessions
from .common import ALPHAS, PROTOCOLS, REPOSITORY, holm, paired_t, parallel, rate, threshold, write_table

SEEDS = tuple(range(2027120101, 2027120111))
TRIAL_SEEDS = (2027920001, 2027920002)
GAME_SEED = 2027120200
COLUMNS = dict(returned=("qber_key",), sent=("qber_zs",), ctrl=("qber_zc", "qber_xc"))
# Every rule flags a session if at least one of its error rates is above its threshold.
RULES = dict(returned=("returned",), sent=("sent",), ctrl=("ctrl",))
RULES["sent or ctrl"] = ("sent", "ctrl")
PRIMARY = ("returned", "sent")
DETECTORS = ("logistic", "boosting")
FAMILIES = ("symmetric_attack", "asymmetric_attack", "return_attack")
ATTACK_SETS = {"attacks of G1": FAMILIES[:2], "with attack on the return leg only": FAMILIES}
PREDICTIONS = REPOSITORY / "configs" / "b1_predictions.csv"


def honest_settings(rounds):
    """(error rate, compared bits) over the honest settings, per protocol or BKM07 definition."""
    study = study2(rounds)
    u = (np.arange(200) + 0.5) / 200
    # The same grid as in study2.
    error, distance = (a.ravel() for a in np.meshgrid(0.01 + 0.04 * u, 5 + 20 * u))
    fibre = 10 ** (-ATTENUATION_DB_KM * distance / 10)
    # Half of the rounds are reflected (0.98) and detected by Alice (0.2) after both legs.
    reflected = (rounds * 0.5 * fibre * 0.98 * fibre * 0.2).round()
    both_legs, bits = study["bkm07"]
    return dict(
        bb84=study["bb84"], e91=study["e91"],
        returned=(both_legs, bits), sent=(error, bits), ctrl=(both_legs, reflected),
    )  # fmt: skip


def predicted_far(settings, parts, taus):
    """False-alarm rate of a rule. Its parts are independent for given honest settings."""
    silent = 1.0
    for part, tau in zip(parts, taus):
        q, n = settings[part]
        silent = silent * binom.cdf(np.floor(np.round(np.asarray(n) * tau, 9)), n, q)
    return float(np.mean(1 - silent))


def rules_for(limit, alpha):
    """All moved and own rules at one target rate, as (source, target, definition, parts, thresholds).

    ``limit(name, alpha)`` is the threshold of a protocol or BKM07 definition on its own sessions.
    A rule with two parts on its own protocol gives each part half of the false alarms.
    """
    for definition, parts in RULES.items():
        for source in ("bb84", "e91"):
            yield source, "bkm07", definition, parts, [limit(source, alpha)] * len(parts)
        yield "bkm07", "bkm07", definition, parts, [limit(p, alpha / len(parts)) for p in parts]
        if len(parts) == 1:
            for target in ("bb84", "e91"):
                yield "bkm07", target, definition, (target,), [limit(definition, alpha)]


def predictions(rounds=e1.WINDOWS * e1.ROUNDS):
    """Predicted false-alarm rates from the formula alone."""
    settings = honest_settings(rounds)
    limit = lambda name, a: predicted_threshold(*settings[name], a)
    return pd.DataFrame(
        dict(alpha=a, source=s, target=t, definition=d, predicted_far=predicted_far(settings, parts, taus))
        for a in ALPHAS
        for s, t, d, parts, taus in rules_for(limit, a)
    )


def pooled(num, den, names, columns):
    """Wrong and compared bits per session and window, summed over columns."""
    ids = [names.index(c) for c in columns]
    return num[..., ids].sum(-1, dtype=float), den[..., ids].sum(-1, dtype=float)


def error_rates(protocol, num, den, names):
    """Session error rate for every definition. A session without comparisons gets infinity."""
    columns = COLUMNS if protocol == "bkm07" else {protocol: ("qber_key",)}
    out = {}
    for name, used in columns.items():
        k, n = (x.sum(1) for x in pooled(num, den, names, used))
        out[name] = np.where(n > 0, k / n.clip(1), np.inf)
    return out


def alarms(rates, parts, taus):
    return np.any([rates[p] > tau for p, tau in zip(parts, taus)], axis=0)


def own_limits(rates, alphas):
    """Thresholds from honest sessions. Infinity if there are too few sessions for the target rate."""
    values = {(name, a): threshold(v, a) for name, v in rates.items() for a in alphas}
    return {key: np.inf if tau is None else tau for key, tau in values.items()}


def session_rates(root, split):
    """Error rates and labels of one split, merged over the protocols."""
    rates, labels = {}, {}
    for p, d in sessions.load(root).items():
        ids = d.splits[split]
        rates.update(error_rates(p, d.num[ids], d.den[ids], list(d.names)))
        labels[p] = d.labels[ids]
    return rates, labels


def threshold_rows(job):
    """Observed and predicted false-alarm rates and recall of every rule in one dataset."""
    seed, root, rounds = job
    settings = honest_settings(rounds)
    calibration, _ = session_rates(root, "cal_B")
    test, labels = session_rates(root, "test")
    limits = own_limits(calibration, [a / parts for a in ALPHAS for parts in (1, 2)])
    rows = []
    for alpha in ALPHAS:
        for source, target, definition, parts, taus in rules_for(lambda n, a: limits[n, a], alpha):
            flagged, honest = alarms(test, parts, taus), labels[target] == 0
            row = dict(dataset=seed, alpha=alpha, source=source, target=target, definition=definition)
            row.update(thresholds=" ".join(f"{t:.6f}" for t in taus), predicted=predicted_far(settings, parts, taus))
            found = rate(flagged[honest])
            row.update(far=found["rate"], n_honest=found["n"])
            pooled_names = [i for i, a in enumerate(monitors.ATTACKS[target], 1) if a in monitors.POOLED[target]]
            row["recall"] = flagged[np.isin(labels[target], pooled_names)].mean()
            if target == "bkm07":
                row["mean_error"] = " ".join(f"{test[p][honest].mean():.4f}" for p in parts)
            rows.append(row)
    return rows


def equivalence(difference):
    """Two one-sided t tests against the margin of two points."""
    mean, low, high, _ = paired_t(difference)
    n, error = len(difference), np.std(difference, ddof=1) / np.sqrt(len(difference))
    p = 0.0 if abs(mean) < e1.MARGIN else 1.0
    if error > 0:
        p = max(
            stats.t.sf((mean + e1.MARGIN) / error, n - 1), stats.t.cdf((mean - e1.MARGIN) / error, n - 1)
        )
    return mean, low, high, p


def summary(table, rounds):
    """Mean rates, and the equivalence test of the prediction. Four comparisons are primary."""
    keys = ["alpha", "source", "target", "definition"]
    rows = []
    for key, g in table.groupby(keys, sort=False):
        mean, low, high, p = equivalence((g.far - g.predicted).to_numpy())
        main = key[0] == 0.01 and key[1] != "bkm07" and key[3] in PRIMARY
        row = dict(zip(keys, key), datasets=len(g), observed_far=g.far.mean(), predicted_far=g.predicted.mean())
        row.update(difference=mean, lo=low, hi=high, p_equivalence=p, primary=main, recall=g.recall.mean())
        rows.append(row)
    out = pd.DataFrame(rows).merge(
        predictions(rounds).rename(columns=dict(predicted_far="advance_far")), on=keys, how="left"
    )
    out["p_equivalence_holm"] = np.nan
    main = out.primary.to_numpy()
    if out.p_equivalence[main].notna().all():
        out.loc[main, "p_equivalence_holm"] = holm(out.p_equivalence[main])
    out["within_margin"] = (out.lo > -e1.MARGIN) & (out.hi < e1.MARGIN)
    return out


def definition_effect(table):
    """False alarms with the returned bit minus those with the sent bit, paired by dataset."""
    rows = []
    for (alpha, source), g in table[table.target == "bkm07"].groupby(["alpha", "source"]):
        wide = g.pivot(index="dataset", columns="definition", values="far")
        mean, low, high, p = paired_t((wide["returned"] - wide["sent"]).to_numpy())
        row = dict(alpha=alpha, source=source, returned=wide["returned"].mean(), sent=wide["sent"].mean())
        rows.append(dict(row, difference=mean, lo=low, hi=high, p=p))
    return pd.DataFrame(rows)


def swapped(root, folder, definition):
    """Copy of a dataset in which BKM07's key error is counted with another definition."""
    target = folder / definition
    if target.exists():
        return target
    partial = folder / f".{definition}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(root, partial)
    names = json.loads((root / "feature_schema.json").read_text())["names"]
    with np.load(root / "bkm07" / "arrays.npz") as z:
        num, den = z["num"], z["den"]
    k, n = pooled(num, den, names, COLUMNS[definition])
    j = names.index("qber_key")
    num[..., j], den[..., j] = k, n
    np.savez_compressed(partial / "bkm07" / "arrays.npz", num=num, den=den)
    partial.rename(target)
    return target


def detector_rows(job):
    """Detectors on shared inputs (the key error and its changes), for one definition."""
    seed, root, folder, definition, epochs = job
    data_root = swapped(root, folder, definition)
    data = sessions.load(data_root)
    rows = []
    for source in PROTOCOLS:
        for kind in DETECTORS:
            e1.fit_one((data_root, data_root, source, kind, "standard", 0, epochs, "cpu"))
            with np.load(data_root / f"{source}_{kind}_standard_0.npz") as z:
                score = {k: z[k] for k in z.files}
            calibration = {p: score[f"{p}_cal_B"] for p in PROTOCOLS}
            for target, d in data.items():
                if "bkm07" not in (source, target):
                    continue
                keys = dict(dataset=seed, definition=definition, model=kind, source=source)
                rows += e1.rows_for(
                    calibration, score[f"{target}_test"], d.labels[d.splits["test"]], target, **keys
                )
    return rows


def information(family, strength, share, key):
    """Eve's mean information about a raw key bit, in bits, without channel noise.

    She reads Bob's bit if she used the key basis on at least one leg, as in G1. The bit that Alice
    sent is known from the forward leg, or from the return leg if the forward leg was not touched.
    """
    forward = dict(symmetric_attack=1.0, asymmetric_attack=0.25, return_attack=0.0)[family] * strength
    if key == "bit of Bob":
        return share * (1 - (1 - 0.5 * forward) * (1 - 0.5 * strength))
    return share * (0.5 * forward + (1 - forward) * 0.5 * strength)


def game_rules(root, rounds):
    """All alarm rules of the game against BKM07 sessions, with any threshold of G1."""
    settings = honest_settings(rounds)
    limits = own_limits(session_rates(root, "cal_B")[0], [a / parts for a in g1.ALPHAS for parts in (1, 2)])
    law = lambda name, a: predicted_threshold(*settings[name], a)
    rows = []
    for alpha in g1.ALPHAS:
        for source, target, definition, parts, taus in rules_for(lambda n, a: limits[n, a], alpha):
            if target != "bkm07":
                continue
            rows.append(dict(definition=definition, source=source, alpha=alpha, parts=parts, taus=taus))
            if source == "bkm07":
                taus = [law(p, alpha / len(parts)) for p in parts]
                rows.append(dict(definition=definition, source="formula", alpha=alpha, parts=parts, taus=taus))
    return rows


def game_alarms(job):
    """Share of flagged new BKM07 sessions under every rule, in both halves."""
    rules, seed, number, (family, strength, share), count, windows, rounds = job
    duration = max(1, round(share * windows))
    plans = []
    for settings, draws, place in (
        s.spawn(3) for s in np.random.SeedSequence([GAME_SEED, seed, number]).spawn(count)
    ):
        start = int(np.random.default_rng(place).integers(windows - duration + 1))
        plan = sessions.block(family, strength, start, duration, windows)
        plans.append(("bkm07", plan, sessions.draw_noise(np.random.default_rng(settings)), draws, rounds))
    num, den = sessions.simulate_all(plans, 1)
    rates = error_rates("bkm07", num, den, list(sim.FEATURES))
    flagged = np.array([alarms(rates, r["parts"], r["taus"]) for r in rules])
    return np.stack([flagged[:, ::2].mean(1), flagged[:, 1::2].mean(1)])


def game(run, roots, windows, rounds):
    """The game G1 on BKM07 with the QBER rule, for every definition."""
    strengths, shares = run.size((g1.STRENGTHS, g1.SHARES), ((0.1, 1.0), (0.5, 1.0)))
    honest, attacked = run.size((20, g1.CHUNK), (2, 20))
    attacks = [(f, a, b) for f in FAMILIES for a in strengths for b in shares]
    plan = [("none", 0.0, 1.0)] * honest + attacks
    rules = {s: game_rules(root, windows * rounds) for s, root in roots.items()}
    jobs = [
        (rules[s], s, i, a, run.size(g1.CHUNK, 60) if a[0] == "none" else attacked, windows, rounds)
        for s in roots
        for i, a in enumerate(plan)
    ]
    print(f"  {sum(j[4] for j in jobs)} new sessions for the game", flush=True)
    found = iter(parallel(game_alarms, jobs, run.workers))
    rows = []
    for s in roots:
        values = [next(found) for _ in plan]
        far = np.mean(values[:honest], axis=0)
        detected = np.stack(values[honest:], axis=2)
        frame = pd.DataFrame(rules[s])
        for (definition, source), g in frame.groupby(["definition", "source"]):
            for name, families in ATTACK_SETS.items():
                use = [i for i, a in enumerate(attacks) if a[0] in families]
                for key in ("bit of Bob", "bit sent by Alice"):
                    known = np.array([information(*attacks[i], key) for i in use])
                    for budget in g1.BUDGETS:
                        outcome, best = g1.play(g.index.to_numpy(), detected[..., use], far, known, budget)
                        row = dict(dataset=s, attack_set=name, key=key, budget=budget, definition=definition)
                        row.update(source=source, **outcome, no_monitor=known.max())
                        rows.append(dict(row, likeliest_attack="{} strength {} share {}".format(*attacks[use[best]])))
    return pd.DataFrame(rows)


def game_means(table):
    """Mean value per rule, and the cost against the own threshold of the same definition."""
    keys = ["attack_set", "key", "budget", "definition"]
    own = table[table.source == "bkm07"].set_index([*keys, "dataset"]).value.sort_index()
    rows = []
    for key, g in table.groupby([*keys, "source"]):
        row = dict(zip([*keys, "source"], key), value=g.value.mean(), no_monitor=g.no_monitor.mean())
        row.update(far=g.far.mean(), never_flag=g.never_flag.mean())
        if key[-1] != "bkm07":
            mean, low, high, p = paired_t(g.value.to_numpy() - own.loc[key[:4]].reindex(g.dataset).to_numpy())
            row.update(cost=mean, lo=low, hi=high, p=p)
        rows.append(row)
    return pd.DataFrame(rows)


def run(run):
    _, windows, rounds = e1.shape(run)
    seeds, counts = run.size(SEEDS, TRIAL_SEEDS), run.size(e1.COUNTS, e1.TRIAL)
    folder = run.folder("b1_data")
    roots = {s: sessions.cohort(folder / str(s), s, counts, windows, rounds, run.workers) for s in seeds}
    total = windows * rounds

    parts = parallel(threshold_rows, [(s, r, total) for s, r in roots.items()], run.workers)
    table = write_table(run, "B1", "thresholds_by_dataset", [row for part in parts for row in part])
    write_table(run, "B1", "primary", summary(table, total))
    write_table(run, "B1", "returned_minus_sent", definition_effect(table))

    copies = {s: run.folder(f"b1_definitions/{s}") for s in seeds}
    jobs = [(s, roots[s], copies[s], d, run.size(100, 2)) for s in seeds for d in COLUMNS]
    found = pd.DataFrame([row for part in parallel(detector_rows, jobs, run.workers) for row in part])
    write_table(run, "B1", "detectors_by_dataset", found)
    keys = ["definition", "model", "source", "target", "procedure", "alpha"]
    write_table(run, "B1", "detectors", found.groupby(keys, as_index=False)[["far", "recall", "auc"]].mean())

    played = write_table(run, "B1", "PROXY_game_by_dataset", game(run, roots, windows, rounds), note=g1.NOTE)
    write_table(run, "B1", "PROXY_game", game_means(played), note=g1.NOTE)


if __name__ == "__main__":
    PREDICTIONS.write_text(predictions().to_csv(index=False, float_format="%.6f"))
