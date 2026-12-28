"""L1: does the weight of a physics loss matter?

A recurrent model forecasts honest counts. A second head obeys the physical model, and a
penalty pulls the free forecast towards it. The weight of the penalty varies from zero to a
value that makes both almost equal. Raw observations and engineered features use the same
splits as a comparison.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from qkd_physics.loss_pilot import classifier, signature
from qkd_physics.observation_law import CountGRU, objective

from . import e1, monitors, sessions
from .common import ATTACKS, alarm_row, auc, holm, paired_t, parallel, threshold, write_table

WEIGHTS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
ALPHA = 0.01


class Forecast(nn.Module):
    """Free and physical forecasts of the next window. Each has its own recurrent network."""

    def __init__(self, obs, train):
        super().__init__()
        self.free = CountGRU(obs, train, False)
        self.physical = CountGRU(obs, train, True)

    def forward(self, k, n):
        return self.free(k, n), self.physical(k, n)


def fit(obs, train, val, weight, epochs, seed):
    """Forecast for all sessions. The model state with the best validation loss is used."""
    torch.manual_seed(seed)
    model = Forecast(obs, train)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.005)
    rng = np.random.default_rng(seed)
    j = obs.error_cols
    tensors = lambda ids: [torch.as_tensor(x[ids], dtype=torch.float32) for x in (obs.k, obs.n)]

    def terms(ids):
        k, n = tensors(ids)
        free, physical = model(k, n)
        parts = (slice(None, j), slice(j, None))
        data = lambda p: sum(objective(k[..., s], n[..., s], p[..., s]) for s in parts) / 2
        # Squared distance in units of the counting noise.
        distance = (n * (free - physical) ** 2 / (physical * (1 - physical))).mean()
        return data(free), data(physical), distance

    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        order = rng.permutation(train)
        for i in range(0, len(order), 32):
            optimiser.zero_grad()
            free, physical, distance = terms(order[i : i + 32])
            (free + physical + weight * distance).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimiser.step()
        with torch.no_grad():
            free, physical, distance = terms(val)
            value = float(free + physical + weight * distance)
        if value < best:
            best, wait = value, 0
            state = {name: x.detach().clone() for name, x in model.state_dict().items()}
        else:
            wait += 1
        if wait >= 10:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        blocks = [np.arange(i, min(i + 256, len(obs.n))) for i in range(0, len(obs.n), 256)]
        out = np.concatenate([model(*tensors(b))[0].numpy() for b in blocks])
        free, _, distance = terms(val)
    return out, float(free), float(distance)


def evaluate(job):
    seed, root, epochs, protocol, model_seeds = job
    d = sessions.load(root)[protocol]
    view = monitors.static_view(d)
    obs, head = view.obs, view.head
    # The forecast learns from the honest training sessions that the classifier does not use.
    honest = np.setdiff1d(view.ids("train", honest=True), head)
    val, cal, test = view.ids("val", honest=True), view.ids("cal_B", honest=True), d.splits["test"]
    rates = obs.k / np.maximum(obs.n, 1)
    inputs = [
        ("raw observations", np.nan, -1, rates.reshape(len(rates), -1), {}),
        ("engineered features", np.nan, -1, np.column_stack([view.errors, view.delivery]), {}),
    ]
    for weight in WEIGHTS:
        for s in model_seeds:
            forecast, loss, distance = fit(obs, honest, val, weight, epochs, s)
            x = signature(obs, forecast)[0][:, [0, 1, 2, 4, 5, 6]]
            info = dict(validation_loss=loss, distance_to_physics=distance)
            inputs.append(("physics loss", weight, s, x, info))
    rows = []
    for method, weight, s, x, info in inputs:
        score = np.where(view.valid, classifier(x[head], d.binary[head]).decision_function(x), np.inf)
        tau = threshold(score[cal], ALPHA)
        names, pooled = ATTACKS[protocol], monitors.POOLED[protocol]
        known = np.isin(d.labels[test], [0] + [names.index(a) + 1 for a in pooled])
        keys = dict(dataset=seed, protocol=protocol, method=method, weight=weight, model_seed=s, **info)
        keys["auc"] = auc(d.labels[test][known] > 0, score[test][known])
        rows.append(alarm_row(score[test] > tau, d.labels[test], names, pooled, **keys))
    return rows


def run(run):
    roots = e1.datasets(run)
    epochs, seeds = run.size(60, 2), run.size((0, 1, 2), (0,))
    jobs = [(s, r, epochs, p, seeds) for s, r in roots.items() for p in ("bb84", "bkm07", "e91")]
    rows = [r for part in parallel(evaluate, jobs, run.workers) for r in part]
    results = write_table(run, "L1", "all_results", rows)
    keys = ["protocol", "method", "weight"]
    per_dataset = results.groupby([*keys, "dataset"], as_index=False, dropna=False)[
        ["far", "recall", "auc"]
    ].mean()
    mean = per_dataset.groupby(keys, as_index=False, dropna=False)[["far", "recall", "auc"]].mean()
    write_table(run, "L1", "means", mean)
    changes = []
    swept = per_dataset[per_dataset.method == "physics loss"]
    for protocol, g in swept.groupby("protocol"):
        wide = g.pivot(index="dataset", columns="weight", values="recall")
        for weight in WEIGHTS[1:]:
            value, low, high, p = paired_t(wide[weight] - wide[0.0])
            changes.append(dict(protocol=protocol, weight=weight, recall_change=value, lo=low, hi=high, p=p))
    frame = pd.DataFrame(changes)
    good = frame.p.notna()
    frame.loc[good, "p_holm"] = holm(frame.p[good])
    write_table(run, "L1", "against_no_physics", frame)
