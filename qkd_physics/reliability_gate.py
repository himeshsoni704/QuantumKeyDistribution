"""Four small evidence experts for offline analysis of disclosed session counts."""

import numpy as np
import torch
from torch import nn

from .evidence import column, deviance
from .observation_law import measurements
from .session_scan import scan

EXPERTS = ("errors", "delivery", "consistency", "change")
MODES = ("gate", "equal", "support_only", *("without_" + e for e in EXPERTS))


def disagreement(o):
    """Within-window lack of fit. These are descriptive residuals, not p-values."""
    k, n = o.k, o.n
    rate = k / n.clip(1)
    if o.protocol == "bb84":
        mu, nu, _ = o.intensities
        pooled = k[..., :2].sum(-1) / n[..., :2].sum(-1).clip(1)
        bg = rate[..., 4]
        transmission = np.clip((1 - rate[..., 2]) / (1 - bg).clip(1e-8), 0, 1)
        weak = 1 - (1 - bg) * transmission ** (nu / mu)
        expected = np.stack([pooled, pooled, weak], -1)
        support = np.stack([n[..., 0], n[..., 1], n[..., 3]], -1)
        support[..., :2] *= (n[..., :2].min(-1) > 0)[..., None]
        support[..., 2] *= (n[..., 2:].min(-1) > 0) & (bg < 1)
        observed = k[..., [0, 1, 3]]
    elif o.protocol == "bkm07":
        # Compare return to its monitor, and CTRL Z to CTRL X. Do not
        # assume that forward and return channels have identical losses.
        support = n[..., 1:5].copy()
        observed = k[..., 1:5]

        def pairs(x):
            return x.reshape(*x.shape[:-1], 2, 2)

        expected = (pairs(observed).sum(-1) / pairs(support).sum(-1).clip(1)).repeat(
            2, -1
        )
        support *= (pairs(support).min(-1) > 0).repeat(2, -1)
    else:
        # Signed correlation = 2 * equal-outcome frequency - 1.
        c = np.cos(
            np.deg2rad([2 * (a - b) for a in (0, 22.5, 45) for b in (22.5, 45, 67.5)])
        )
        support = n[..., :9].copy()
        observed = k[..., :9]
        denom = (support * c**2).sum(-1)
        v = ((support - 2 * observed) * c).sum(-1) / denom.clip(1e-8)
        expected = (1 - v.clip(0, 1)[..., None] * c) / 2
        support *= ((denom > 1e-8) & ((support > 0).sum(-1) > 1))[..., None]
    return deviance(np.where(support > 0, observed, 0), support, expected), support


def summary(r, n):
    valid = n > 0
    cells = valid.sum(-1)
    ok = cells > 0
    rms = np.sqrt((r * r).sum(-1) / cells.clip(1))
    mean = rms.sum(1) / ok.sum(1).clip(1)
    values = np.column_stack(
        [
            mean,
            rms.max(1),
            (rms * rms).sum(1) / ok.sum(1).clip(1),
            r.sum((1, 2)) / cells.sum(1).clip(1),
        ]
    )
    strength = np.column_stack([np.log1p(n.sum((1, 2))), ok.mean(1)])
    return values, strength


def prepare(d, seed):
    o = measurements(d)
    j = o.error_cols
    k, n = column(d, "qber_key")
    valid = (
        (n.sum(1) > 0) & (o.n[..., :j].sum((1, 2)) > 0) & (o.n[..., j:].sum((1, 2)) > 0)
    )

    def subset(s):
        ids = d.splits[s]
        return ids[valid[ids]]

    train = subset("train")
    if np.any(d.labels[train] < 0):
        raise ValueError("Unlabelled training session")
    honest = train[d.binary[train] == 0].copy()
    np.random.default_rng(seed).shuffle(honest)
    ref, remaining = np.array_split(honest, 2)
    head = np.r_[remaining, train[d.binary[train] == 1]]
    if not len(ref) or len(np.unique(d.binary[head])) < 2:
        raise ValueError("Insufficient training support")
    base = (o.k[ref].sum((0, 1)) + 0.5) / (o.n[ref].sum((0, 1)) + 1)
    r = deviance(o.k, o.n, base)
    errors = summary(r[..., :j], o.n[..., :j])
    delivery = summary(r[..., j:], o.n[..., j:])
    consistency = summary(*disagreement(o))

    def change(s):
        a, b = o.k[..., s], o.n[..., s]
        good = (b > 0).sum(1) > 1
        return scan(a, b), (b.sum(1) * good).sum(1)

    ce, ne = change(slice(0, j))
    cd, nd = change(slice(j, None))
    change_features = (
        np.column_stack([ce, cd, np.maximum(ce, cd), ce - cd]),
        np.column_stack([np.log1p(ne + nd), ((ne > 0).astype(float) + (nd > 0)) / 2]),
    )
    x, u = [
        np.stack(parts, 1).astype("float32")
        for parts in zip(errors, delivery, consistency, change_features)
    ]
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("Invalid evidence")
    return dict(
        d=d,
        x=x,
        u=u,
        mask=u[..., 1] > 0,
        ref=ref,
        base=base,
        train=head,
        val=subset("val"),
        valid=valid,
        qber=k.sum(1) / n.sum(1).clip(1),
    )


class Gate(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, 1))
                for _ in EXPERTS
            ]
        )
        self.router = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 4))

    def forward(self, x, u, mask):
        keep = mask.clone()
        if self.mode.startswith("without_"):
            idx = EXPERTS.index(self.mode[8:])
            keep[:, idx] = False
        u = torch.where(keep.unsqueeze(-1), u, 0.0)
        logw = self.router(u.flatten(1))
        if self.mode == "equal":
            logw = torch.zeros_like(logw)
        weights = logw.masked_fill(~keep, -1e9).softmax(-1) * keep
        if self.mode == "support_only":
            x = torch.zeros_like(x)
        logits = torch.cat([net(x[:, i]) for i, net in enumerate(self.experts)], 1)
        return (weights * logits).sum(1), weights


def bundle(prepared, sources, split):
    xs, us, ms, ys, ws = [], [], [], [], []
    for name in sources:
        p = prepared[name]
        ids = p[split]
        y = p["d"].binary[ids]
        if len(np.unique(y)) != 2:
            raise ValueError("Both classes required in each source split")
        xs.append(p["x"][ids])
        us.append(p["u"][ids])
        ms.append(p["mask"][ids])
        ys.append(y)
        ws.append(1 / np.bincount(y)[y])
    x, u, m, y, w = map(np.concatenate, (xs, us, ms, ys, ws))
    return x, u, m, torch.Tensor(y), torch.Tensor(w / w.mean())


def transform(x, u, mask, state):
    def apply(v, tag):
        z = (v - state[tag + "_mean"]) / state[tag + "_sd"]
        return torch.from_numpy(
            np.where(mask[..., None], z.clip(-10, 10), 0).astype("float32")
        )

    return apply(x, "x"), apply(u, "u"), torch.from_numpy(mask)


def fit(train, val, mode, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Gate(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    meta = dict(
        mode=mode, seed=seed, parameters=sum(p.numel() for p in net.parameters())
    )
    for a, tag in zip(train[:2], ("x", "u")):
        m = train[2][..., None]
        avg = (a * m).sum(0) / m.sum(0).clip(1)
        sd = np.sqrt((((a - avg) ** 2) * m).sum(0) / m.sum(0).clip(1))
        meta[tag + "_mean"] = avg
        meta[tag + "_sd"] = np.where(sd < 1e-5, 1, sd)
    tr, va = [transform(*s[:3], meta) for s in (train, val)]

    def loss(inputs, y, w):
        z, _ = net(*inputs)
        return (
            nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * w
        ).mean()

    best = np.inf
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train[0]))
        net.train()
        for i in range(0, len(order), 64):
            ix = order[i : i + 64]
            opt.zero_grad()
            loss([v[ix] for v in tr], train[3][ix], train[4][ix]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            value = float(loss(va, *val[3:]))
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation loss")
        if value < best - 1e-5:
            best = value
            meta.update(epoch=epoch, validation=value)
            state = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch - meta["epoch"] >= 10:
            break
    net.load_state_dict(state)
    return net, meta


@torch.no_grad()
def predict(net, meta, p):
    inputs = transform(p["x"], p["u"], p["mask"], meta)
    z, w = net(*inputs)
    return z.sigmoid().numpy(), w.numpy()
