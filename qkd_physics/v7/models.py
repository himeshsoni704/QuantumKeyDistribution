"""Small causal monitor. Full-session decision, with no reverse-time inputs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import NAMES, PAIR, PROTOCOLS
from qkd_pipeline import ALICE_ANGLES, BOB_ANGLES


class CausalBlock(nn.Module):
    def __init__(self, h, d):
        super().__init__()
        self.d = d
        self.conv = nn.Conv1d(h, h, 3, dilation=d)
        self.norm = nn.LayerNorm(h)

    def forward(self, x):
        y = self.conv(F.pad(x.transpose(1, 2), (2 * self.d, 0))).transpose(1, 2)
        return self.norm(x + F.gelu(y))


class Monitor(nn.Module):
    def __init__(self, kind, width=24):
        super().__init__()
        if kind not in ("mlp", "tcn"):
            raise ValueError(kind)
        self.project = nn.Linear(len(NAMES) * 3, width)
        self.film = nn.Embedding(3, width * 2)
        nn.init.zeros_(self.film.weight)
        self.blocks = (
            nn.Sequential(*(CausalBlock(width, d) for d in [1, 2, 4]))
            if kind == "tcn"
            else nn.Sequential(nn.Linear(width, width), nn.GELU())
        )
        self.classifier = nn.Linear(2 * width, 1)
        self.forecast = nn.Linear(width, len(NAMES))

    def encode(self, x, p):
        scale, bias = self.film(p).chunk(2, dim=-1)
        h = F.gelu(self.project(x) * (1 + scale[:, None]) + bias[:, None])
        return self.blocks(h)

    def forward(self, x, p):
        h = self.encode(x, p)
        pooled = torch.cat([h.mean(1), h.amax(1)], -1)
        return self.classifier(pooled).squeeze(-1), self.forecast(h[:, :-1])


def count_targets(x, support):
    q = x.copy()
    n = support.copy()
    for name in PAIR:
        j = NAMES.index(name)
        q[..., j] = (q[..., j] + 1) / 2
    # CHSH is derived, not a binomial observation. Avoid duplicate key and round-trip terms.
    for name in ["chsh_S", "roundtrip_observed"]:
        n[..., NAMES.index(name)] = 0
    return q[:, 1:], n[:, 1:]


def forecast_nll(logits, q, n):
    loss = F.binary_cross_entropy_with_logits(logits, q, reduction="none")
    return (loss * n).sum() / n.sum().clamp_min(1)


def consistency(logits, p, mu):
    """Soft working assumptions on conditional means of honest runs only."""
    rate = logits.sigmoid()

    def col(name):
        return rate[..., NAMES.index(name)]

    if p == "bb84":
        # Gain for a phase-randomised weak pulse with common efficiency/background.
        bg = col("gain_vacuum")
        eta = (
            -(
                torch.log1p(-col("gain_mu").clamp_max(0.999999))
                - torch.log1p(-bg.clamp_max(0.999999))
            )
            / mu[0]
        ).clamp(0, 1)
        pred = 1 - (1 - bg) * torch.exp(-mu[1] * eta)
        return (
            (col("gain_nu") - pred).square() + (col("qber_z") - col("qber_x")).square()
        ).mean()
    if p == "bkm07":
        return (
            (col("qber_zc") - col("qber_xc")).square()
            + (col("ret_monitor") - col("qber_key")).square()
        ).mean()
    if p != "e91":
        raise ValueError(p)
    cos = rate.new_tensor(
        [
            np.cos(np.deg2rad(2 * (a - b)))
            for a in ALICE_ANGLES.values()
            for b in BOB_ANGLES.values()
        ]
    )
    corr = 2 * rate[..., [NAMES.index(name) for name in PAIR]] - 1
    v = (-(corr * cos).sum(-1) / cos.square().sum()).clamp(0, 1)
    return (corr + v[..., None] * cos).square().mean() + (
        col("qber_key") - (1 - v) / 2
    ).square().mean()


def tensor(a, device):
    return torch.as_tensor(a, device=device)


def train(
    kind, z, code, y, seed, cfg, init=None, mode="full", aux=None, opportunity=None
):
    device = cfg["device"]
    torch.manual_seed(seed)
    net = Monitor(kind).to(device)
    if init is not None:
        net.load_state_dict(init)
    if mode not in ("adapter", "full", "head"):
        raise ValueError(mode)
    for name, param in net.named_parameters():
        param.requires_grad_(
            mode == "full"
            or name.startswith("classifier.")
            or (mode == "adapter" and name.startswith("film."))
        )
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=cfg["lr"]
    )
    rng = np.random.default_rng(seed)
    x, p, label = [tensor(a, device) for a in (z, code, y.astype("float32"))]
    # Each training protocol and each binary class receives the same total weight.
    weights = np.zeros(len(y), dtype="float32")
    for ip in np.unique(code):
        for k in [0, 1]:
            mask = (code == ip) & (y == k)
            if not mask.any():
                raise ValueError("Missing class in training")
            weights[mask] = len(y) / (2 * len(np.unique(code)) * mask.sum())
    weights = tensor(weights, device)
    if opportunity is not None:
        # Only lost, untested raw candidates from honest training runs. No secret-key estimate.
        cost = np.where(y == 0, opportunity, 0).astype("float32")
        cost = tensor(cost / max(cost.mean(), 1e-6), device)
    if aux is not None:
        q, n, protocol, mu, penalty = aux
        q, n = tensor(q, device), tensor(n, device)
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(y))
        for offset in range(0, len(y), cfg["batch"]):
            ids = order[offset : offset + cfg["batch"]]
            logits, next_logits = net(x[ids], p[ids])
            loss = F.binary_cross_entropy_with_logits(
                logits, label[ids], weight=weights[ids]
            )
            if opportunity is not None:
                loss = (
                    loss
                    + cfg["opportunity_weight"] * (cost[ids] * logits.sigmoid()).mean()
                )
            if aux is not None:
                ok = y[ids] == 0
                if ok.any():
                    forecast = next_logits[tensor(ok, device)]
                    loss = loss + cfg["aux_weight"] * forecast_nll(
                        forecast, q[ids[ok]], n[ids[ok]]
                    )
                    if penalty:
                        loss = loss + cfg["physics_weight"] * consistency(
                            forecast, protocol, mu
                        )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, z, p):
    device = next(net.parameters()).device
    rows = [
        net(tensor(z[i : i + 256], device), tensor(p[i : i + 256], device))
        for i in range(0, len(p), 256)
    ]
    return (
        torch.cat([r[0] for r in rows]).sigmoid().cpu().numpy(),
        torch.cat([r[1] for r in rows]).cpu(),
    )


def summary(z):
    return np.column_stack([z.mean(1), z.std(1), z.min(1), z.max(1)])


def cusum(z):
    # One-sided statistic on observed key-error residuals. Session maximum is calibrated.
    x = np.where(z[..., len(NAMES)] > 0, z[..., 0] - 0.5, 0)
    prefix = np.cumsum(x, axis=1)
    return (prefix - np.minimum.accumulate(np.minimum(0, prefix), axis=1)).max(1)


def physical_score(z):
    resid = z[..., : len(NAMES)]
    valid = z[..., len(NAMES) : 2 * len(NAMES)]
    return ((resid**2).sum(-1) / valid.sum(-1).clip(1)).mean(1)


def ecdf(reference, v):
    return np.searchsorted(np.sort(reference), v, side="right") / (len(reference) + 1)
