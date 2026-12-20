"""Conditional count models for disclosed QKD telemetry, independent of attack labels."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .evidence import column


@dataclass
class Counts:
    protocol: str
    names: list
    k: np.ndarray
    n: np.ndarray
    error_cols: int
    intensities: tuple = ()


def measurements(d, public=None):
    p = d.protocol
    intensities = ()
    if p == "bb84":
        settings = d.provenance["config"].get("public_intensities")
        if (
            settings is not None
            and public is not None
            and not np.allclose(settings, public)
        ):
            raise ValueError("Intensities contradict metadata")
        settings = settings if settings is not None else public
        if (
            settings is None
            or len(settings) != 3
            or not (settings[0] > settings[1] > 0 and settings[2] == 0)
        ):
            raise ValueError(
                "Supply verified --intensities MU NU 0 for this acquisition"
            )
        intensities = tuple(map(float, settings))
        names = ["qber_z", "qber_x", "gain_mu", "gain_nu", "gain_vacuum"]
    elif p == "bkm07":
        names = [
            "qber_zs",
            "qber_key",
            "ret_monitor",
            "qber_zc",
            "qber_xc",
            "detection_rate",
        ]
    elif p == "e91":
        names = [f"correlation_a{i}_b{j}" for i in (1, 2, 3) for j in (1, 2, 3)] + [
            "detection_rate"
        ]
    else:
        raise ValueError(p)
    k = []
    n = []
    for name in names:
        a, b = column(d, name)
        if name.startswith("correlation_"):
            # Saved sum of +/-1 products is N_same minus N_different.
            a = (b + a) / 2
        if (
            (a < 0).any()
            or (a > b).any()
            or not np.array_equal(a, a.round())
            or not np.array_equal(b, b.round())
        ):
            raise ValueError("Invalid count/parity: " + name)
        if b.sum() == 0:
            raise ValueError("Missing required observable: " + name)
        k.append(a)
        n.append(b)
    return Counts(
        p,
        names,
        np.stack(k, -1),
        np.stack(n, -1),
        2 if p == "bb84" else len(names) - 1,
        intensities,
    )


def xor(a, b):
    return a + b - 2 * a * b


def physical(z, protocol, mu, angles):
    v = z.sigmoid()
    if protocol == "bb84":
        error, eta, bg = v.unbind(-1)
        gain = 1 - (1 - bg[..., None]) * torch.exp(-eta[..., None] * mu)
        # Basis-symmetric effective signal-setting error conditional on sifting.
        return torch.cat([error[..., None].expand(*error.shape, 2), gain], -1)
    if protocol == "bkm07":
        forward, leg, prep, delivery = v.unbind(-1)
        back = xor(prep, leg)
        ctrl = xor(forward, leg)
        return torch.stack([forward, back, back, ctrl, ctrl, delivery], -1)
    visibility, delivery = v.unbind(-1)
    return torch.cat(
        [0.5 * (1 - visibility[..., None] * angles), delivery[..., None]], -1
    )


class CountGRU(nn.Module):
    def __init__(self, obs, train, constrained, width=16):
        super().__init__()
        self.protocol = obs.protocol
        self.constrained = constrained
        mean = (obs.k[train].sum((0, 1)) + 0.5) / (obs.n[train].sum((0, 1)) + 1)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("mu", torch.tensor(obs.intensities, dtype=torch.float32))
        angles = [
            np.cos(np.deg2rad(2 * (a - b)))
            for a in (0, 22.5, 45)
            for b in (22.5, 45, 67.5)
        ]
        self.register_buffer("angles", torch.tensor(angles, dtype=torch.float32))
        initial = mean
        if constrained:
            if obs.protocol == "bb84":
                initial = [
                    mean[:2].mean(),
                    -np.log1p(-mean[2]) / obs.intensities[0],
                    mean[-1],
                ]
            elif obs.protocol == "bkm07":
                initial = [mean[0], mean[1] / 2, mean[1] / 2, mean[-1]]
            else:
                initial = [1 - 2 * mean[3:4].mean(), mean[-1]]
        self.gru = nn.GRU(3 * len(mean), width, batch_first=True)
        self.head = nn.Linear(width, len(initial))
        nn.init.zeros_(self.head.weight)
        self.head.bias.data.copy_(
            torch.logit(
                torch.tensor(initial, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
            )
        )

    def forward(self, k, n):
        m = self.mean
        innovation = (k - n * m) / (n * m * (1 - m)).clamp_min(0.1).sqrt()
        x = torch.cat(
            [innovation.clamp(-6, 6), torch.log1p(n) / 10, (n > 0).float()], -1
        )
        lag = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
        z = self.head(self.gru(lag)[0])
        pred = (
            physical(z, self.protocol, self.mu, self.angles)
            if self.constrained
            else z.sigmoid()
        )
        return pred.clamp(1e-7, 1 - 1e-7)


def objective(k, n, p, balanced=True):
    """Binomial log loss minus saturated loss. Average error and delivery blocks separately."""
    q = k / n.clamp_min(1)
    dev = k * (q.clamp_min(1e-12).log() - p.log()) + (n - k) * (
        (1 - q).clamp_min(1e-12).log() - torch.log1p(-p)
    )
    return (
        dev.sum() / (n > 0).sum().clamp_min(1)
        if balanced
        else dev.sum() / n.sum().clamp_min(1)
    )


def fit(obs, tr, va, tied, epochs, device, seed):
    torch.manual_seed(seed)
    model = CountGRU(obs, tr, tied).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    rng = np.random.default_rng(seed)
    split = obs.error_cols

    def inputs(ids):
        return [
            torch.as_tensor(x[ids], dtype=torch.float32, device=device)
            for x in (obs.k, obs.n)
        ]

    def loss(ids):
        k, n = inputs(ids)
        p = model(k, n)
        return (
            sum(
                objective(k[..., s], n[..., s], p[..., s])
                for s in (slice(None, split), slice(split, None))
            )
            / 2
        )

    best = np.inf
    for epoch in range(epochs):
        order = rng.permutation(tr)
        for i in range(0, len(order), 32):
            opt.zero_grad()
            value = loss(order[i : i + 32])
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            value = float(loss(va))
        if not np.isfinite(value):
            raise ValueError("Invalid validation loss")
        if value < best:
            best = value
            chosen = epoch
            state = {
                key: w.detach().cpu().clone() for key, w in model.state_dict().items()
            }
        if epoch - chosen >= 10:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        pred = np.concatenate(
            [
                model(*inputs(slice(i, i + 128))).cpu().numpy()
                for i in range(0, len(obs.n), 128)
            ]
        )
    return (
        pred,
        state,
        dict(
            epoch=chosen + 1,
            validation=best,
            parameters=sum(x.numel() for x in model.parameters()),
        ),
    )
