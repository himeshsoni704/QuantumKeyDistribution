"""Honest-only next-window prediction. Inputs lag outcomes by one step."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Forecast(nn.Module):
    def __init__(self, kind="gru", width=16):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.net = nn.GRU(3, width, batch_first=True)
        elif kind == "tcn":
            self.net = nn.Sequential(
                nn.Conv1d(3, width, 3),
                nn.ReLU(),
                nn.Conv1d(width, width, 3, dilation=2),
            )
        else:
            raise ValueError(kind)
        self.head = nn.Linear(width, 2)

    def forward(self, k, n):
        x = torch.stack([k / n.clamp_min(1), torch.log1p(n), (n > 0).float()], -1)
        lag = F.pad(x[:, :-1], (0, 0, 1, 0))
        if self.kind == "gru":
            h = self.net(lag)[0]
        else:
            h = self.net(F.pad(lag.transpose(1, 2), (6, 0))).transpose(1, 2)
        y = self.head(h)
        return y[..., 0], F.softplus(y[..., 1]) + 1


def loss(model, k, n, law):
    logit, c = model(k, n)
    if law == "binomial":
        nll = n * F.softplus(logit) - k * logit
    elif law == "beta_binomial":
        p = logit.sigmoid().clamp(0.00001, 0.99999)
        a, b = p * c, (1 - p) * c

        def lb(x, y):
            return x.lgamma() + y.lgamma() - (x + y).lgamma()

        nll = lb(a, b) - lb(a + k, b + n - k)
    else:
        raise ValueError(law)
    # Count combinatorial constant is independent of model parameters.
    return nll.sum() / (n > 0).sum().clamp_min(1)


def fit(k, n, train, val, kind, law, seed, epochs, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Forecast(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    best = float("inf")
    patience = 0

    def batch(ids):
        return [
            torch.as_tensor(a[ids], dtype=torch.float32, device=device) for a in (k, n)
        ]

    for ids in (train, val):
        if not n[ids].sum():
            raise ValueError("Missing honest support")
    for epoch in range(epochs):
        order = rng.permutation(train)
        for i in range(0, len(order), 32):
            opt.zero_grad()
            value = loss(model, *batch(order[i : i + 32]), law)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = loss(model, *batch(val), law).item()
        if not np.isfinite(v):
            raise ValueError("Nonfinite forecast loss")
        if v < best:
            best = v
            patience = 0
            state = {a: b.detach().cpu().clone() for a, b in model.state_dict().items()}
        else:
            patience += 1
        if patience >= 10:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        forecasts = [model(*batch(slice(i, i + 64))) for i in range(0, len(k), 64)]
        p = torch.cat([x.sigmoid() for x, c in forecasts]).cpu().numpy()
        c = torch.cat([c for x, c in forecasts]).cpu().numpy()
    return p, c, state
