"""Compact, explicitly named temporal architectures, all batch x time x feature.

These are benchmark implementations, not reproductions of published large-model
hyperparameters. Missing optional paper baselines fail explicitly in the registry.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

POOLINGS = ("mean", "max", "attention", "topk", "lse", "gated", "change")
NEURAL = (
    "mlp",
    "cnn",
    "resnet",
    "inception",
    "lstm",
    "gru",
    "tcn",
    "multiscale_tcn",
    "transformer",
    "shared",
    "private",
    "shared_private",
    "fixed_moe",
    "learned_moe",
    "dann",
    "physics_multibranch",
    "timesnet",
    "patchtst",
)
CLASSICAL = (
    "logistic",
    "rf",
    "decision_tree",
    "svm",
    "boosting",
    "xgboost",
    "isolation_forest",
    "minirocket",
    "multirocket",
)
OPTIONAL_PENDING = ()


class Pool(nn.Module):
    def __init__(self, width, kind="mean", fraction=0.1):
        super().__init__()
        if kind not in POOLINGS:
            raise ValueError(kind)
        self.kind, self.fraction = kind, fraction
        self.attention = nn.Linear(width, 1)

    def forward(self, h, valid):
        v = valid.unsqueeze(-1)
        n = v.sum(1).clamp_min(1)
        mean = (h * v).sum(1) / n
        if self.kind == "mean":
            return mean
        safe = h.masked_fill(~v, -torch.inf)
        if self.kind == "max":
            out = safe.max(1).values
        elif self.kind == "lse":
            out = torch.logsumexp(safe, 1) - n.log()
        elif self.kind == "topk":
            # Number retained depends on observed windows, not padded length.
            ranked = safe.sort(dim=1, descending=True).values
            k = (n * self.fraction).ceil().long().clamp_min(1)
            keep = (
                torch.arange(h.shape[1], device=h.device)[None, :, None] < k[:, None, :]
            )
            out = torch.where(keep, ranked, 0).sum(1) / k
        elif self.kind == "change":
            diff = (h[:, 1:] - h[:, :-1]).abs()
            good = (valid[:, 1:] & valid[:, :-1]).unsqueeze(-1)
            jump = (
                diff.masked_fill(~good, -torch.inf).max(1).values
                if h.shape[1] > 1
                else mean * 0
            )
            out = mean + torch.nan_to_num(jump, neginf=0)
        else:
            a = self.attention(h).squeeze(-1)
            if self.kind == "attention":
                a = a.masked_fill(~valid, -1e9).softmax(1) * valid
            else:
                a = a.sigmoid() * valid
            out = (h * a.unsqueeze(-1)).sum(1) / a.sum(1, keepdim=True).clamp_min(1e-8)
        return torch.where(valid.any(1, keepdim=True), out, torch.zeros_like(out))


class CausalBlock(nn.Module):
    def __init__(self, width, kernel=3, dilation=1, residual=True):
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.residual = residual
        self.conv = nn.Conv1d(width, width, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        h = self.conv(F.pad(x.transpose(1, 2), (self.padding, 0))).transpose(1, 2)
        return self.norm((x if self.residual else 0) + F.gelu(h))


class Temporal(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        if kind in ("lstm", "gru"):
            self.core = (nn.LSTM if kind == "lstm" else nn.GRU)(
                width, width, batch_first=True
            )
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                width, 4, width * 2, dropout=0.0, batch_first=True
            )
            self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        elif kind == "inception" or kind == "multiscale_tcn":
            self.core = nn.ModuleList([CausalBlock(width, k) for k in (3, 7, 15)])
            self.mix = nn.Linear(width * 3, width)
        elif kind in ("cnn", "resnet", "tcn"):
            self.core = nn.ModuleList(
                [
                    CausalBlock(width, 3, d, residual=kind != "cnn")
                    for d in ((1, 2, 4) if kind == "tcn" else (1, 1, 1))
                ]
            )
        else:
            self.core = nn.Identity()

    def forward(self, x, valid):
        x = x * valid.unsqueeze(-1)
        if self.kind in ("lstm", "gru"):
            # Explicit state updates skip absent windows; holes do not become observations.
            batch, steps, width = x.shape
            h = x.new_zeros(1, batch, width)
            c = h.clone()
            seq = []
            for t in range(steps):
                old = h
                if self.kind == "lstm":
                    _, (nh, nc) = self.core(x[:, t : t + 1], (h, c))
                    c = torch.where(valid[:, t][None, :, None], nc, c)
                else:
                    _, nh = self.core(x[:, t : t + 1], h)
                h = torch.where(valid[:, t][None, :, None], nh, old)
                seq.append(h[0])
            return torch.stack(seq, 1)
        if self.kind == "transformer":
            t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
            f = torch.exp(
                torch.arange(0, x.shape[2], 2, device=x.device)
                * (-math.log(10000) / x.shape[2])
            )
            pos = torch.zeros_like(x[0])
            pos[:, 0::2] = torch.sin(t[:, None] * f)
            pos[:, 1::2] = torch.cos(t[:, None] * f)
            safe = valid.clone()
            safe[:, 0] |= ~safe.any(1)
            causal = torch.ones(
                x.shape[1], x.shape[1], dtype=torch.bool, device=x.device
            ).triu(1)
            out = self.core(x + pos, mask=causal, src_key_padding_mask=~safe)
            return torch.nan_to_num(out) * valid.unsqueeze(-1)
        if self.kind in ("inception", "multiscale_tcn"):
            return self.mix(torch.cat([b(x) for b in self.core], -1)) * valid.unsqueeze(
                -1
            )
        if isinstance(self.core, nn.ModuleList):
            for block in self.core:
                x = block(x) * valid.unsqueeze(-1)
            return x
        return x


class TimesBlock(nn.Module):
    """Compact TimesNet mechanism: FFT periods, 2D convolution, weighted merge.
    Offline whole-sequence FFT; not a streaming predictor.
    """

    def __init__(self, width):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(width, width, k, padding=k // 2) for k in (1, 3, 5)]
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x, valid):
        x = x * valid.unsqueeze(-1)
        batch, steps, width = x.shape
        spectrum = torch.fft.rfft(x, dim=1).abs().mean(-1)
        frequencies = spectrum.mean(0).clone()
        frequencies[0] = -torch.inf
        k = min(3, len(frequencies) - 1)
        if k < 1:
            return x
        ids = frequencies.topk(k).indices
        weights = spectrum[:, ids].softmax(-1)
        outputs = []
        for index in ids:
            period = max(1, steps // int(index))
            padded = math.ceil(steps / period) * period
            values = (
                F.pad(x, (0, 0, 0, padded - steps))
                .reshape(batch, padded // period, period, width)
                .permute(0, 3, 1, 2)
            )
            values = F.gelu(sum(conv(values) for conv in self.convs) / len(self.convs))
            outputs.append(
                values.permute(0, 2, 3, 1).reshape(batch, padded, width)[:, :steps]
            )
        return self.norm(
            x + (torch.stack(outputs, -1) * weights[:, None, None, :]).sum(-1)
        ) * valid.unsqueeze(-1)


class PatchEncoder(nn.Module):
    """Compact PatchTST-style classifier with shared channel-independent weights.
    Not a reproduction of the paper's forecasting experiment or pretrained model.
    """

    def __init__(self, channels, width, patch=8, stride=4):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.project = nn.Linear(patch, width)
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(channels * width, width)

    def forward(self, x):
        batch, steps, channels = x.shape
        padded = max(
            self.patch,
            self.patch
            + math.ceil(max(0, steps - self.patch) / self.stride) * self.stride,
        )
        padding = padded - steps
        x = F.pad(x.transpose(1, 2), (0, padding))
        patches = x.unfold(-1, self.patch, self.stride)
        count = patches.shape[2]
        h = self.project(patches.reshape(batch * channels, count, self.patch))
        position = torch.arange(count, device=x.device, dtype=x.dtype)[:, None]
        f = torch.exp(
            torch.arange(0, h.shape[-1], 2, device=x.device)
            * (-math.log(10000) / h.shape[-1])
        )
        pos = torch.zeros_like(h[0])
        pos[:, 0::2] = torch.sin(position * f)
        pos[:, 1::2] = torch.cos(position * f)
        encoded = self.encoder(h + pos).mean(1).reshape(batch, -1)
        return self.output(encoded)


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.weight * g, None


class Detector(nn.Module):
    def __init__(
        self,
        features,
        kind="tcn",
        width=32,
        pooling="mean",
        branches=("shared", "private", "local", "residual"),
    ):
        super().__init__()
        if kind not in NEURAL:
            raise ValueError("Unknown implemented architecture: " + kind)
        self.kind, self.branches = kind, tuple(branches)
        self.input = nn.Sequential(nn.Linear(features * 2, width), nn.GELU())
        temporal = (
            kind
            if kind
            in (
                "mlp",
                "cnn",
                "resnet",
                "inception",
                "lstm",
                "gru",
                "tcn",
                "multiscale_tcn",
                "transformer",
            )
            else "tcn"
        )
        self.shared = (
            TimesBlock(width) if kind == "timesnet" else Temporal(width, temporal)
        )
        self.patches = PatchEncoder(features * 2, width) if kind == "patchtst" else None
        self.private = nn.ModuleList([Temporal(width, "tcn") for _ in range(3)])
        self.local = Temporal(width, "multiscale_tcn")
        self.pool = Pool(width, pooling)
        self.gate = nn.Linear(width, 4)
        self.fusion = nn.Linear(2 * width, width)
        self.head = nn.Linear(width, 1)
        self.domain = nn.Linear(width, 3)
        self.forecaster = nn.GRU(features * 2, width, batch_first=True)
        self.forecast_head = nn.Linear(width, features)
        self.residual_map = nn.Linear(features, width)
        self.register_buffer("seen_protocols", torch.zeros(3, dtype=torch.bool))

    def predict_next(self, x, m):
        h, _ = self.forecaster(torch.cat([x[:, :-1], m[:, :-1].float()], -1))
        return self.forecast_head(h)

    def forward(self, x, m, protocol, domain_weight=0.0):
        x = torch.where(m, x, 0)
        valid = m.any(-1)
        h = self.input(torch.cat([x, m.float()], -1))
        shared = (
            self.patches(torch.cat([x, m.float()], -1))
            if self.patches is not None
            else self.pool(self.shared(h, valid), valid)
        )
        private = torch.zeros_like(shared)
        private_enabled = self.kind in (
            "private",
            "shared_private",
            "fixed_moe",
            "learned_moe",
            "physics_multibranch",
        )
        for p in range(3) if private_enabled else ():
            chosen = protocol == p
            if chosen.any() and self.seen_protocols[p]:
                private[chosen] = self.pool(
                    self.private[p](h[chosen], valid[chosen]), valid[chosen]
                )
        # Never use an untrained target expert for zero-shot or LOPO.
        known = self.seen_protocols[protocol].unsqueeze(-1)
        private = torch.where(known, private, shared)
        if self.kind == "private":
            if not known.all():
                raise ValueError(
                    "Private-only model has no trained expert for the unseen protocol"
                )
            embedding = private
        elif self.kind == "shared_private":
            embedding = self.fusion(torch.cat([shared, private], -1))
        elif self.kind == "fixed_moe":
            embedding = (shared + private) / 2
        elif self.kind in ("learned_moe", "physics_multibranch"):
            available = {"shared": shared, "private": private}
            if self.kind == "physics_multibranch":
                available["local"] = self.pool(self.local(h, valid), valid)
                residual = torch.zeros_like(x)
                pred = self.predict_next(x, m)
                good = m[:, 1:] & m[:, :-1]
                residual[:, 1:] = torch.where(good, (pred - x[:, 1:]).abs(), 0)
                available["residual"] = self.pool(self.residual_map(residual), valid)
            selected = [available[b] for b in self.branches if b in available]
            if not selected:
                raise ValueError("No active branches")
            weights = self.gate(shared)[:, : len(selected)].softmax(-1)
            embedding = (torch.stack(selected, 1) * weights.unsqueeze(-1)).sum(1)
        else:
            embedding = shared
        return {
            "logit": self.head(embedding).squeeze(-1),
            "embedding": embedding,
            "domain": self.domain(Reverse.apply(shared, domain_weight)),
            "shared": shared,
            "private": private,
        }

    def adapt(self, mode):
        for p in self.parameters():
            p.requires_grad = mode == "full"
        if mode == "pool_head":
            for mod in (self.pool, self.head):
                for p in mod.parameters():
                    p.requires_grad = True
        elif mode == "head_only":
            for p in self.head.parameters():
                p.requires_grad = True
        elif mode == "adapter":
            # Existing shared input mapping is fine-tuned; no random target adapter.
            for mod in (self.input, self.head):
                for p in mod.parameters():
                    p.requires_grad = True
        elif mode != "full":
            raise ValueError(mode)
