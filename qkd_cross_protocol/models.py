"""Causal, protocol-aware synthetic QKD monitors.

Consumes original qkd_transfer.features.features() values and masks. All
experimental claims require separately verified source data and test groups.
"""
from __future__ import annotations
from typing import Sequence
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOLS = ("bb84", "bkm07", "e91")

class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = float(strength)
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None

def gradient_reverse(x, strength=1.0):
    return _Reverse.apply(x, strength)

class CausalConv(nn.Module):
    """Left-only convolution and time-local normalization; no future windows."""
    def __init__(self, width: int, kernel: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(width, width, kernel, dilation=dilation)

    def forward(self, x):
        z = self.conv(F.pad(x, (self.pad, 0))).transpose(1, 2)
        z = F.layer_norm(z, (z.shape[-1],)).transpose(1, 2)
        return F.gelu(z)

class MultiscaleEncoder(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, scales=(1, 2, 4)):
        super().__init__()
        self.input = nn.Linear(2 * n_features, hidden)
        self.branches = nn.ModuleList([CausalConv(hidden, 3, d) for d in scales])
        self.combine = nn.Linear(hidden * len(scales), hidden)

    def forward(self, x, available):
        if x.ndim != 3 or available.shape != x.shape:
            raise ValueError("x and mask must be matching (sessions, windows, features)")
        z = torch.cat((x * available, available.float()), dim=-1)
        h = F.gelu(self.input(z)).transpose(1, 2)
        branches = torch.cat([branch(h).transpose(1, 2) for branch in self.branches], -1)
        out = F.gelu(self.combine(branches))
        return out * available.any(-1, keepdim=True).float()

class LowRankHead(nn.Module):
    """Frozen base binary head with optional trainable low-rank update."""
    def __init__(self, width: int, rank: int = 4):
        super().__init__()
        if not 1 <= rank <= width:
            raise ValueError("LoRA rank must be within representation width")
        self.base = nn.Linear(width, 1)
        self.A = nn.Linear(width, rank, bias=False)
        self.B = nn.Linear(rank, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = 1.0 / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))

    def freeze_base(self):
        for p in self.base.parameters():
            p.requires_grad_(False)
        for p in self.A.parameters():
            p.requires_grad_(True)
        for p in self.B.parameters():
            p.requires_grad_(True)

class ProtocolDetector(nn.Module):
    """Modes: shared, dann, shared_private, moe.

    Experts are created ONLY for source training protocols. Unknown/LOPO targets
    use a shared-only fallback; there is no random target expert in zero-shot.
    """
    def __init__(self, n_features: int, *, hidden: int = 32, mode: str = "shared",
                 training_protocols: Sequence[str] = PROTOCOLS, routing: str = "explicit",
                 lora_rank: int = 0, scales=(1, 2, 4)):
        super().__init__()
        if mode not in {"shared", "dann", "shared_private", "moe"}:
            raise ValueError("Unknown architecture mode")
        if routing not in {"explicit", "learned"}:
            raise ValueError("Unknown routing")
        if not training_protocols or any(p not in PROTOCOLS for p in training_protocols):
            raise ValueError("Unknown training protocol")
        self.mode, self.routing = mode, routing
        self.training_protocols = tuple(dict.fromkeys(training_protocols))
        self.encoder = MultiscaleEncoder(n_features, hidden, scales)
        self.shared_head = LowRankHead(hidden, lora_rank) if lora_rank else nn.Linear(hidden, 1)
        self.private = nn.ModuleDict()
        if mode in {"shared_private", "moe"}:
            for p in self.training_protocols:
                self.private[p] = nn.Sequential(nn.Linear(2*n_features, hidden), nn.GELU(),
                                                nn.Linear(hidden, 1))
        self.route = nn.Linear(hidden, 1 + len(self.training_protocols)) if mode == "moe" and routing == "learned" else None
        self.domain_head = (nn.Sequential(nn.Linear(hidden, hidden//2), nn.ReLU(),
                                          nn.Linear(hidden//2, len(self.training_protocols)))
                            if mode == "dann" and len(self.training_protocols) > 1 else None)

    def temporal_features(self, x, mask):
        return self.encoder(x, mask)

    def forward(self, x, mask, protocols: Sequence[str], domain_lambda: float = 0.0):
        if len(protocols) != len(x):
            raise ValueError("One protocol identifier is needed per sequence")
        if any(p not in PROTOCOLS for p in protocols):
            raise ValueError("Unknown protocol")
        h = self.temporal_features(x, mask)
        valid = mask.any(-1)
        pooled = (h * valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        shared = self.shared_head(pooled).squeeze(-1)
        logits = shared.clone()
        routes = torch.zeros((len(x), 1+len(self.training_protocols)),
                             device=x.device, dtype=x.dtype)
        routes[:, 0] = 1
        if self.mode in {"shared_private", "moe"}:
            raw = torch.cat([x*mask, mask.float()], -1)
            for j,p in enumerate(self.training_protocols):
                ids = [i for i, value in enumerate(protocols) if value == p]
                if not ids:
                    continue
                sub = raw[ids]
                private_windows = self.private[p][0](sub)
                private_windows = self.private[p][1](private_windows)
                subset_mask = valid[ids]
                emb = (private_windows*subset_mask[...,None]).sum(1)/subset_mask.sum(1,keepdim=True).clamp_min(1)
                private_logit = self.private[p][2](emb).squeeze(-1)
                if self.mode == "shared_private":
                    logits[ids] = .5*(shared[ids]+private_logit)
                    routes[ids,0] = .5
                    routes[ids,j+1] = .5
                elif self.routing == "explicit":
                    # Shared branch must train for unknown-protocol fallback.
                    logits[ids] = .25*shared[ids] + .75*private_logit
                    routes[ids,0] = .25
                    routes[ids,j+1] = .75
            if self.mode == "moe" and self.route is not None:
                gate = torch.softmax(self.route(pooled), -1)
                for i,p in enumerate(protocols):
                    if p not in self.private:
                        continue
                    raw_one = raw[i:i+1]
                    valid_one = valid[i:i+1]
                    all_scores = [shared[i]]
                    for q in self.training_protocols:
                        emb = self.private[q][1](self.private[q][0](raw_one))
                        emb = (emb*valid_one[...,None]).sum(1)/valid_one.sum(1,keepdim=True).clamp_min(1)
                        all_scores.append(self.private[q][2](emb).squeeze()[()])
                    logits[i] = (gate[i]*torch.stack(all_scores)).sum()
                    routes[i] = gate[i]
        domain = self.domain_head(gradient_reverse(pooled, domain_lambda)) if self.domain_head is not None else None
        return {"logits": logits, "domain_logits": domain,
                "representation": pooled, "routes": routes}

    def adaptation_parameters(self, strategy: str):
        if strategy not in {"full", "head_only", "lora"}:
            raise ValueError("Unknown adaptation strategy")
        for param in self.parameters():
            param.requires_grad_(strategy == "full")
        if strategy == "head_only":
            for p in self.shared_head.parameters(): p.requires_grad_(True)
        elif strategy == "lora":
            if not isinstance(self.shared_head, LowRankHead):
                raise ValueError("LoRA requires a LowRankHead (lora_rank>0)")
            self.shared_head.freeze_base()
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_counts(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}
