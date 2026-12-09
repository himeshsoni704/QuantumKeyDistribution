"""Physics-*conditioned* empirical multibranch monitor (no simulator oracle).

Data inputs are exclusively saved measured-feature time windows and validity masks.
Honest-reference residuals mean empirical deviations learned from source TRAIN.
They are not a physical channel model, even though this mechanism can be combined
with verified physics measurements in later versioned datasets.
"""
from __future__ import annotations
from typing import Sequence
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOLS = ('bb84', 'bkm07', 'e91')


class CausalBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.dilation = dilation
        self.a = nn.Conv1d(width, width, 3, dilation=dilation)
        self.b = nn.Conv1d(width, width, 1)
        self.norm = nn.LayerNorm(width)
    def forward(self, x):
        y = self.a(F.pad(x.transpose(1, 2), (2*self.dilation, 0)))
        y = self.b(F.gelu(y)).transpose(1, 2)
        return self.norm(x+y)


class TemporalEncoder(nn.Module):
    def __init__(self, n_features: int, hidden: int=48, dilations=(1,2,4)):
        super().__init__()
        self.entry = nn.Linear(2*n_features, hidden)
        self.layers = nn.ModuleList([CausalBlock(hidden, k) for k in dilations])
    def forward(self, features, mask):
        z = F.gelu(self.entry(torch.cat((features*mask, mask.float()),-1)))
        for block in self.layers:
            z = F.gelu(block(z))
        return z*mask.any(-1,keepdim=True)


class Pool(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        if mode not in ('mean','topk','attention','max','logsumexp'):
            raise ValueError('Unknown pooling mode')
        self.mode = mode
        self.query = nn.Linear(dim,1) if mode=='attention' else None
    def forward(self, x, valid):
        valid=valid.bool()
        if valid.shape != x.shape[:2]: raise ValueError('Invalid mask/representation')
        counts = valid.sum(1,keepdim=True).clamp_min(1)
        if self.mode=='mean':
            return (x*valid[...,None]).sum(1)/counts
        if self.mode=='attention':
            weights=self.query(x).squeeze(-1).masked_fill(~valid,-1e9).softmax(1)
            weights=weights*valid
            return (x*weights[...,None]).sum(1)
        if self.mode=='topk':
            k=min(2,x.shape[1])
            val=x.masked_fill(~valid[...,None],-1e9).topk(k,dim=1).values
            val=val.masked_fill(val < -1e8,0)
            return val.sum(1)/counts.clamp(max=k)
        if self.mode=='max':
            v=x.masked_fill(~valid[...,None],-1e9).max(1).values
            return torch.where(valid.any(1,keepdim=True),v,torch.zeros_like(v))
        z=torch.logsumexp(x.masked_fill(~valid[...,None],-1e9),1)-counts.log()
        return torch.where(valid.any(1,keepdim=True),z,torch.zeros_like(z))


class PhysicsMultibranch(nn.Module):
    """Causal TCN + separate private TCNs + honest GRU prediction residual.

    Unknown-protocol (zero-shot) inference uses the learned shared pathway,
    never an untrained private head. Training source protocols are explicit.
    The predictor observes current and earlier measured windows ONLY.
    """
    def __init__(self, features: int, trained_protocols: Sequence[str], *, hidden=48,
                 pooling='topk', private=True, residual=True, local=True,
                 gate=True, rank=4):
        super().__init__()
        self.features=features
        self.trained_protocols=tuple(dict.fromkeys(trained_protocols))
        if not self.trained_protocols or any(p not in PROTOCOLS for p in self.trained_protocols):
            raise ValueError('Invalid source protocol set')
        self.has_private=bool(private)
        self.has_residual=bool(residual)
        self.has_local=bool(local)
        self.shared=TemporalEncoder(features,hidden)
        self.shared_pool=Pool(hidden,'mean')
        self.local_branch=TemporalEncoder(features,hidden,dilations=(1,2,4,8)) if local else None
        self.local_pool=Pool(hidden,pooling)
        self.forecast=nn.GRU(2*features,hidden,batch_first=True) if residual else None
        self.forecast_readout=nn.Linear(hidden,features) if residual else None
        self.residual_encoder=nn.Sequential(nn.Linear(2*features,hidden),nn.GELU(),nn.Linear(hidden,hidden)) if residual else None
        self.privates=nn.ModuleDict({p:TemporalEncoder(features,hidden,dilations=(1,2,4))
                                     for p in self.trained_protocols}) if private else nn.ModuleDict()
        self.private_pool=Pool(hidden,pooling)
        self.fuse=nn.Linear(hidden*(1+int(local)+int(residual)),hidden)
        self.shared_head=nn.Linear(hidden,1)
        self.private_head=nn.Linear(hidden,1) if private else None
        self.router=nn.Linear(hidden,1) if (private and gate) else None
        self.adapter_A=nn.Linear(hidden,rank,bias=False)
        self.adapter_B=nn.Linear(rank,hidden,bias=False)
        nn.init.zeros_(self.adapter_B.weight)
        self.adapter_scale=1/max(1,rank)

    def forward(self,x,mask,protocols):
        if x.ndim!=3 or mask.shape!=x.shape or x.shape[-1]!=self.features:
            raise ValueError('Expected matching (batch, windows, features)')
        if len(protocols)!=len(x) or any(p not in PROTOCOLS for p in protocols):
            raise ValueError('One valid protocol per sequence required')
        valid=mask.any(-1)
        pieces=[self.shared_pool(self.shared(x,mask),valid)]
        if self.has_local:
            pieces.append(self.local_pool(self.local_branch(x,mask),valid))
        pred_loss=None
        if self.has_residual:
            inp=torch.cat((x*mask,mask.float()),-1)
            # Forecast at index t uses measurements <= t to predict index t+1.
            pred=self.forecast_readout(self.forecast(inp)[0])
            res=torch.zeros_like(x)
            if x.shape[1]>1:
                res=torch.cat((torch.zeros_like(x[:,:1]),
                    torch.abs(pred[:,:-1]-x[:,1:])*mask[:,1:]),1)
            z=self.residual_encoder(torch.cat((res*mask,mask.float()),-1))
            pieces.append(self.local_pool(z,valid))
            if x.shape[1]>1:
                predicted=pred[:,:-1]
                targets=x[:,1:]
                valid_next=mask[:,1:]
                pred_loss=((predicted-targets).square()*valid_next).sum((1,2))/valid_next.sum((1,2)).clamp_min(1)
        fused=F.gelu(self.fuse(torch.cat(pieces,-1)))
        fused=fused+self.adapter_scale*self.adapter_B(self.adapter_A(fused))
        shared=self.shared_head(fused).squeeze(-1)
        logits=shared.clone()
        if self.has_private:
            for p in self.trained_protocols:
                ids=[j for j,q in enumerate(protocols) if q==p]
                if not ids:continue
                private_state=self.private_pool(self.privates[p](x[ids],mask[ids]),valid[ids])
                private_score=self.private_head(private_state).squeeze(-1)
                strength=torch.sigmoid(self.router(fused[ids])).squeeze(-1) if self.router is not None else .5
                logits[ids]=(1-strength)*shared[ids]+strength*private_score
        return dict(logits=logits,forecast_loss=pred_loss,representation=fused)

    def set_adaptation(self, strategy):
        if strategy not in ('head_only','adapter','full'):
            raise ValueError(strategy)
        for p in self.parameters(): p.requires_grad=(strategy=='full')
        if strategy in ('head_only','adapter'):
            for module in (self.shared_head,self.private_head,self.router):
                if module is not None:
                    for p in module.parameters():p.requires_grad=True
        if strategy=='adapter':
            for module in (self.adapter_A,self.adapter_B):
                for p in module.parameters():p.requires_grad=True
        return [p for p in self.parameters() if p.requires_grad]


def loss_function(output,y,honest_weight=0.0,criterion='balanced',focal_gamma=2.0):
    logits=output['logits']
    y=y.float()
    if criterion not in ('balanced','focal','standard'):
        raise ValueError(criterion)
    npos=(y>0).sum().float().clamp_min(1)
    nneg=(y==0).sum().float().clamp_min(1)
    weight=torch.where(y>0,len(y)/(2*npos),len(y)/(2*nneg)) if criterion != 'standard' else torch.ones_like(y)
    bce=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    if criterion=='focal':
        probability=torch.sigmoid(logits)
        pt=torch.where(y>0,probability,1-probability)
        bce=bce*(1-pt).pow(focal_gamma)
    total=(weight*bce).mean()
    if honest_weight and output['forecast_loss'] is not None:
        honest=y==0
        if honest.any():total=total+honest_weight*output['forecast_loss'][honest].mean()
    return total
