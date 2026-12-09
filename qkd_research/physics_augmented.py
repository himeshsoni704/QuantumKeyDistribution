"""Measured E91 physics branch and honest-only physical likelihood objective.

We deliberately separate `x_normalized` (backbone input) from `x_raw`
(the protocol measurement rates). Using standardized QBER as a physical
probability is mathematically invalid; this class makes that error difficult.

The pooled Werner discrepancy is an anomaly feature, never a hard-coded
attack label. The predictor sees only earlier measured windows and learns an
honest isotropic-channel null. It is NOT applicable to adversarially
corrupted/anisotropic honest models without extra validation.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .protocol_physics import (E91HonestWernerForecast,e91_honest_physics_loss,
                                e91_instantaneous_likelihood_features)


class PhysicsAugmentedDetector(nn.Module):
    def __init__(self,backbone,n_features,feature_names,protocol='e91',
                 physics_weight=0.2,physics_gate_init=0.0):
        super().__init__()
        self.backbone=backbone
        self.names=list(feature_names)
        self.protocol=protocol
        self.physics_weight=float(physics_weight)
        supported=protocol=='e91' and {'qber_key','chsh_S'} <= set(self.names)
        self.uses_werner=supported
        self.null=E91HonestWernerForecast(n_features) if supported else None
        self.anomaly_head=nn.Sequential(nn.Linear(6,12),nn.Tanh(),nn.Linear(12,1)) if supported else None
        self.gate=nn.Parameter(torch.tensor(float(physics_gate_init))) if supported else None

    def forward(self,x_normalized,mask,protocols=None,*,x_raw=None,y=None):
        baseline=self.backbone(x_normalized,mask)
        result=dict(baseline)
        result['physics_eligible']=False
        result['physics_auxiliary_loss']=None
        if not self.uses_werner:return result
        if x_raw is None:raise ValueError('E91 needs measured unnormalized rates for physics objective')
        if protocols is not None and any(p!='e91' for p in protocols):
            raise ValueError('E91 physics head only supports E91 source/test sequences')
        residual,valid=e91_instantaneous_likelihood_features(x_raw,mask,self.names)
        counts=valid.sum(1,keepdim=True).clamp_min(1)
        mean=(residual*valid[...,None]).sum(1)/counts
        maxabs=residual[...,1].masked_fill(~valid,-1e7).max(1).values
        maxabs=torch.where(valid.any(1),maxabs,torch.zeros_like(maxabs))
        slope=torch.abs(residual[:,1:,0]-residual[:,:-1,0])
        pairs=valid[:,1:] & valid[:,:-1]
        slope=(slope*pairs).sum(1)/pairs.sum(1).clamp_min(1)
        null=self.null(x_raw,mask)
        # A CAUSAL predicted-honest residual, not just the algebraic current
        # QBER/CHSH consistency feature. At t the null sees only <= t-1.
        # Detaching the readout prevents attacked training labels from
        # distorting the honest-only visibility estimator into an oracle.
        q=x_raw[:,:,self.names.index('qber_key')]
        s=x_raw[:,:,self.names.index('chsh_S')].abs()
        temporal_valid=valid.clone()
        temporal_valid[:,0]=False
        denom=temporal_valid.sum(1).clamp_min(1)
        u_q=((q-null['expected_qber'].detach()).abs()*temporal_valid).sum(1)/denom
        u_s=((s-null['expected_abs_chsh'].detach()).abs()*temporal_valid).sum(1)/denom
        stat=torch.cat([mean,maxabs[:,None],slope[:,None],u_q[:,None],u_s[:,None]],-1)
        residual_logit=self.anomaly_head(stat).squeeze(-1)
        result['logits']=baseline['logits']+torch.tanh(self.gate)*residual_logit
        result['physics_eligible']=True
        result['physics_stats']=stat
        if y is not None:
            honest=(y==0)
            result['physics_auxiliary_loss']=e91_honest_physics_loss(
                null,x_raw,mask,self.names,honest)
        return result


def training_loss(output,y,weight_pos=None,aux_weight=0.0,recon_weight=0.0):
    y=y.float()
    if weight_pos is None:
        pos=y.sum().clamp_min(1);neg=(len(y)-pos).clamp_min(1)
        sample_weight=torch.where(y>0,len(y)/(2*pos),len(y)/(2*neg))
    else:
        sample_weight=torch.where(y>0,torch.as_tensor(weight_pos,device=y.device),1.0)
    main=(F.binary_cross_entropy_with_logits(output['logits'],y,reduction='none')*sample_weight).mean()
    aux=output.get('physics_auxiliary_loss')
    if aux is not None and aux_weight>0:
        main=main+float(aux_weight)*aux
    recon=output.get('recon_loss')
    if recon is not None and recon_weight>0:
        main=main+float(recon_weight)*recon.mean()
    return main
