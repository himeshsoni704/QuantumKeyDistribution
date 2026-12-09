"""Differentiable, protocol-specific *honest-only* measurement likelihoods.

Inputs are measured public numerator/denominator counts; source/channel oracle
metadata are NEVER passed. The previous windows only condition the estimated
honest reference, and t=0 is excluded from the auxiliary objective.

BB84: binomial detection+error count likelihoods conditional on emitted pulses.
BKM07: correlated multinomial joint SIFT comparison likelihood (NOT three
independent binomials from the same disclosed rounds).
E91: physical two-qubit density rho=A A†/Tr(AA†) with a Born-rule
multinomial joint-outcome likelihood across five measured settings.

These are research measurement approximations, NOT a finite-key security proof.
"""
from __future__ import annotations
import math
from typing import Sequence
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .dataset_v4 import MUS, PROJECTORS, SIGMAS, SETTINGS


def count_nll(success,total,prob,eps=1e-7):
    """Count-weighted cross entropy, excluding binomial coefficient constant."""
    p=prob.clamp(eps,1-eps)
    return -(success*p.log()+(total-success)*torch.log1p(-p))


def born_density_matrix(unnormalized):
    """Construct a valid 4x4 complex density matrix from 32 real parameters."""
    if unnormalized.shape[-1]!=32:raise ValueError('Expected 32 real numbers')
    A=torch.complex(unnormalized[...,:16].reshape(*unnormalized.shape[:-1],4,4),
                    unnormalized[...,16:].reshape(*unnormalized.shape[:-1],4,4))
    A=A+torch.eye(4,device=A.device,dtype=A.dtype)*.5
    mat=A@A.conj().transpose(-1,-2)
    trace=mat.diagonal(dim1=-2,dim2=-1).real.sum(-1).clamp_min(1e-8)
    return mat/trace[...,None,None]


def born_outcome_probabilities(rho):
    P=torch.tensor(PROJECTORS.copy(),device=rho.device,dtype=rho.dtype)
    prob=torch.einsum('...ij,skji->...sk',rho,P).real
    return prob.clamp_min(1e-9)/prob.clamp_min(1e-9).sum(-1,keepdim=True)


class HonestCountForecaster(nn.Module):
    """One causal auxiliary learner with three distinct physical emission heads."""
    def __init__(self,protocol:str,n_features:int,hidden:int=24):
        super().__init__()
        if protocol not in ('bb84','bkm07','e91'):raise ValueError(protocol)
        self.protocol=protocol
        self.gru=nn.GRU(2*n_features,hidden,batch_first=True)
        self.physical=nn.Linear(hidden,3 if protocol=='bb84' else 2 if protocol=='bkm07' else 32)

    def forward(self,rates,mask,encoded_hidden=None):
        if encoded_hidden is None:
            prior=torch.cat((rates*mask,mask.to(rates.dtype)),dim=-1)
            prior=torch.cat((torch.zeros_like(prior[:,:1]),prior[:,:-1]),dim=1)
            h,_=self.gru(prior)
        else:
            # Shared encoder hidden state is shifted by one full window,
            # so prediction at t only depends on observations <= t-1.
            h=encoded_hidden
        theta=self.physical(h)
        if self.protocol=='bb84':
            eta=.75*torch.sigmoid(theta[...,0]);y0=.01*torch.sigmoid(theta[...,1]);ed=.20*torch.sigmoid(theta[...,2]);
            gain=torch.stack([1-(1-y0)*torch.exp(-eta*mu) for mu in MUS],-1)
            optical=torch.stack([1-torch.exp(-eta*mu) for mu in MUS],-1)
            err=((.5*y0.unsqueeze(-1)+ed.unsqueeze(-1)*optical)/gain.clamp_min(1e-8)).clamp(1e-7,1-1e-7)
            return {'gain':gain,'error':err,'eta_est':eta,'y0_est':y0,'ed_est':ed}
        if self.protocol=='bkm07':
            pf=.49*torch.sigmoid(theta[...,0]);pr=.49*torch.sigmoid(theta[...,1])
            probs=torch.stack(((1-pf)*(1-pr),pf*(1-pr),(1-pf)*pr,pf*pr),-1)
            return {'joint':probs,'pf_est':pf,'pr_est':pr}
        rho=born_density_matrix(theta)
        return {'density':rho,'joint':born_outcome_probabilities(rho)}


def honest_measurement_nll(protocol:str,pred:dict,counts:torch.Tensor,
                            denominators:torch.Tensor,names:Sequence[str],
                            honest:torch.Tensor):
    if counts.shape!=denominators.shape or counts.ndim!=3:
        raise ValueError('counts must be [B,T,F] and match denominators')
    if honest.shape!=(len(counts),):raise ValueError('honest selection per session')
    w=(honest>0).unsqueeze(-1) * torch.ones(counts.shape[:2],dtype=torch.bool,device=counts.device)
    w[:,0]=False
    if not w.any():return counts.sum()*0
    lookup={name:i for i,name in enumerate(names)}
    def fetch(name):
        if name not in lookup:raise ValueError('Missing measured channel '+name)
        return counts[:,:,lookup[name]], denominators[:,:,lookup[name]]
    if protocol=='bb84':
        terms=[]
        for j,k in enumerate(SIGMAS):
            det,emitted=fetch('det_'+k)
            err,observed=fetch('err_'+k)
            if not torch.equal(observed,det):raise ValueError('BB84 error count denominator must match detection count')
            terms.append(count_nll(det,emitted,pred['gain'][...,j]))
            terms.append(count_nll(err,det,pred['error'][...,j]))
        total=torch.stack(terms,-1).sum(-1)
        normalization=sum(fetch('det_'+k)[1] for k in SIGMAS).clamp_min(1)
    elif protocol=='bkm07':
        ns=[fetch('joint_'+c)[0] for c in ('00','10','01','11')]
        joint=torch.stack(ns,-1)
        sift, _=fetch('sift_test_n')
        if not torch.equal(joint.sum(-1),sift):raise ValueError('BKM joint outcomes inconsistent')
        total=-(joint*pred['joint'].clamp_min(1e-9).log()).sum(-1)
        normalization=sift.clamp_min(1)
    elif protocol=='e91':
        terms=[];support=[]
        for j,setting in enumerate(SETTINGS):
            vals=[fetch('out_'+setting+'_'+a)[0] for a in ('pp','pm','mp','mm')]
            outcome=torch.stack(vals,-1)
            coinc,_=fetch('coinc_'+setting)
            if not torch.equal(outcome.sum(-1),coinc):raise ValueError('E91 outcomes inconsistent')
            terms.append(-(outcome*pred['joint'][...,j,:].clamp_min(1e-9).log()).sum(-1))
            support.append(coinc)
        total=torch.stack(terms,-1).sum(-1)
        normalization=torch.stack(support,-1).sum(-1).clamp_min(1)
    else:raise ValueError(protocol)
    # Rate-weighted per-observation log-loss; not a surrogate based on Z-scores.
    return (total[w].sum()/normalization[w].sum().clamp_min(1))


class DualHeadMonitor(nn.Module):
    """Simple supervised comparator + optional protocol-honest auxiliary head.

    Every model sees only measured numerator/denominator rates, public masks
    and *previous* measured windows for the physical forecasting objective.
    No true physical channel parameters or attacks strengths are inputs.
    """
    def __init__(self,protocol,n_features,hidden=24):
        super().__init__()
        self.protocol=protocol
        self.encoder=nn.GRU(2*n_features,hidden,batch_first=True)
        self.classifier=nn.Linear(hidden,1)
        self.honest_forecast=HonestCountForecaster(protocol,n_features,hidden)

    def forward(self,num,den,names,labels=None,physics_weight=0.0):
        rates=(num/den.clamp_min(1)).clamp(0,1)
        mask=(den>0)
        u=torch.cat((rates*mask,mask.to(rates.dtype)),dim=-1)
        h,_=self.encoder(u)
        pooled=h.mean(1)
        logits=self.classifier(pooled).squeeze(-1)
        out={'logits':logits}
        if labels is not None:
            aux=logits.sum()*0
            if physics_weight>0:
                prior_h=torch.cat((torch.zeros_like(h[:,:1]),h[:,:-1]),dim=1)
                predicted=self.honest_forecast(rates,mask,encoded_hidden=prior_h)
                aux=honest_measurement_nll(self.protocol,predicted,num,den,names,labels==0)
            out['classification_loss']=F.binary_cross_entropy_with_logits(logits,labels.float())
            out['physics_loss']=aux
            out['loss']=out['classification_loss']+physics_weight*aux
        return out
