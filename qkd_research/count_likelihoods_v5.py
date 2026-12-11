"""Expanded honest-only count likelihoods for v0.4 synthetic observations.

This is a controlled objective ablation, not a certified QKD optical/security model.
BB84 retains v4's exact honest Poisson count formula.
BKM07 adds conditional SIFT/CTRL click counts and disjoint CTRL X/Z disturbance.
E91 adds detector singles/coincidences, sidebands, and accidental-mixed Born outcomes.
No hidden simulator oracle parameters enter inputs; forecasts are causal.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .count_likelihoods_v4 import (
    DualHeadMonitor, HonestCountForecaster, count_nll,
    honest_measurement_nll as honest_nll_v4,
    born_density_matrix, born_outcome_probabilities,
)
from .dataset_v4 import SETTINGS

_EPS = 1e-7


def _fetch(names, counts, denom, name):
    try:
        idx = names.index(name)
    except ValueError as err:
        raise ValueError(f"Missing measured channel: {name}") from err
    return counts[..., idx], denom[..., idx]


def _multinomial_nll(counts, probs):
    """Parameter-dependent multinomial NLL, omitting fixed coefficient."""
    assert counts.shape == probs.shape
    return -(counts * probs.clamp_min(_EPS).log()).sum(-1)


def _poisson_nll(count, rate):
    """Full Poisson NLL for independent accidental sideband counters."""
    rate = rate.clamp_min(_EPS)
    return rate - count * rate.log() + torch.lgamma(count + 1)


class HonestCountForecasterV5(HonestCountForecaster):
    def __init__(self, protocol: str, n_features: int, hidden: int = 24):
        super().__init__(protocol, n_features, hidden)
        if protocol == 'bkm07':
            # pf,pr,forward,return,eta_Bob,eta_Alice,reflect,dark
            self.physical = nn.Linear(hidden, 8)
        elif protocol == 'e91':
            # Valid density matrix, two arm rates, accidental coincidence rate.
            self.physical = nn.Linear(hidden, 35)

    def forward(self, rates, mask, encoded_hidden=None):
        if self.protocol == 'bb84':
            return super().forward(rates, mask, encoded_hidden)
        if encoded_hidden is None:
            prior = torch.cat((rates * mask, mask.to(rates.dtype)), -1)
            prior = torch.cat((torch.zeros_like(prior[:, :1]), prior[:, :-1]), 1)
            hidden, _ = self.gru(prior)
        else:
            hidden = encoded_hidden
        z = self.physical(hidden)
        if self.protocol == 'bkm07':
            pf = 0.49 * torch.sigmoid(z[..., 0])
            pr = 0.49 * torch.sigmoid(z[..., 1])
            forward = torch.sigmoid(z[..., 2])
            ret = torch.sigmoid(z[..., 3])
            bob = torch.sigmoid(z[..., 4])
            alice = torch.sigmoid(z[..., 5])
            reflect = torch.sigmoid(z[..., 6])
            dark = 0.01 * torch.sigmoid(z[..., 7])
            joint = torch.stack(((1 - pf)*(1 - pr), pf*(1 - pr),
                                 (1 - pf)*pr, pf*pr), -1)
            round_error = pf + pr - 2*pf*pr
            return dict(joint=joint, ctrl_x_error=round_error,
                        ctrl_z_error=round_error,
                        bob_click=(forward*bob + dark).clamp(_EPS, 1 - _EPS),
                        sift_return_click=(ret*alice + dark).clamp(_EPS, 1 - _EPS),
                        ctrl_click=(forward*ret*reflect*alice + dark).clamp(_EPS, 1 - _EPS))
        rho = born_density_matrix(z[..., :32])
        pa = (0.99 * torch.sigmoid(z[..., 32])).clamp(_EPS, 1 - _EPS)
        pb = (0.99 * torch.sigmoid(z[..., 33])).clamp(_EPS, 1 - _EPS)
        true_coin = pa * pb
        max_extra = (torch.minimum(pa, pb) - true_coin).clamp_min(_EPS)
        accidental = torch.minimum(0.02 * torch.sigmoid(z[..., 34]), max_extra * 0.99)
        coinc = true_coin + accidental
        categories = torch.stack((coinc, pa - coinc, pb - coinc,
                                  1 - pa - pb + coinc), -1)
        quantum = born_outcome_probabilities(rho)
        outcomes = ((true_coin[..., None, None] * quantum
                     + accidental[..., None, None] / 4)
                    / coinc[..., None, None].clamp_min(_EPS))
        return dict(joint=outcomes, density=rho,
                    detector_categories=categories, accidental_rate=accidental)


def honest_measurement_nll_v5(protocol, predicted, counts, denom, names, honest,
                              *, ctrl_weight=1.0, detection_weight=1.0,
                              accidentals_weight=1.0):
    if protocol == 'bb84':
        return honest_nll_v4(protocol, predicted, counts, denom, names, honest)
    if counts.shape != denom.shape or counts.ndim != 3:
        raise ValueError('Counts and denominators must be [B,T,F]')
    names = list(names)
    valid = honest.bool()[:, None].expand(counts.shape[:2]).clone()
    valid[:, 0] = False
    if not bool(valid.any()):
        return counts.sum() * 0

    def fetch(name):
        return _fetch(names, counts, denom, name)

    if protocol == 'bkm07':
        joint = torch.stack([fetch('joint_' + k)[0]
                             for k in ('00','10','01','11')], -1)
        sift_n, _ = fetch('sift_test_n')
        if not torch.equal(joint.sum(-1), sift_n):
            raise ValueError('BKM07 inconsistent SIFT joint counts')
        sift_loss = _multinomial_nll(joint, predicted['joint'])
        ctrl_loss = torch.zeros_like(sift_loss)
        for key, pred_key in (('ctrl_x_err','ctrl_x_error'),
                              ('ctrl_z_err','ctrl_z_error')):
            errors, exposure = fetch(key)
            ctrl_loss = ctrl_loss + count_nll(errors, exposure, predicted[pred_key])
        bob, n_sift = fetch('sift_bob_det')
        alice, conditional_bob = fetch('sift_alice_det')
        ctrl, n_ctrl = fetch('ctrl_alice_det')
        if not torch.equal(bob, conditional_bob) or not torch.equal(sift_n, alice):
            raise ValueError('BKM07 inconsistent click-count denominators')
        clicks = (count_nll(bob, n_sift, predicted['bob_click'])
                  + count_nll(alice, bob, predicted['sift_return_click'])
                  + count_nll(ctrl, n_ctrl, predicted['ctrl_click']))
        loss = sift_loss + ctrl_weight*ctrl_loss + detection_weight*clicks
        opportunities = (n_sift+n_ctrl).clamp_min(1)
    elif protocol == 'e91':
        quantum_loss = torch.zeros_like(counts[..., 0])
        detector_loss = torch.zeros_like(quantum_loss)
        sideband_loss = torch.zeros_like(quantum_loss)
        exposures = torch.zeros_like(quantum_loss)
        for j, setting in enumerate(SETTINGS):
            n_emit, _ = fetch('emitted_'+setting)
            a, a_den = fetch('singles_a_'+setting)
            b, b_den = fetch('singles_b_'+setting)
            c, c_den = fetch('coinc_'+setting)
            sideband, side_den = fetch('sideband_'+setting)
            if not all(torch.equal(n_emit, x)
                       for x in (a_den,b_den,c_den,side_den)):
                raise ValueError('E91 inconsistent emission exposures')
            if not bool(((c<=a)&(c<=b)&(a+b-c<=n_emit)).all()):
                raise ValueError('E91 impossible singles/coincidence counts')
            contingency = torch.stack((c,a-c,b-c,n_emit-a-b+c),-1)
            detector_loss = detector_loss + _multinomial_nll(
                contingency,predicted['detector_categories'])
            sideband_loss = sideband_loss + _poisson_nll(
                sideband,n_emit*predicted['accidental_rate'])
            outcomes = torch.stack([fetch('out_'+setting+'_'+suffix)[0]
                                    for suffix in ('pp','pm','mp','mm')],-1)
            if not torch.equal(outcomes.sum(-1),c):
                raise ValueError('E91 outcome counts inconsistent with coincidence count')
            quantum_loss = quantum_loss + _multinomial_nll(
                outcomes,predicted['joint'][...,j,:])
            exposures = exposures + n_emit
        loss = (quantum_loss + detection_weight*detector_loss
                + accidentals_weight*sideband_loss)
        opportunities = exposures.clamp_min(1)
    else:
        raise ValueError('Unknown protocol '+protocol)
    return loss[valid].sum()/opportunities[valid].sum().clamp_min(1)


class DualHeadMonitorV5(DualHeadMonitor):
    def __init__(self,protocol,n_features,hidden=24,*,ctrl_weight=1.0,
                 detection_weight=1.0,accidentals_weight=1.0):
        super().__init__(protocol,n_features,hidden)
        self.honest_forecast = HonestCountForecasterV5(protocol,n_features,hidden)
        self.ctrl_weight = float(ctrl_weight)
        self.detection_weight = float(detection_weight)
        self.accidentals_weight = float(accidentals_weight)

    def forward(self,num,den,names,labels=None,physics_weight=0.0):
        rates=(num/den.clamp_min(1)).clamp(0,1)
        mask=den>0
        features=torch.cat((rates*mask,mask.to(rates.dtype)),-1)
        hidden,_=self.encoder(features)
        logits=self.classifier(hidden.mean(1)).squeeze(-1)
        out={'logits':logits}
        if labels is not None:
            aux=logits.sum()*0
            if physics_weight>0:
                previous=torch.cat((torch.zeros_like(hidden[:,:1]),hidden[:,:-1]),1)
                pred=self.honest_forecast(rates,mask,encoded_hidden=previous)
                aux=honest_measurement_nll_v5(
                    self.protocol,pred,num,den,names,labels==0,
                    ctrl_weight=self.ctrl_weight,detection_weight=self.detection_weight,
                    accidentals_weight=self.accidentals_weight)
            classification=F.binary_cross_entropy_with_logits(logits,labels.float())
            out.update(classification_loss=classification,physics_loss=aux,
                       loss=classification+float(physics_weight)*aux)
        return out
