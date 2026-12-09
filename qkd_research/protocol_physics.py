"""Protocol-specific, measured-observable QKD constraints (research v0.3).

No simulator oracle: all physical inputs must come from actual measured feature
channels (and public choices such as decoy intensities). Never apply a
Werner-state honest-channel loss to a labelled attacked sample. Model fidelity
must be checked on an independent honest validation cohort before enabling.

This module does NOT certify QKD security or estimate a finite-key bound.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TSIRELSON = 2.0 * math.sqrt(2.0)


def werner_expectations(visibility):
    """Ideal two-qubit Werner mixture and fixed optimal CHSH directions."""
    return 0.5 * (1.0 - visibility), TSIRELSON * visibility


def chsh_from_correlators(correlations, signs=(1, 1, 1, -1)):
    if correlations.shape[-1] != 4:
        raise ValueError('Four setting-pair correlations required')
    if torch.is_tensor(correlations):
        return (correlations * correlations.new_tensor(signs)).sum(-1)
    return (np.asarray(correlations) * np.asarray(signs)).sum(-1)


def chsh_variance_from_counts(correlations, counts):
    """Plug-in variance assuming independent, unbiased ±1 measurements per setting.

    Not valid as a device-independent confidence bound, and not applicable if
    setting counts/correlations are unavailable or there is temporal drift.
    """
    if correlations.shape != counts.shape or correlations.shape[-1] != 4:
        raise ValueError('Need four matching correlations and support arrays')
    if torch.is_tensor(correlations):
        valid = (counts > 0).all(-1)
        variance = ((1.0-correlations.clamp(-1,1).square()) / counts.clamp_min(1)).sum(-1)
        return variance,valid
    c,n=np.asarray(correlations),np.asarray(counts)
    valid=(n>0).all(-1)
    return ((1-np.clip(c,-1,1)**2)/np.clip(n,1,None)).sum(-1),valid


def e91_werner_residual(qber, chsh, valid=None):
    """Difference between two empirical visibility estimators, NOT an Eve label.

    Assumptions: QBER measured in aligned singlet key settings, optimal-angle
    CHSH, isotropic Werner honest model, and sign convention known.
    """
    if torch.is_tensor(qber):
        r=chsh.abs()-TSIRELSON*(1-2*qber.clamp(0,.5))
        return r if valid is None else torch.where(valid,r,torch.zeros_like(r))
    q=np.asarray(qber);s=np.asarray(chsh)
    r=np.abs(s)-TSIRELSON*(1-2*np.clip(q,0,.5))
    return r if valid is None else np.where(valid,r,0)


def bb84_decoy_gain_consistency(gain_signal, gain_decoy, gain_vacuum, signal_mu, decoy_mu):
    """Residual from a simplified honest coherent-pulse click model.

    Q(mu) = 1 - (1-Y0) exp(-mu*eta); eta is inferred from *measured* signal
    and vacuum gains. Requires actually measured intensity-resolved gains and
    public intensities. Incompatible with an arbitrary detector model without
    separate calibration; does not itself prove an attack.
    """
    if not 0 < decoy_mu < signal_mu:
        raise ValueError('Require public intensity 0 < decoy < signal')
    if torch.is_tensor(gain_signal):
        y0=gain_vacuum.clamp(1e-9,1-1e-9)
        qs=torch.maximum(gain_signal.clamp(1e-9,1-1e-9),y0+1e-9).clamp(max=1-1e-9)
        eta=(-torch.log1p(-qs)+torch.log1p(-y0))/signal_mu
        target=1-(1-y0)*torch.exp(-decoy_mu*eta.clamp_min(0))
        return gain_decoy-target
    y0=np.clip(gain_vacuum,1e-9,1-1e-9)
    qs=np.clip(gain_signal,y0+1e-9,1-1e-9)
    eta=(-np.log1p(-qs)+np.log1p(-y0))/signal_mu
    target=1-(1-y0)*np.exp(-decoy_mu*np.maximum(eta,0))
    return np.asarray(gain_decoy)-target


def bkm07_roundtrip_transmission(eta_forward, eta_return):
    """Independent conditional photon survival probabilities for two legs.

    Bob's SIFT measurement/resend process may add efficiencies; this only
    describes channel transmission and MUST NOT be substituted for the full
    SIFT yield or two-way error probability.
    """
    return eta_forward*eta_return


def bkm07_xor_error(q_forward, q_return):
    """Effective bit error under *independent symmetric bit-flip channels*.

    This identity is invalid for correlated or basis-dependent quantum errors.
    """
    return q_forward+q_return-2*q_forward*q_return


@dataclass(frozen=True)
class PhysicsAvailability:
    protocol: str
    required: tuple[str,...]
    found: tuple[str,...]
    missing: tuple[str,...]
    enabled: bool
    reason: str


def available_physics(protocol, feature_names: Sequence[str], *, measured_counts=True):
    """Explicit metadata gate: never synthesize missing protocol observations."""
    requirements={
      'e91':('qber_key','chsh_S'),
      'bb84':('gain_mu','gain_nu','gain_vacuum'),
      'bkm07':('qber_zs','qber_zsr','qber_xc'),
    }
    if protocol not in requirements: raise ValueError('Unknown QKD protocol')
    needed=requirements[protocol]
    found=tuple(n for n in needed if n in feature_names)
    missing=tuple(n for n in needed if n not in feature_names)
    supported=(not missing) and bool(measured_counts)
    return PhysicsAvailability(protocol,needed,found,missing,supported,
        'Complete measured channels and verified supports required' if supported
        else 'Required measured channels or raw denominator supports missing')


class E91HonestWernerForecast(nn.Module):
    """Causal honest-only visibility predictor, not attack classifier.

    At t, predicts V_t from <= t-1 observations. Predicts QBER and |CHSH|
    through a single physical parameter; current measurements are only in
    the loss, not the predictor input. To allow a learned noise baseline,
    condition on observables from prior windows, never hidden simulator V.
    """
    def __init__(self,n_features:int,hidden:int=24):
        super().__init__()
        self.gru=nn.GRU(2*n_features,hidden,batch_first=True)
        self.visibility_head=nn.Linear(hidden,1)

    def forward(self,x,mask):
        if x.ndim!=3 or x.shape!=mask.shape:
            raise ValueError('Expected [session,window,feature] and matching mask')
        observed=torch.cat((x*mask,mask.float()),dim=-1)
        prior=torch.zeros_like(observed)
        prior[:,1:]=observed[:,:-1]
        h,_=self.gru(prior)
        v=1e-5+(1-2e-5)*torch.sigmoid(self.visibility_head(h)).squeeze(-1)
        q,s=werner_expectations(v)
        return dict(visibility=v,expected_qber=q,expected_abs_chsh=s)


def e91_honest_physics_loss(predictions, raw_x, mask, names, honest,
                            *, qber_support=None, chsh_variance=None,
                            chsh_scale=1.0, delta=1.0):
    """Joint likelihood-inspired loss for honest E91 windows only.

    QBER count: binomial per-observation cross entropy, with optional counts
    for weighting. CHSH: robust quadratic/HUBER likelihood surrogate; when
    per-setting correlations and counts exist, pass plug-in CHSH variance.
    If absent, the CHSH term is a calibrated empirical Huber objective, NOT an
    exact physical likelihood. The first window is deliberately excluded.
    """
    if 'qber_key' not in names or 'chsh_S' not in names:
        raise ValueError('E91 physics requires actual qber_key and chsh_S')
    iq=names.index('qber_key');is_=names.index('chsh_S')
    if raw_x.ndim!=3 or raw_x.shape!=mask.shape:
        raise ValueError('raw_x and mask must be matching [B,T,F] tensors')
    if honest.shape!=(len(raw_x),):raise ValueError('honest selector must be per session')
    q=raw_x[:,:,iq]
    s=raw_x[:,:,is_].abs()
    eligible=mask[:,:,iq].bool() & mask[:,:,is_].bool() & honest[:,None].bool()
    eligible[:,0]=False
    if not eligible.any():
        return predictions['expected_qber'].sum()*0
    p=predictions['expected_qber'].clamp(1e-6,1-1e-6)
    # Binary cross entropy from observed count fractions, normalized per count.
    ce=-(q.clamp(0,1)*p.log()+(1-q.clamp(0,1))*torch.log1p(-p))
    if qber_support is not None:
        if qber_support.shape!=q.shape:raise ValueError('QBER support shape mismatch')
        ce=ce * qber_support.clamp_min(0)
        ce=ce[eligible].sum()/qber_support[eligible].sum().clamp_min(1)
    else:
        ce=ce[eligible].mean()
    diff=s-predictions['expected_abs_chsh']
    if chsh_variance is not None:
        if chsh_variance.shape!=q.shape:raise ValueError('CHSH variance shape mismatch')
        diff=diff/torch.sqrt(chsh_variance.clamp_min(1e-4))
    robust=F.huber_loss(diff[eligible],torch.zeros_like(diff[eligible]),delta=delta)
    return ce+float(chsh_scale)*robust


def e91_instantaneous_likelihood_features(raw_x, mask, names):
    """Two non-oracle physics features; returns availability mask as well.

    The residual can distinguish an anisotropic disturbance from pure Werner
    visibility changes. It CANNOT distinguish identical density matrices.
    """
    if 'qber_key' not in names or 'chsh_S' not in names:
        raise ValueError('Missing measured E91 features')
    i,j=names.index('qber_key'),names.index('chsh_S')
    valid=mask[:,:,i].bool() & mask[:,:,j].bool()
    r=e91_werner_residual(raw_x[:,:,i],raw_x[:,:,j],valid)
    return torch.stack((r,r.abs()),-1),valid
