"""Independent CONTROLLED BB84/BKM07 observability studies, not original simulator.

BB84: legitimate attenuation eta' is set so the clean signal intensity
mu has exactly the same click probability as a simplified PNS channel at
eta; compare signal-only with separately measured decoy/vacuum yields.
PNS toy: Eve blocks single photons and keeps one photon from multi-photon
pulses on attacked fraction. Does not model source flaws or an adversary
optimally compensating loss. It is a physics-consistent *restricted attack*.

BKM07: benign symmetric independent Z-bit flips are chosen to yield the
same round-trip key QBER as a forward-only disturbance. This is a simple
BSC model, not the full semi-quantum CPTP simulator. Forward / return
monitor statistics then discriminate while aggregate key QBER cannot.

Both test matched nuisance conditions, no oracle parameters supplied to
classifiers, independent shot noise, and source-train-only scaling.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,f1_score
from .diagnostics import honest_cutoff


def coherent_gain(mu,eta,y0):
    return 1.0-(1.0-y0)*np.exp(-eta*mu)


def pns_gain(mu,eta,y0,f):
    """Restricted PNS: n=1 blocked, n>=2 Eve retains one on fraction f."""
    if np.any(np.asarray(eta)<0):raise ValueError('negative channel transmission')
    p=mu*np.exp(-mu)  # Poisson P(n=1); recurrence below begins at n=2.
    mix=np.zeros_like(np.asarray(eta),dtype=float)
    for n in range(2,24):
        p=p*mu/n
        mix+=p*(1-(1-np.asarray(eta))**(n-1))
    # On attacked pulses, background clicks still have probability Y0.
    acted=y0+(1-y0)*mix
    return (1-f)*coherent_gain(mu,eta,y0)+f*acted


def bb84_toy(seed,n=3000,signal_mu=.5,decoy_mu=.1,shots=3000):
    rng=np.random.default_rng(seed)
    eta=rng.uniform(.05,.35,size=n)
    y0=rng.uniform(0.00005,.001,size=n)
    strength=rng.uniform(.08,.45,size=n)
    q_signal=pns_gain(signal_mu,eta,y0,strength)
    # Matched benign attenuation makes signal gain equal, *exactly*.
    eta_benign=-np.log(np.maximum(1-q_signal,1e-9)/(1-y0))/signal_mu
    if (eta_benign<0).any():raise AssertionError('Restricted model should not require negative attenuation')
    q_benign=np.stack([coherent_gain(mu,eta_benign,y0)
                       for mu in (signal_mu,decoy_mu,0)],-1)
    q_pns=np.stack([pns_gain(mu,eta,y0,strength)
                    for mu in (signal_mu,decoy_mu,0)],-1)
    assert np.allclose(q_benign[:,0],q_pns[:,0],atol=1e-10)
    return {name:rng.binomial(shots,np.clip(prob,0,1))/shots
            for name,prob in [('honest_attenuation',q_benign),('restricted_pns',q_pns)]}


def bkm07_toy(seed,n=3000,comparisons=600):
    rng=np.random.default_rng(seed)
    qf=rng.uniform(.01,.09,size=n)
    qr=rng.uniform(.01,.09,size=n)
    attack=rng.uniform(.008,.12,size=n)
    # Forward-only attack flip rate composes with ordinary forward noise.
    fwd=qf+attack*(1-2*qf)
    target_key=fwd+qr-2*fwd*qr
    # Symmetric benign two-leg noise solves 2q(1-q)=target_key.
    symmetric=.5*(1-np.sqrt(np.maximum(1-2*target_key,0)))
    benign=np.column_stack([target_key,symmetric,symmetric,
                            symmetric+symmetric-2*symmetric*symmetric])
    affected=np.column_stack([target_key,fwd,qr,
                              fwd+qr-2*fwd*qr])
    return {name:rng.binomial(comparisons,np.clip(prob,0,1))/comparisons
            for name,prob in [('honest_symmetric_noise',benign),('asymmetric_forward_attack',affected)]}


def run_comparison(seed,kind,n,shots):
    if kind=='bb84':
        v=bb84_toy(seed,n,shots=shots)
        honest='honest_attenuation';attack='restricted_pns'
        groups={'signal_gain_only':[0],'signal_decoy':[0,1],
                'signal_decoy_vacuum':[0,1,2]}
    elif kind=='bkm07':
        v=bkm07_toy(seed,n,comparisons=shots)
        honest='honest_symmetric_noise';attack='asymmetric_forward_attack'
        groups={'key_qber_only':[0],'separate_forward_return':[1,2],
                'all_observations':[0,1,2,3]}
    else:raise ValueError(kind)
    rng=np.random.default_rng(1000+seed)
    order=rng.permutation(n)
    train=order[:int(.6*n)];val=order[int(.6*n):int(.8*n)];test=order[int(.8*n):]
    result=[]
    for group,cols in groups.items():
        x=np.vstack((v[honest][train][:,cols],v[attack][train][:,cols]))
        y=np.r_[np.zeros(len(train)),np.ones(len(train))]
        a=v[honest][val][:,cols]
        z=np.vstack((v[honest][test][:,cols],v[attack][test][:,cols]))
        labels=np.r_[np.zeros(len(test)),np.ones(len(test))]
        normalizer=StandardScaler().fit(x)
        model=LogisticRegression(random_state=seed,max_iter=1000).fit(normalizer.transform(x),y)
        calibrate=model.predict_proba(normalizer.transform(a))[:,1]
        p=model.predict_proba(normalizer.transform(z))[:,1]
        for fpr in (.01,.05):
            cutoff=honest_cutoff(calibrate,fpr)
            detected=p>cutoff
            result.append(dict(protocol=kind,seed=seed,comparison=honest+' vs '+attack,
                feature_set=group,target_fpr=fpr,auroc=float(roc_auc_score(labels,p)),
                attack_recall=float(detected[labels==1].mean()),
                observed_fpr=float(detected[labels==0].mean()),
                macro_f1=float(f1_score(labels,detected,average='macro',zero_division=0)),
                nuisance_matched='signal gain' if kind=='bb84' else 'round-trip key QBER',
                model='logistic',train_groups=len(train),test_groups=len(test)))
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='out_qkd_physics_v3/controlled')
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4])
    p.add_argument('--pairs',type=int,default=3000)
    p.add_argument('--bb84-intensity-shots',type=int,default=3000)
    p.add_argument('--bkm07-comparisons',type=int,default=600)
    a=p.parse_args(argv)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for protocol in ('bb84','bkm07'):
        for seed in a.seeds:
            shots=a.bb84_intensity_shots if protocol=='bb84' else a.bkm07_comparisons
            rows.extend(run_comparison(seed,protocol,a.pairs,shots))
            print(f'Completed controlled toy {protocol}, seed {seed}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'results.csv',index=False)
    summary=df.groupby(['protocol','feature_set','target_fpr'],as_index=False).agg(
        seeds=('seed','nunique'),auroc_mean=('auroc','mean'),auroc_std=('auroc','std'),
        recall_mean=('attack_recall','mean'),observed_fpr_mean=('observed_fpr','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(
        study='Versioned restricted physics experiments, NOT historical BB84/BKM07 simulator or deployment',
        paired_nuisance='Matched signal gain for BB84 PNS-vs-attenuation; matched key QBER for BKM07 asym-vs-symmetric',
        seeds=a.seeds,pairs=a.pairs,
        parameters=dict(bb84_shots_per_intensity=a.bb84_intensity_shots,
                        bkm07_comparisons=a.bkm07_comparisons),
        excluded_features=['eta','distance','attack_strength','attack_label','per-session oracle channel conditions']
    ),indent=2))
    print(summary.round(4).to_string(index=False))

if __name__=='__main__':main()
