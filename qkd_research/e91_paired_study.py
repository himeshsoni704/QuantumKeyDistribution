"""Versioned, controlled E91 *toy* quantum-state observability study.

This is NOT the historical E91 simulator, a hardware experiment, or an
independent benchmark of deployed security. It is a strictly specified
Bell-diagonal two-qubit model with legitimate visibility loss and two CPTP
attack channels, followed by finite-sample setting-pair measurements.

A pure depolarization attack maps rho_W(V0) -> rho_W(V0*(1-p)), exactly the
same state as an honest lower-visibility source. Even an oracle state
measurement cannot infer the cause. A local phase-flip channel on Bob's
half of the pair preserves key-basis Z correlations but affects X-dependent
Bell correlators; the joint QBER/CHSH relation can become inconsistent with
an isotropic Werner channel. No hidden nuisance/attack parameter is input.

Usage:
 python -m qkd_research.e91_paired_study --out out_qkd_physics_v3/e91_paired \
     --seeds 0 1 2 3 4 --pairs 3000 --pairs-per-setting 128 --key-pairs 256
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from .protocol_physics import TSIRELSON, e91_werner_residual

S2 = np.sqrt(2.0)


def expected_correlators(v, phase_flip=0.0):
    """Optimal XZ-plane CHSH settings for singlet & Bob's Z phase-flip channel.

    Settings A0=Z, A1=X, B0=(Z+X)/sqrt2, B1=(Z-X)/sqrt2.
    Correlators E00,E01,E10,E11; positive phase_flip p applies
    (1-p)rho + p(I tensor Z)rho(I tensor Z) and is CPTP for 0<=p<=1.
    """
    v=np.asarray(v,dtype=float)
    p=np.asarray(phase_flip,dtype=float)
    if np.any((v<0)|(v>1)) or np.any((p<0)|(p>1)):
        raise ValueError('Visibility and flip probability must lie in [0,1]')
    a=-v/S2
    b=-v*(1-2*p)/S2
    return np.stack(np.broadcast_arrays(a,a,b,-b),axis=-1)


def generate(seed,pairs=3000,pairs_per_setting=128,key_pairs=256):
    if pairs<10 or pairs_per_setting<1 or key_pairs<1:
        raise ValueError('At least 10 nuisance pairs and positive measurement counts required')
    rng=np.random.default_rng(seed)
    v0=rng.uniform(.86,.99,size=pairs)
    strength=rng.uniform(.04,.25,size=pairs)
    veff=v0*(1-strength)
    # These nuisance parameters are generated internally; never classifier inputs.
    options={
      'honest':(veff,np.zeros(pairs),veff),
      'matched_depolarizing_attack':(veff,np.zeros(pairs),veff),
      'phase_flip_attack':(v0,strength,v0),
    }
    rows={}
    for key,(state_v,flip,key_v) in options.items():
        corr=expected_correlators(state_v,flip)
        p_pos=np.clip((1+corr)/2,0,1)
        plus=rng.binomial(pairs_per_setting,p_pos)
        observed_corr=2*plus/pairs_per_setting-1
        # For singlet Z/Z key anti-correlations, errors are agreement events.
        q=np.asarray(.5*(1-key_v))
        err=rng.binomial(key_pairs,q)
        qhat=err/key_pairs
        s=observed_corr[:,0]+observed_corr[:,1]+observed_corr[:,2]-observed_corr[:,3]
        residual=e91_werner_residual(qhat,s)
        rows[key]=np.column_stack((qhat,np.abs(s),observed_corr,residual,np.abs(residual)))
    return rows


def cutoff_from_honest(scores, alpha):
    # Conservative finite-calibration threshold with strict '>' alarm.
    from .diagnostics import honest_cutoff
    return honest_cutoff(np.asarray(scores),alpha)


def experiment(seed,pairs,pairs_per_setting,key_pairs):
    d=generate(seed,pairs,pairs_per_setting,key_pairs)
    rng=np.random.default_rng(100000+seed)
    order=rng.permutation(pairs)
    n_train=int(pairs*.6);n_val=int(pairs*.2)
    train=order[:n_train];val=order[n_train:n_train+n_val];test=order[n_train+n_val:]
    groups={
      'qber_only':[0],
      'qber_chsh':[0,1],
      'four_correlators':[2,3,4,5],
      'qber_four_correlators':[0,2,3,4,5],
      'werner_residual':[6,7],
    }
    result=[]
    for attack in ('matched_depolarizing_attack','phase_flip_attack'):
        n=len(train)
        for features,cols in groups.items():
            xtrain=np.concatenate((d['honest'][train][:,cols],d[attack][train][:,cols]))
            ytrain=np.r_[np.zeros(n),np.ones(n)]
            xval=np.concatenate((d['honest'][val][:,cols],d[attack][val][:,cols]))
            yval=np.r_[np.zeros(len(val)),np.ones(len(val))]
            xtest=np.concatenate((d['honest'][test][:,cols],d[attack][test][:,cols]))
            ytest=np.r_[np.zeros(len(test)),np.ones(len(test))]
            scaling=StandardScaler().fit(xtrain)
            classifier=LogisticRegression(max_iter=500,random_state=seed)
            classifier.fit(scaling.transform(xtrain),ytrain)
            cs=classifier.predict_proba(scaling.transform(xval))[:,1]
            ts=classifier.predict_proba(scaling.transform(xtest))[:,1]
            auc=float(roc_auc_score(ytest,ts))
            for fpr in (.01,.05):
                threshold=cutoff_from_honest(cs[yval==0],fpr)
                pred=ts>threshold
                result.append(dict(seed=seed,attack=attack,feature_set=features,
                    classifier='logistic',target_fpr=fpr,auroc=auc,
                    macro_f1=float(f1_score(ytest,pred,average='macro',zero_division=0)),
                    attack_recall=float(pred[ytest==1].mean()),
                    observed_fpr=float(pred[ytest==0].mean()),
                    train_pairs=len(train),test_pairs=len(test),
                    pairs_per_setting=pairs_per_setting,key_pairs=key_pairs,
                    correct_physics='depolarizing attack exactly matched by lower honest Werner visibility; phase-flip = Bob Z channel'))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='out_qkd_physics_v3/e91_paired')
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4])
    parser.add_argument('--pairs',type=int,default=3000)
    parser.add_argument('--pairs-per-setting',type=int,default=128)
    parser.add_argument('--key-pairs',type=int,default=256)
    a=parser.parse_args(argv)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in a.seeds:
        rec=experiment(seed,a.pairs,a.pairs_per_setting,a.key_pairs)
        rows+=rec
        print(f'Completed analytical E91 toy run seed={seed}: {len(rec)} rows',flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(out/'results.csv',index=False)
    summary=result.groupby(['attack','feature_set','target_fpr','classifier'],as_index=False).agg(
        seeds=('seed','nunique'),auroc_mean=('auroc','mean'),auroc_std=('auroc','std'),
        recall_mean=('attack_recall','mean'),observed_fpr_mean=('observed_fpr','mean'),
        macro_f1_mean=('macro_f1','mean'))
    summary.to_csv(out/'summary.csv',index=False)
    (out/'study_manifest.json').write_text(json.dumps(dict(
        type='controlled mathematically specified toy E91 model, NOT original production simulator',
        seeds=a.seeds,nuisance_pairs_per_seed=a.pairs,
        pairs_per_chsh_setting=a.pairs_per_setting,key_pairs=a.key_pairs,
        sampling='grouped matched latent visibility with independent observed shot noise',
        phase_flip='CPTP Z on Bob with probability p; isotropic depolarizing indistinguishable from lower V',
        leakage_controls='V0, p and any oracle attack state excluded from model features',
        test_selection='predeclared feature subsets; all rows reported, not test-set winner selected'
    ),indent=2))
    print(summary.round(4).to_string(index=False))

if __name__=='__main__': main()
