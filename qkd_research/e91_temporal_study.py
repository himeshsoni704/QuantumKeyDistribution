"""Controlled 16-window E91 neural ablation; NOT the original QKD dataset.

A pair of density-matrix-equivalent honest/depolarizing distributions is an
identifiability control. A phase-flip channel yields measurable anisotropy.
The predeclared comparison tests GRU/TCN against a TCN with an honest-only,
causal Werner QBER+CHSH forecasting loss. All predictions use measured data.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from qkd_transfer.features import Preprocessor
from .diagnostics import honest_cutoff,stats_at_threshold
from .e91_paired_study import expected_correlators
from .expanded_architectures import fit_neural,model_score
from .time_series_registry import get_neural_model

NAMES=['qber_key','chsh_S','E00','E01','E10','E11']


def toy_sequences(seed,n=700,windows=16,key_pairs=64,setting_pairs=32,strength_min=.04,strength_max=.25):
    rng=np.random.default_rng(seed)
    v0=rng.uniform(.86,.99,size=n)
    p=rng.uniform(strength_min,strength_max,size=n)
    eff=v0*(1-p)
    draws={}
    for attack,(v,flip,kvis) in {
      'honest':(eff,np.zeros(n),eff),
      'matched_depolarizing_attack':(eff,np.zeros(n),eff),
      'phase_flip_attack':(v0,p,v0)
    }.items():
        E=expected_correlators(v,flip)
        prob=(1+E)/2
        outcome=rng.binomial(setting_pairs,prob[:,None,:],size=(n,windows,4))
        corr=2*outcome/setting_pairs-1
        chsh=corr[:,:,0]+corr[:,:,1]+corr[:,:,2]-corr[:,:,3]
        q=rng.binomial(key_pairs,.5*(1-kvis)[:,None],size=(n,windows))/key_pairs
        obs=np.concatenate((q[...,None],chsh[...,None],corr),-1).astype('float32')
        draws[attack]=obs
    return draws


def tuple_of(x,labels,start=0):
    m=np.ones_like(x,dtype=bool)
    n=len(x)
    return x,m,np.asarray(labels,dtype=int),np.array([f'e91:{start+i}' for i in range(n)]),np.array(['e91']*n),NAMES


def train_trial(seed,n,epochs,device,strength_min=.04,strength_max=.25):
    torch.set_num_threads(min(2,torch.get_num_threads()))
    raw=toy_sequences(seed,n=n,strength_min=strength_min,strength_max=strength_max)
    order=np.random.default_rng(10_000+seed).permutation(n)
    train=order[:int(.6*n)];val=order[int(.6*n):int(.8*n)];test=order[int(.8*n):]
    def dataset(ids,attack):
        xx=np.concatenate((raw['honest'][ids],raw[attack][ids]),0)
        yy=np.r_[np.zeros(len(ids),int),np.ones(len(ids),int)]
        return tuple_of(xx,yy)
    tr=dataset(train,'phase_flip_attack')
    va=dataset(val,'phase_flip_attack')
    te=dataset(test,'phase_flip_attack')
    equiv=dataset(test,'matched_depolarizing_attack')
    norm=Preprocessor.fit(tr[0],tr[1],tr[3],tr[-1])
    history=[];scores=[]
    for name,backbone,lambda_phys in [
        ('gru','gru',0.0),('tcn','tcn',0.0),('tcn_werner_gate','tcn',1e-12),
        ('tcn_werner_honest_loss','tcn',0.1)]:
        torch.manual_seed(seed)
        net=get_neural_model(backbone,len(NAMES),hidden=24)
        model,h=fit_neural(net,tr,va,norm,device=device,seed=seed,
                 epochs=epochs,patience=max(3,epochs//3),lr=0.001,
                 e91_weight=lambda_phys)
        cv=model_score(model,backbone,va,norm,device)
        normal=cv[va[2]==0]
        for target,data in [('phase_flip',te),('matched_depolarization',equiv)]:
            pred=model_score(model,backbone,data,norm,device)
            auc=float(roc_auc_score(data[2],pred))
            for fpr in (.01,.05):
                cutoff=honest_cutoff(normal,fpr)
                z=stats_at_threshold(data[2],pred,cutoff)
                scores.append(dict(seed=seed,model=name,attack=target,target_fpr=fpr,
                      epochs_trained=sum(v['phase']=='supervised' for v in h),
                      **z))
        history.extend([dict(seed=seed,model=name,**record) for record in h])
    return scores,history


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='out_qkd_physics_v3/e91_temporal')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--pairs',type=int,default=700)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--device',default='cpu')
    p.add_argument('--attack-min',type=float,default=.04)
    p.add_argument('--attack-max',type=float,default=.25)
    a=p.parse_args(argv)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];history=[]
    for seed in a.seeds:
        one,log=train_trial(seed,a.pairs,a.epochs,a.device,a.attack_min,a.attack_max)
        rows+=one;history+=log
        print(f'E91 controlled sequence ablation seed {seed} finished',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'results.csv',index=False)
    pd.DataFrame(history).to_csv(out/'histories.csv',index=False)
    agg=frame.groupby(['attack','model','target_fpr'],as_index=False).agg(
        seeds=('seed','nunique'),auroc_mean=('auroc','mean'),auroc_std=('auroc','std'),
        recall_mean=('attack_recall','mean'),fpr_mean=('honest_false_alarm_rate','mean'),
        macro_f1_mean=('macro_f1','mean'))
    agg.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(
      task='Toy E91 16-window phase-flip classification vs Werner honest; independent matched-depolarization negative control',
      dataset='NEW standalone controlled Bell-diagonal simulator, NOT original historical E91 data',
      seeds=a.seeds,nuisance_pairs_per_seed=a.pairs,epochs_cap=a.epochs,
      raw_observables=NAMES,attack_probability_range=[a.attack_min,a.attack_max],training='Honest-only Werner auxiliary loss trained on y=0; source train-only normalizer',
      selection='Fixed pre-declared neural configurations; source validation only; held-out nuisance pair splits'
    ),indent=2))
    print(agg.round(4).to_string(index=False))

if __name__=='__main__':main()
