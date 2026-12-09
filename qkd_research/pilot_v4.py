"""Measured-count pilot on independently seeded *synthetic* v4 cohorts.

Train/validation/calibration/test are pair-group disjoint. No oracle metadata
are loaded. 1% thresholds are unreliable with small cal_B honest sample size;
reported observed FPR and support must be interpreted separately.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,f1_score,average_precision_score,accuracy_score,brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch
from torch.nn import functional as F
from .dataset_v4 import ATTACKS,verify_protocol
from .count_likelihoods_v4 import DualHeadMonitor


def take_feature_columns(protocol,names,group):
    if group=='qber_only':
        if protocol=='bb84': wanted=['err_signal']
        elif protocol=='bkm07': wanted=['sift_key_err']
        else:wanted=['out_key_zz_pp','out_key_zz_mm','coinc_key_zz']
        ids=[names.index(k) for k in wanted]
    elif group=='all_measured':ids=list(range(len(names)))
    else:raise ValueError(group)
    return ids


def summaries(num,den,names,protocol,group):
    ids=take_feature_columns(protocol,names,group)
    n=num[:,:,ids].astype('float64');d=den[:,:,ids].astype('float64')
    m=d>0
    x=np.divide(n,d,out=np.zeros_like(n),where=m)
    count=m.sum(1).clip(1)
    mean=x.sum(1)/count
    maximum=np.max(np.where(m,x,-np.inf),axis=1)
    maximum=np.where(np.isfinite(maximum),maximum,0)
    variance=((x-mean[:,None,:])**2*m).sum(1)/count
    weights=np.log1p(d).sum(1)/count
    feats=np.concatenate([mean,variance**.5,maximum,weights,m.mean(1)],axis=1)
    labels=[]
    for stat in ('mean_rate','std_rate','max_rate','mean_logden','availability'):
        labels.extend(f'{stat}:{names[i]}' for i in ids)
    return feats,labels


def evaluate(y,score,threshold):
    pred=score>threshold
    honest=y==0;att=y!=0
    return dict(auroc=float(roc_auc_score(y,score)),ap=float(average_precision_score(y,score)),
        macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
        accuracy=float(accuracy_score(y,pred)),attack_recall=float(pred[att].mean()),
        observed_fpr=float(pred[honest].mean()),honest_n=int(honest.sum()),attacked_n=int(att.sum()))


def fit_classic(kind,x,y,seed):
    if kind=='logistic':m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1200,class_weight='balanced',random_state=seed))
    elif kind=='rf':m=RandomForestClassifier(n_estimators=130,max_depth=7,min_samples_leaf=2,class_weight='balanced',n_jobs=2,random_state=seed)
    elif kind=='svm':m=make_pipeline(StandardScaler(),SVC(C=1,gamma='scale',probability=True,class_weight='balanced',random_state=seed))
    elif kind=='isolation':m=IsolationForest(n_estimators=160,contamination='auto',random_state=seed,n_jobs=2)
    else:raise ValueError(kind)
    if kind=='isolation':
        m.fit(x[y==0]);return m,lambda z:-m.score_samples(z)
    m.fit(x,y)
    return m,lambda z:m.predict_proba(z)[:,1]


def fit_neural(protocol,names,num,den,y,splits,seed,physics_weight=0.,epochs=12):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    n=torch.tensor(num,dtype=torch.float32)
    d=torch.tensor(den,dtype=torch.float32)
    labels=torch.tensor(y,dtype=torch.float32)
    model=DualHeadMonitor(protocol,len(names),hidden=24)
    optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-3)
    train=splits['train'];val=splits['val']
    best=float('inf');best_state=None;stale=0
    for epoch in range(epochs):
        model.train()
        g=np.random.default_rng(seed*100+epoch).permutation(train)
        for ids in np.array_split(g,max(1,int(np.ceil(len(g)/32)))):
            optim.zero_grad()
            out=model(n[ids],d[ids],names,labels[ids],physics_weight)
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optim.step()
        model.eval()
        with torch.no_grad():
            pred=model(n[val],d[val],names,labels[val],physics_weight)
            val_loss=float(pred['classification_loss'])
        if val_loss<best-1e-4:
            best=val_loss;stale=0
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=5:break
    if best_state is not None:model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores=torch.sigmoid(model(n,d,names)['logits']).numpy()
    return scores,{'selected_val_classification_loss':best,'epochs_trained':epoch+1}


def run_one(path,seed,models=('logistic','rf','svm','isolation','gru','gru_phys'), *, shap_enabled=True, importance_enabled=True, neural_epochs=12):
    status=verify_protocol(path)
    protocol=status['protocol'];path=Path(path)
    with np.load(path/'observations.npz',allow_pickle=False) as f:
        num=f['numerators'];den=f['denominators']
    names=json.loads((path/'feature_names.json').read_text())
    runs=pd.read_csv(path/'runs.csv'); y=runs.label.to_numpy()
    splits={s:np.where(runs.split.to_numpy()==s)[0] for s in ('train','val','cal_A','cal_B','test','stress')}
    results=[];important=[];failures=[]
    for group in ('qber_only','all_measured'):
        x,feature_names=summaries(num,den,names,protocol,group)
        for kind in models:
            if kind in ('gru','gru_phys') and group=='qber_only':continue
            if kind in ('gru','gru_phys'):
                scores,training=fit_neural(protocol,names,num,den,y,splits,seed,
                                           physics_weight=.12 if kind=='gru_phys' else 0.,epochs=neural_epochs)
            else:
                model,fn=fit_classic(kind,x[splits['train']],y[splits['train']],seed)
                scores=fn(x);training={}
                if kind=='rf' and group=='all_measured' and importance_enabled:
                    # Held-out validation *only* (not test) for permutation analysis.
                    val=splits['val'];
                    p=permutation_importance(model,x[val],y[val],n_repeats=4,random_state=seed,
                                             scoring='roc_auc',n_jobs=1)
                    importance=np.argsort(-p.importances_mean)[:12]
                    important.extend(dict(protocol=protocol,seed=seed,method='permutation_val_auc',
                        feature=feature_names[j],importance=float(p.importances_mean[j])) for j in importance)
                    if seed==0 and shap_enabled:
                        try:
                            import shap
                            # SHAP uses *validation* samples, as a diagnostic not train selection.
                            vals=shap.TreeExplainer(model).shap_values(x[val]);
                            if isinstance(vals,list): vals=vals[-1]
                            vals=np.asarray(vals)
                            if vals.ndim==3: vals=vals[:,:,1]
                            contribution=np.abs(vals).mean(0)
                            important.extend(dict(protocol=protocol,seed=seed,method='shap_val_mean_abs',
                                feature=feature_names[j],importance=float(contribution[j]))
                                for j in np.argsort(-contribution)[:12])
                        except Exception as error:
                            failures.append(dict(protocol=protocol,seed=seed,stage='shap',
                                                 reason=type(error).__name__+': '+str(error)[:180]))
            honest_cal=splits['cal_B'][y[splits['cal_B']]==0]
            for nominal_far in (.01,.05):
                # Empirical conformal-like quantile, but no finite-sample FAR guarantee.
                cutoff=float(np.quantile(scores[honest_cal],1-nominal_far,method='higher'))
                for split in ('test','stress'):
                    ix=splits[split]
                    if len(ix)==0 or len(np.unique(y[ix]))<2:continue
                    m=evaluate(y[ix],scores[ix],cutoff)
                    results.append(dict(protocol=protocol,seed=seed,feature_group=group,model=kind,
                                        target_fpr=nominal_far,split=split,threshold=cutoff,
                                        train_n=len(splits['train']),cal_honest_n=len(honest_cal),
                                        **m,**training))
                    if split=='test' and nominal_far==.05:
                        for family in sorted(runs.attack_family.unique()):
                            if family=='honest':continue
                            ids=ix[(runs.attack_family.to_numpy()[ix]==family)]
                            if not len(ids):continue
                            failures.append(dict(protocol=protocol,seed=seed,stage='attack_family',
                                model=kind,features=group,attack_family=family,
                                count=len(ids),recall=float((scores[ids]>cutoff).mean())))
    return results,important,failures


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--skip-neural',action='store_true')
    p.add_argument('--skip-shap',action='store_true')
    p.add_argument('--skip-importance',action='store_true')
    p.add_argument('--neural-epochs',type=int,default=12)
    args=p.parse_args(argv)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    models=['logistic','rf','svm','isolation']
    if not args.skip_neural:models+=['gru','gru_phys']
    results=[];importance=[];details=[]
    for s in args.seeds:
        for protocol in ATTACKS:
            path=Path(args.data)/f'seed{s:02d}'/protocol
            r,imp,d=run_one(path,s,models,shap_enabled=not args.skip_shap,importance_enabled=not args.skip_importance,neural_epochs=args.neural_epochs)
            results+=r;importance+=imp;details+=d
            pd.DataFrame(results).to_csv(out/'results.partial.csv',index=False)
            print('COMPLETED',protocol,'seed',s,len(r),'metric rows',flush=True)
    f=pd.DataFrame(results)
    f.to_csv(out/'results.csv',index=False)
    f.groupby(['protocol','split','feature_group','model','target_fpr'],as_index=False).agg(
        seeds=('seed','nunique'),auroc_mean=('auroc','mean'),auroc_std=('auroc','std'),
        macro_f1_mean=('macro_f1','mean'),recall_mean=('attack_recall','mean'),
        observed_fpr_mean=('observed_fpr','mean'),honest_n_mean=('honest_n','mean')
        ).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(importance).to_csv(out/'feature_importance.csv',index=False)
    pd.DataFrame(details).to_csv(out/'attack_and_diagnostics.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(
      data='versioned synthetic count measurements, not actual hardware records',
      seeds=args.seeds,models=models,calibration='cal_B honest-only',
      warning='Tiny cal_B support cannot guarantee 1% or 5% population FAR; not a reliable security alarm.'
    ),indent=2))
    print('SAVED',out/'summary.csv')

if __name__=='__main__':main()
