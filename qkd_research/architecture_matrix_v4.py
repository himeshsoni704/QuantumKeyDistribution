"""Resumable within-protocol neural/ROCKET benchmark for v0.4 *synthetic* counts.

Scientific boundary: not the 40-stage original cross-protocol matrix. It runs
within-protocol BB84/BKM07/E91 only; their native counters differ in semantics.
`timesnet_tiny` and `patchtst_tiny` are NOT canonical paper reproductions.
Rocket entries require the genuine installed `aeon` classifiers.

Strict split discipline: fit on train; select by val; alarm threshold from
honest cal_B only; report untouched test. Count support is optionally included
as train-standardised log denominators, never simulator-oracle parameters.
Completed model fits and evaluations are saved atomically for exact resumption.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from .dataset_v4 import ATTACKS, verify_protocol
from .time_series_registry import (NEURAL_MODELS, ROCKET_MODELS,
                                   get_neural_model, make_rocket, to_aeon_series)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False))
    os.replace(tmp,path)


def make_inputs(num,den,train_idx,schema):
    """Use only observable counts, with support normalised on TRAIN sessions."""
    if schema not in ('rates','rates_plus_support'):raise ValueError(schema)
    n=num.astype(np.float32,copy=False);d=den.astype(np.float32,copy=False)
    rates=np.divide(n,d,out=np.zeros_like(n),where=d>0)
    available=d>0
    if schema=='rates':return rates,available,{}
    support=np.log1p(d)
    # The true number of emitted/retained trials is itself observable and
    # informs uncertainty. Statistics are FIT ONLY ON TRAIN.
    train=support[train_idx]
    mean=train.mean(axis=(0,1),keepdims=True)
    std=np.maximum(train.std(axis=(0,1),keepdims=True),.1)
    normalized=np.clip((support-mean)/std,-10.,10.)
    values=np.concatenate([rates,normalized],axis=-1)
    masks=np.concatenate([available,np.ones_like(available)],axis=-1)
    prep={'log_support_mean':mean.ravel().tolist(),
          'log_support_std':std.ravel().tolist(),
          'support_normalization':'train-only; log1p; clipped at +/-10'}
    return values,masks,prep


def run_model(path,seed,modelname,epochs=100,device='cpu',input_schema='rates',
              checkpoint_dir=None,patience=10,batch_size=32,hidden=24):
    info=verify_protocol(path)
    path=Path(path)
    with np.load(path/'observations.npz',allow_pickle=False) as z:
        n=z['numerators'];d=z['denominators']
    names=json.loads((path/'feature_names.json').read_text())
    rows=pd.read_csv(path/'runs.csv')
    y=rows.label.to_numpy(dtype=np.int64)
    idx={s:np.flatnonzero(rows.split==s) for s in ('train','val','cal_B','test')}
    if not all(len(v)>0 for v in idx.values()):raise ValueError('Nonempty splits required')
    if len(np.unique(y[idx['train']]))!=2 or len(np.unique(y[idx['val']]))!=2:
        raise ValueError('Both labels required in train and validation')
    honest_cal=idx['cal_B'][y[idx['cal_B']]==0]
    if len(honest_cal)<2:raise ValueError('At least two honest calibration sessions required')
    x_np,m_np,prep=make_inputs(n,d,idx['train'],input_schema)
    ds_manifest=json.loads((path/'manifest.json').read_text())
    identity={'protocol':info['protocol'],'seed':int(seed),'model':modelname,
              'input_schema':input_schema,'epochs':epochs,'patience':patience,
              'batch_size':batch_size,'hidden':hidden,
              'dataset_sha256':ds_manifest['sha256'],
              'runner_sha256':sha256(Path(__file__)),
              'registry_sha256':sha256(Path(__file__).parent/'time_series_registry.py')}
    directory=Path(checkpoint_dir) if checkpoint_dir else None
    if directory:
        meta=directory/'result.json'
        if meta.is_file():
            saved=json.loads(meta.read_text())
            if saved.get('identity')!=identity:raise ValueError('Completed job differs: '+str(meta))
            print('REUSE',info['protocol'],seed,modelname,input_schema,flush=True)
            return saved['records']
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError('Partial job needs inspection, not silent overwrite: '+str(directory))
        directory.mkdir(parents=True,exist_ok=True)
    score=None;train_hist=[];selected_validation=None;trained=0
    if modelname in ROCKET_MODELS:
        model=make_rocket(modelname,seed)
        X=to_aeon_series(x_np,m_np)
        model.fit(X[idx['train']],y[idx['train']])
        # MiniRocket and MultiRocket are OFFICIAL aeon estimators; no substitutes.
        score=np.asarray(model.predict_proba(X)[:,1],dtype=np.float64)
        if directory:
            import joblib
            tmp=directory/'model.tmp.joblib';joblib.dump(model,tmp)
            os.replace(tmp,directory/'model.joblib')
    elif modelname in NEURAL_MODELS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(2)
        device=torch.device(device)
        x=torch.as_tensor(x_np,device=device)
        m=torch.as_tensor(m_np,device=device)
        yt=torch.as_tensor(y,dtype=torch.float32,device=device)
        model=get_neural_model(modelname,x.shape[-1],hidden=hidden).to(device)
        optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
        best=float('inf');best_weights=None;stale=0
        for epoch in range(epochs):
            model.train()
            order=np.random.default_rng(1000*seed+epoch).permutation(idx['train'])
            for part in np.array_split(order,max(1,int(np.ceil(len(order)/batch_size)))):
                optim.zero_grad(set_to_none=True)
                result=model(x[part],m[part]);loss=F.binary_cross_entropy_with_logits(result['logits'],yt[part])
                if result['recon_loss'] is not None:loss=loss+.03*result['recon_loss'].mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),4)
                optim.step()
            model.eval()
            with torch.no_grad():
                preds=model(x[idx['val']],m[idx['val']])
                val=float(F.binary_cross_entropy_with_logits(preds['logits'],yt[idx['val']]).item())
            train_hist.append({'epoch':epoch+1,'validation_bce':val})
            trained=epoch+1
            if val < best-1e-4:
                best=val;best_weights=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
            if stale>=patience:break
        if best_weights is None:raise RuntimeError('No selected validation checkpoint')
        model.load_state_dict(best_weights)
        model.eval();selected_validation=best
        # Evaluation can be batched to limit GPU memory on 60k-session data.
        scores=[]
        with torch.inference_mode():
            for part in np.array_split(np.arange(len(y)),max(1,int(np.ceil(len(y)/128)))):
                scores.append(torch.sigmoid(model(x[part],m[part])['logits']).cpu().numpy())
        score=np.concatenate(scores).astype(np.float64)
        if directory:
            temp=directory/'weights.tmp.pt'
            torch.save({k:v.detach().cpu() for k,v in best_weights.items()},temp)
            os.replace(temp,directory/'weights.pt')
            atomic_json(directory/'training_history.json',train_hist)
    else:raise ValueError('Unknown architecture '+modelname)
    test=idx['test'];actual=y[test]
    auroc=float(roc_auc_score(actual,score[test]))
    ap=float(average_precision_score(actual,score[test]))
    results=[]
    for far in (.01,.05):
        cutoff=float(np.quantile(score[honest_cal],1-far,method='higher'))
        decision=score[test]>cutoff
        results.append(dict(protocol=info['protocol'],seed=int(seed),model=modelname,
            input_schema=input_schema,feature_count=x_np.shape[-1],
            test_n=len(test),honest_test_n=int((actual==0).sum()),
            honest_cal_n=len(honest_cal),training_epochs=trained,
            selected_validation_bce=selected_validation,target_fpr=far,
            threshold=cutoff,auroc=auroc,average_precision=ap,
            macro_f1=float(f1_score(actual,decision,average='macro',zero_division=0)),
            attack_recall=float(decision[actual==1].mean()),
            observed_fpr=float(decision[actual==0].mean())))
    if directory:
        atomic_json(directory/'result.json',{'identity':identity,'preprocessing':prep,
                                           'records':results,'status':'completed'})
    print('DONE',info['protocol'],seed,modelname,input_schema,flush=True)
    return results


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--protocols',nargs='+',choices=list(ATTACKS),default=list(ATTACKS))
    p.add_argument('--models',nargs='+',default=list(NEURAL_MODELS))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--hidden',type=int,default=24)
    p.add_argument('--input-schemas',nargs='+',choices=['rates','rates_plus_support'],default=['rates','rates_plus_support'])
    p.add_argument('--device',default='cpu')
    a=p.parse_args(argv)
    if a.epochs<1 or a.patience<1 or a.batch_size<1:raise ValueError('Positive training budget required')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with (out/'queue.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('A benchmark already owns output queue')
        records=[]
        for seed in a.seeds:
            for protocol in a.protocols:
                dataset=Path(a.data)/f'seed{seed:02d}'/protocol
                for schema in a.input_schemas:
                    for model in a.models:
                        job=out/'jobs'/f'seed{seed:02d}'/protocol/schema/model
                        records+=run_model(dataset,seed,model,epochs=a.epochs,
                            device=a.device,input_schema=schema,checkpoint_dir=job,
                            patience=a.patience,batch_size=a.batch_size,hidden=a.hidden)
                        pd.DataFrame(records).to_csv(out/'results.partial.csv',index=False)
        frame=pd.DataFrame(records)
        frame.to_csv(out/'results.csv',index=False)
        frame.groupby(['protocol','model','input_schema','target_fpr'],as_index=False).agg(
            seeds=('seed','nunique'),auroc_mean=('auroc','mean'),auroc_std=('auroc','std'),
            mean_macro_f1=('macro_f1','mean'),mean_attack_recall=('attack_recall','mean'),
            mean_false_alarm=('observed_fpr','mean'),honest_test_n_mean=('honest_test_n','mean'),
            honest_cal_n_mean=('honest_cal_n','mean')).to_csv(out/'summary.csv',index=False)
        atomic_json(out/'manifest.json',dict(models=a.models,seeds=a.seeds,protocols=a.protocols,
            schemas=a.input_schemas,epochs=a.epochs,
            warning='Synthetic data; tiny pilots do not certify nominal false-alarm limits',
            architecture='v0.3 compact implementations, NOT canonical TimesNet/PatchTST'))


if __name__=='__main__':main()
