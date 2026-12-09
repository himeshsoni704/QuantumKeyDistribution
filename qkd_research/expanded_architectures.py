"""Additive full architecture benchmark, using ORIGINAL QKD arrays and splits.

Runs 12 explicit neural models + exact `aeon` MiniRocket and MultiRocket,
with strict, source-calibrated within / pairwise / LOPO / joint evaluations.
Native `full` and `specific` inputs are within-protocol only; `common`,
`common_support`, `shared_observables` are portable. The historical suite
and multibranch v0.2 are independent controls, never overwritten.

TimesNet/PatchTST implementations are documented *tiny approximations*, not
canonical reproductions. No oracle nuisance parameters are ever used.

E91 physics head only activates when BOTH qber_key and chsh_S are genuine
measured features. Missing channels are logged and never synthesized.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier,IsolationForest
from sklearn.svm import SVC
from qkd_transfer.data import load_runs,sha256
from qkd_transfer.features import Preprocessor,features,summaries
from .diagnostics import honest_cutoff,stats_at_threshold
from .physics_benchmark import PROTOCOLS,PORTABLE,NATIVE,cases,collect,subset_training,reproducible
from .time_series_registry import NEURAL_MODELS,ROCKET_MODELS,get_neural_model,make_rocket,to_aeon_series
from .physics_augmented import PhysicsAugmentedDetector,training_loss

CLASSICAL=('logistic','rf','boosting','svm','isolation_forest')
ALL_MODELS=CLASSICAL+ROCKET_MODELS+NEURAL_MODELS


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(data,indent=2,sort_keys=True,default=str))
    os.replace(temp,path)


def get_classical(name,seed):
    if name=='logistic':return LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed)
    if name=='rf':return RandomForestClassifier(n_estimators=200,min_samples_leaf=3,
                                                 class_weight='balanced',random_state=seed,n_jobs=2)
    if name=='boosting':return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=seed)
    if name=='svm':return SVC(C=1,kernel='rbf',class_weight='balanced',probability=True,random_state=seed)
    if name=='isolation_forest':return IsolationForest(n_estimators=200,random_state=seed,n_jobs=2)
    if name in ROCKET_MODELS:return make_rocket(name,seed)
    raise ValueError(name)


def pretrain_ae(net,train,val,*,device,seed,epochs=15,patience=5,lr=.001):
    assert net.name in ('ae','dae')
    x,m,y=train[:3];vx,vm,vy=val[:3]
    ids=np.flatnonzero(y==0);vid=np.flatnonzero(vy==0)
    if not len(ids) or not len(vid):raise ValueError('Honest source train and validation needed')
    net.to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=lr)
    best=float('inf');best_state=None;stale=0;history=[]
    for ep in range(epochs):
        net.train()
        for batch in np.array_split(np.random.default_rng(seed+ep).permutation(ids),
                       max(1,math.ceil(len(ids)/64))):
            a=torch.as_tensor(x[batch],device=device)
            mask=torch.as_tensor(m[batch],device=device)
            if net.name=='dae':
                source=a+0.10*torch.randn_like(a)*mask
            else:source=a
            out=net(source,mask)
            opt.zero_grad();loss=out['recon_loss'].mean();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        net.eval();v=0
        with torch.inference_mode():
            for batch in np.array_split(vid,max(1,math.ceil(len(vid)/128))):
                valout=net(torch.as_tensor(vx[batch],device=device),
                           torch.as_tensor(vm[batch],device=device))
                v+=float(valout['recon_loss'].mean())*len(batch)
        v/=len(vid)
        history.append(dict(epoch=ep+1,phase='honest_ae',validation_loss=v))
        if v<best-1e-5:
            best=v;stale=0;best_state={k:t.detach().cpu().clone() for k,t in net.state_dict().items()}
        else:stale+=1
        if stale>=patience:break
    net.cpu().load_state_dict(best_state)
    return history


def fit_neural(net,train,val,norm,*,device,seed,epochs,patience,lr,
               e91_weight=0.0,adaptation=None):
    """Train from scratch or adapt an initialized network on target train subset.

    Validation is from the source protocols, including for few-shot target
    adaptation; no target validation or target honest calibration is used.
    """
    reproducible(seed)
    x,m,y,_,protocols,names=train
    vx,vm,vy,_,vprotos,_=val
    if not (len(np.unique(y))==2 and len(np.unique(vy))==2):
        raise ValueError('Both honest and attacked needed in source train and val')
    history=[]
    if adaptation is None and net.name in ('ae','dae'):
        history=pretrain_ae(net,train,val,device=device,seed=seed,epochs=min(15,epochs),lr=lr)
    if adaptation=='head_only':
        for p in net.parameters():p.requires_grad=False
        for p in net.head.parameters():p.requires_grad=True
    else:
        for p in net.parameters():p.requires_grad=True
    wrapped=None
    if e91_weight>0 and adaptation is None and (protocols=='e91').all() and \
       {'qber_key','chsh_S'}<=set(names):
        wrapped=PhysicsAugmentedDetector(net,len(names),names,protocol='e91',physics_weight=e91_weight)
        for p in wrapped.parameters():p.requires_grad=True
    model=wrapped if wrapped is not None else net
    model.to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
    best=float('inf');state=None;stale=0

    def forward_batch(indices,data,normalized,training=False):
        x0,mask,y0,_,p,_=data
        a=torch.as_tensor(normalized[indices],device=device)
        b=torch.as_tensor(mask[indices],device=device)
        targets=torch.as_tensor(y0[indices],device=device,dtype=torch.float32)
        if wrapped is None:return model(a,b),targets
        raw=torch.as_tensor(x0[indices],device=device)
        return model(a,b,p[indices].tolist(),x_raw=raw,y=targets if training else None),targets

    # `train` and `val` contain the original unnormalised observed features;
    # `norm.transform` feeds only the classification backbone.
    nx=norm.transform(x,m);nv=norm.transform(vx,vm)
    for ep in range(epochs):
        model.train()
        idx=np.random.default_rng(seed+ep).permutation(len(y))
        for batch in np.array_split(idx,max(1,math.ceil(len(idx)/32))):
            output,targets=forward_batch(batch,train,nx,True)
            weight=float(e91_weight) if wrapped is not None else 0.0
            loss=training_loss(output,targets,aux_weight=weight,
                               recon_weight=.1 if net.name in ('ae','dae') else 0)
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5)
            optimizer.step()
        model.eval();vsum=0.
        with torch.inference_mode():
            for batch in np.array_split(np.arange(len(vy)),max(1,math.ceil(len(vy)/64))):
                output,targets=forward_batch(batch,val,nv,False)
                vsum+=float(torch.nn.functional.binary_cross_entropy_with_logits(output['logits'],targets))*len(batch)
        score=vsum/max(1,len(vy))
        history.append(dict(epoch=ep+1,phase='supervised',validation_bce=score))
        if score<best-1e-4:
            best=score;state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()};stale=0
        else:stale+=1
        if patience and stale>=patience:break
    if state is None:raise RuntimeError('No selected checkpoint')
    model.cpu().load_state_dict(state)
    return model,history


def model_score(model,name,tuple_,norm,device,*,batch=128):
    x,m,_,_,protocols,names=tuple_
    normed=norm.transform(x,m)
    if name in CLASSICAL:
        mat=summaries(normed,m)
        if name=='isolation_forest':return -model.score_samples(mat)
        return model.predict_proba(mat)[:,1]
    if name in ROCKET_MODELS:
        q=to_aeon_series(normed,m)
        if hasattr(model,'predict_proba'):
            classes=list(model.classes_)
            return model.predict_proba(q)[:,classes.index(1)]
        return model.decision_function(q)
    model.to(device).eval()
    z=[]
    with torch.inference_mode():
        for idx in np.array_split(np.arange(len(x)),max(1,math.ceil(len(x)/batch))):
            a=torch.as_tensor(normed[idx],device=device)
            b=torch.as_tensor(m[idx],device=device)
            if isinstance(model,PhysicsAugmentedDetector):
                out=model(a,b,protocols[idx].tolist(),x_raw=torch.as_tensor(x[idx],device=device))
            else:out=model(a,b)
            z.append(torch.sigmoid(out['logits']).cpu().numpy())
    return np.concatenate(z) if z else np.empty(0)


def fit_any(name,train,val,norm,source,seed,args):
    reproducible(seed)
    if name in NEURAL_MODELS:
        net=get_neural_model(name,len(train[-1]),hidden=args.hidden)
        return fit_neural(net,train,val,norm,device=args.device,seed=seed,
             epochs=args.epochs,patience=args.patience,lr=args.lr,e91_weight=args.e91_physics_loss_weight)
    model=get_classical(name,seed)
    x,m,y=train[:3]
    nx=norm.transform(x,m)
    if name in ROCKET_MODELS:
        model.fit(to_aeon_series(nx,m),y)
    elif name=='isolation_forest':model.fit(summaries(nx[y==0],m[y==0]))
    else:model.fit(summaries(nx,m),y)
    return model,[]


def evaluate(name,model,norm,data,source,target,schema,seed,regime,device,
             *,budget=None,adaptation=None,bootstrap=0,predictions_out=None):
    cal=collect(data,source,'cal_B',schema)
    tst=collect(data,(target,),'test',schema)
    cscore=model_score(model,name,cal,norm,device)
    tscore=model_score(model,name,tst,norm,device)
    y=tst[2];d=data[target];raw=d.labels[d.splits['test']]
    if predictions_out is not None:
        dest=Path(predictions_out)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_name(dest.stem+'.tmp.npz')
        np.savez_compressed(tmp,score=tscore,labels=y,original_labels=raw,
            groups=tst[3],calibration_scores=cscore,calibration_labels=cal[2])
        os.replace(tmp,dest)
    labels=['all']+[str(int(z)) for z in sorted(np.unique(raw)) if int(z)!=0]
    rows=[]
    for alpha in (.01,.05):
        cutoff=honest_cutoff(cscore[cal[2]==0],alpha)
        for attack in labels:
            ids=np.ones(len(y),dtype=bool) if attack=='all' else ((raw==0)|(raw==int(attack)))
            rec=stats_at_threshold(y[ids],tscore[ids],cutoff)
            ci={}
            if bootstrap:
                # Run-group bootstrap. One original independent run remains
                # the resampling unit; model initialisation seeds are NOT
                # falsely counted as independent dataset replications.
                rng=np.random.default_rng(seed+int(alpha*10000))
                group_values=tst[3][ids]
                unique=np.unique(group_values)
                members=[np.flatnonzero(group_values==g) for g in unique]
                measurements={'macro_f1':[],'attack_recall':[],'honest_false_alarm_rate':[]}
                for _ in range(bootstrap):
                    sample=np.concatenate([members[j] for j in rng.integers(len(unique),size=len(unique))])
                    z=stats_at_threshold(y[ids][sample],tscore[ids][sample],cutoff)
                    for metric,values in measurements.items():
                        if z[metric] is not None:values.append(z[metric])
                for metric,values in measurements.items():
                    if values:
                        low,high=np.quantile(values,[.025,.975])
                        ci[metric+'_ci95_low']=float(low)
                        ci[metric+'_ci95_high']=float(high)
            rows.append(dict(model=name,schema=schema,regime=regime,source='+'.join(source),
                target=target,seed=seed,attack_label=attack,target_fpr=alpha,
                threshold='infinity' if not np.isfinite(cutoff) else float(cutoff),
                budget_fraction=budget,adaptation=adaptation,
                target_validation_used=False,target_calibration_used=target in source,
                **rec,**ci))
    return rows


def run(args):
    data_root=Path(args.data_root).resolve()
    old=Path(args.original_matrix).resolve()
    root=Path(args.out).resolve()
    if data_root==root or root in data_root.parents or old==root or root in old.parents:
        raise ValueError('Output root cannot overwrite source datasets or historical matrix')
    if not args.plan and (old/'matrix.lock').exists():
        raise RuntimeError('Original 40-stage benchmark still running: schedule after completion, not concurrently')
    data={p:load_runs(data_root,p) for p in PROTOCOLS}
    jobs=[(s,r,sources,targets,seed,model)
          for s in args.schemas for r,sources,targets in cases(args.regimes,s)
          for model in args.models for seed in args.seeds]
    print(f'Planned model fits: {len(jobs)}',flush=True)
    if args.plan:return
    root.mkdir(parents=True,exist_ok=True)
    conf={k:v for k,v in vars(args).items() if k not in ('device','out','plan','max_jobs')}
    checks={p:sha256(data_root/p/'arrays.npz') for p in PROTOCOLS}
    manifest=dict(config=conf,source_sha=checks,
        file_sha={s:sha256(Path(__file__).parent/s) for s in (
            'expanded_architectures.py','time_series_registry.py','physics_augmented.py','protocol_physics.py')})
    existing=root/'manifest.json'
    if existing.exists():
        if json.loads(existing.read_text())!=manifest:
            raise RuntimeError('Source/code/config changes in existing output. Pick a new output directory.')
    else:atomic_json(existing,manifest)
    import fcntl
    done_count=0
    with (root/'.process.lock').open('w') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Duplicate experiment process')
        for job_index,(schema,regime,sources,targets,seed,name) in enumerate(jobs,1):
            identifier=f'{schema}/{regime}/{"+".join(sources)}/{name}/seed{seed}'
            out=root/identifier
            if (out/'completion.json').exists():
                print(f'[{job_index}/{len(jobs)}] REUSE {identifier}',flush=True)
                continue
            if args.max_jobs and done_count>=args.max_jobs:break
            free=shutil.disk_usage(root).free/2**30
            if free<args.min_free_gib:raise RuntimeError(f'Disk guard: only {free:.1f} GiB free')
            out.mkdir(parents=True,exist_ok=True)
            tr=collect(data,sources,'train',schema)
            va=collect(data,sources,'val',schema)
            norm=Preprocessor.fit(tr[0],tr[1],tr[3],tr[-1])
            model,history=fit_any(name,tr,va,norm,sources,seed,args)
            # In the full queue, completed model fitting is saved before tests.
            if name in NEURAL_MODELS:
                weights=out/'weights.tmp.pt';torch.save(model.cpu().state_dict(),weights)
                os.replace(weights,out/'weights.pt')
            else:
                import joblib
                tmp=out/'estimator.tmp.joblib';joblib.dump(model,tmp);os.replace(tmp,out/'estimator.joblib')
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            rows=[]
            for target in targets:
                rows+=evaluate(name,model,norm,data,sources,target,schema,seed,regime,args.device,
                    bootstrap=args.bootstrap,predictions_out=out/f'scores_{target}.npz')
                if regime in ('zero_shot','lopo') and name in NEURAL_MODELS:
                    for frac in args.budgets:
                        subset,selected=subset_training(data[target],schema,frac,seed)
                        for strategy in args.adaptations:
                            if isinstance(model,PhysicsAugmentedDetector):
                                # Strict cross-protocol has portable features but
                                # no verified E91 raw CHSH fields. Never invent them.
                                continue
                            adapted=copy.deepcopy(model)
                            if len(np.unique(subset[2]))<2:continue
                            adapted,_=fit_neural(adapted,subset,va,norm,
                                device=args.device,seed=seed,epochs=args.few_shot_epochs,
                                patience=0,lr=args.lr*.2,adaptation=strategy)
                            rows+=evaluate(name,adapted,norm,data,sources,target,schema,seed,
                                regime+'_few_shot',args.device,budget=frac,adaptation=strategy,
                                bootstrap=args.bootstrap)
                            targetpath=out/'adaptations'/target/f'{frac:g}'/strategy
                            targetpath.mkdir(parents=True,exist_ok=True)
                            tmp=targetpath/'weights.tmp.pt';torch.save(adapted.cpu().state_dict(),tmp)
                            os.replace(tmp,targetpath/'weights.pt')
            tm=out/'results.tmp.csv';pd.DataFrame(rows).to_csv(tm,index=False)
            os.replace(tm,out/'results.csv')
            np.savez_compressed(out/'normalizer.npz',mean=norm.mean,std=norm.std)
            atomic_json(out/'completion.json',dict(completed=True,rows=len(rows),model=name,
                        schemas=schema,source=sources,seed=seed,targets=targets,
                        physics_constraint_enabled=isinstance(model,PhysicsAugmentedDetector) and model.uses_werner,
                        architecture_status='tested on supplied QKD arrays'))
            print(f'[{job_index}/{len(jobs)}] COMPLETE {identifier}: {len(rows)} rows',flush=True)
            done_count+=1
    frames=[pd.read_csv(p) for p in root.rglob('results.csv') if p!=root/'results.csv']
    if frames:pd.concat(frames,ignore_index=True).to_csv(root/'results.csv',index=False)
    print(f'Completed {done_count} new jobs; total planned {len(jobs)}',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='out_full_new')
    p.add_argument('--original-matrix',default='out_qkd_exhaustive_full')
    p.add_argument('--out',default='out_qkd_physics_v3/expanded')
    p.add_argument('--models',nargs='+',choices=ALL_MODELS,default=list(ALL_MODELS))
    p.add_argument('--schemas',nargs='+',choices=PORTABLE+NATIVE,
                   default=['common','common_support','shared_observables'])
    p.add_argument('--regimes',nargs='+',choices=['within','zero_shot','lopo','joint'],
                   default=['within','zero_shot','lopo','joint'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4])
    p.add_argument('--budgets',nargs='*',type=float,default=[.01,.05,.10,.20,.50,1.0])
    p.add_argument('--adaptations',nargs='+',choices=['head_only','full'],default=['head_only','full'])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--few-shot-epochs',type=int,default=15)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--e91-physics-loss-weight',type=float,default=.0)
    p.add_argument('--bootstrap',type=int,default=0)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--min-free-gib',type=float,default=15)
    p.add_argument('--max-jobs',type=int,default=0,help='Only pilot truncation; report plan as partial')
    p.add_argument('--plan',action='store_true')
    args=p.parse_args(argv)
    if args.epochs<=0 or args.few_shot_epochs<=0 or args.patience<=0 or args.min_free_gib<0 or args.e91_physics_loss_weight<0 or args.bootstrap<0:
        p.error('Invalid hyperparameters')
    if any(not 0<k<=1 for k in args.budgets):p.error('Invalid fractional budget')
    # Native schemas cannot be pooled with portable transfer; expand the
    # matrix one compatible schema/regime combination per queue stage.
    if any(s in NATIVE for s in args.schemas) and any(r!='within' for r in args.regimes):
        p.error('Native full/specific schemas require --regimes within; run portable schemas separately')
    run(args)

if __name__=='__main__':main()
