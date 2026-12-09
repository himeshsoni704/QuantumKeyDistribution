"""Resumable controlled benchmark for the NEW empirical physics multibranch model.

Does not alter/re-run historical models. Train labels only from SOURCE `train`,
then optional explicitly-budgeted target `train`; validation and calibration
from SOURCE only. No simulator secrets, target validation or target calibration
in strict zero-shot/few-shot results. `joint` inherently trains on all domains.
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
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from qkd_transfer.data import load_runs,sha256
from qkd_transfer.features import features,Preprocessor
from .diagnostics import honest_cutoff,stats_at_threshold
from .physics_model import PhysicsMultibranch,loss_function

PROTOCOLS=('bb84','bkm07','e91')
PORTABLE=('common','common_support','shared_observables')
NATIVE=('full','specific')
ABLATIONS={
    'full':{},
    'mean_pool':{'pooling':'mean'},
    'attention_pool':{'pooling':'attention'},
    'no_residual':{'residual':False},
    'no_private':{'private':False},
    'no_local':{'local':False},
}


def reproducible(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def collect(data,subset,split,schema):
    sections=[]
    for p in subset:
        d=data[p]
        x,m,names=features(d,schema)
        ids=d.splits[split]
        sections.append((x[ids],m[ids],d.binary[ids],d.groups[ids],
                         np.repeat(p,len(ids)),list(names)))
    if len({tuple(s[-1]) for s in sections})!=1:
        raise ValueError('Incompatible feature semantics across protocols: '+schema)
    result=tuple(np.concatenate([s[i] for s in sections]) for i in range(5))
    return (*result,sections[0][-1])


def subset_training(d,schema,budget,seed):
    if not 0<budget<=1:raise ValueError('Budget must be a fraction (0,1]')
    x,m,names=features(d,schema)
    rng=np.random.default_rng(seed)
    train=np.asarray(d.splits['train'])
    if np.any(d.labels[train]<0):
        raise ValueError('Unknown attack label in target training; do not silently adapt')
    picked=[]
    # Sample by ORIGINAL attack family rather than binary class so that
    # one rare family is not silently absent from a 1% target budget.
    for label in sorted(np.unique(d.labels[train])):
        ids=train[d.labels[train]==label].copy()
        rng.shuffle(ids)
        picked.extend(ids[:max(1,int(math.ceil(budget*len(ids))))])
    picked=np.array(sorted(picked),dtype=int)
    return (x[picked],m[picked],d.binary[picked],d.groups[picked],
            np.repeat(d.protocol,len(picked)),list(names)),picked


def prep_tuple(tup,norm):
    x,m,y,g,p,names=tup
    if list(names)!=list(norm.names):raise ValueError('Input name/ordering mismatch')
    return norm.transform(x,m),m,y,g,p,names


def batched(model,tup,device,batch=128):
    x,m,_,_,p,_=tup
    model.eval().to(device)
    scores=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            z=model(torch.as_tensor(x[start:start+batch],device=device),
                    torch.as_tensor(m[start:start+batch],device=device),
                    p[start:start+batch].tolist())
            scores.append(torch.sigmoid(z['logits']).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0)


def train_source_honest_forecaster(model, train, val, device, *, seed, epochs=15,
                                    patience=5, lr=1e-3):
    """Fit GRU next-window predictor exclusively on source honest TRAIN.

    Source honest VAL only selects the checkpoint. Strict transfer never uses
    target honest windows. Inputs at time t predict observations at time t+1.
    The forecaster is subsequently frozen during all supervised training.
    """
    if model.forecast is None:
        return []
    reproducible(seed)
    x, m, y = train[:3]
    vx, vm, vy = val[:3]
    ids=np.flatnonzero(y == 0)
    vid=np.flatnonzero(vy == 0)
    if not len(ids) or not len(vid):
        raise ValueError('Honest source train/val needed for predictor')
    if x.shape[1] < 2:
        raise ValueError('At least two windows required for causal prediction')
    model.to(device)
    parameters=list(model.forecast.parameters())+list(model.forecast_readout.parameters())
    for param in parameters:param.requires_grad=True
    optimizer=torch.optim.AdamW(parameters,lr=lr,weight_decay=1e-4)
    best=float('inf');state=None;history=[];stale=0

    def loss_on(split_ids, a, b):
        inp=torch.as_tensor(a[split_ids],device=device)
        mask=torch.as_tensor(b[split_ids],device=device)
        observed=torch.cat((inp*mask,mask.float()),dim=-1)
        forecast=model.forecast_readout(model.forecast(observed[:,:-1])[0])
        target=inp[:,1:]
        valid=mask[:,1:]
        return ((forecast-target).square()*valid).sum()/valid.sum().clamp_min(1)

    for epoch in range(epochs):
        model.train()
        order=np.random.default_rng(seed+epoch).permutation(ids)
        for sub in np.array_split(order,max(1,int(np.ceil(len(order)/32)))):
            optimizer.zero_grad()
            cost=loss_on(sub,x,m)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(parameters,5)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            v=float(loss_on(vid,vx,vm))
        history.append(dict(phase='honest_forecast',epoch=epoch+1,validation_loss=v))
        if v < best-1e-5:
            best=v;stale=0
            state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
        else:stale+=1
        if stale>=patience:break
    if state is None:raise RuntimeError('No honest predictor checkpoint')
    model.cpu().load_state_dict(state)
    for param in parameters:param.requires_grad=False
    return history


def fit_model(model, train, val, device, *, seed, epochs, patience, lr,
              loss='balanced',residual_weight=0.0,adaptation=None,
              forecaster='honest_pretrained',forecast_epochs=15):
    reproducible(seed)
    forecast_history=[]
    if adaptation is None and forecaster=='honest_pretrained':
        forecast_history=train_source_honest_forecaster(model,train,val,device,
            seed=seed,epochs=forecast_epochs,patience=5,lr=lr)
    if adaptation is None:
        params=list(model.parameters())
    else:
        params=model.set_adaptation(adaptation)
    if forecaster=='honest_pretrained' and model.forecast is not None:
        for p in list(model.forecast.parameters())+list(model.forecast_readout.parameters()):
            p.requires_grad=False
    params=[p for p in params if p.requires_grad]
    model.to(device)
    x,m,y,_,protocols,_=train
    xx,vv,vy,_,vp,_=val
    if len(np.unique(y))!=2:raise ValueError('Both honest and attack examples required')
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
    best_state=None;best=float('inf');stale=0;history=forecast_history[:]
    for epoch in range(epochs):
        model.train();order=np.random.default_rng(seed+epoch).permutation(len(y))
        for ids in np.array_split(order,max(1,int(np.ceil(len(order)/32)))):
            a=torch.as_tensor(x[ids],device=device)
            b=torch.as_tensor(m[ids],device=device)
            target=torch.as_tensor(y[ids],device=device,dtype=torch.float32)
            optimizer.zero_grad()
            out=model(a,b,protocols[ids].tolist())
            val_loss=loss_function(out,target,residual_weight,criterion=loss)
            val_loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.0)
            optimizer.step()
        model.eval();total=0
        with torch.inference_mode():
            for ids in np.array_split(np.arange(len(vy)),max(1,int(np.ceil(len(vy)/64)))):
                a=torch.as_tensor(xx[ids],device=device)
                b=torch.as_tensor(vv[ids],device=device)
                t=torch.as_tensor(vy[ids],device=device,dtype=torch.float32)
                pred=model(a,b,vp[ids].tolist())
                # Validation excludes auxiliary residual: selection is attack-detector loss.
                total+=float(loss_function(pred,t,0,'standard'))*len(ids)
        score=total/max(1,len(vy))
        history.append(dict(phase='supervised',epoch=epoch+1,validation_bce=score))
        if score<best-1e-4:
            best=score;best_state={key: value.detach().cpu().clone() for key,value in model.state_dict().items()};stale=0
        else:stale+=1
        if patience and stale>=patience:break
    if best_state is None:raise RuntimeError('No checkpoint was selected')
    model.cpu().load_state_dict(best_state)
    return model,history


def calibrate_score(scores,labels,target_fpr):
    honest=scores[labels==0]
    if len(honest)==0:raise ValueError('No independent honest calibration runs')
    return honest_cutoff(honest,target_fpr),int(len(honest))


def one_evaluation(model,norm,data,source,target,schema,device,seed,regime,budget=None,adaptation=None,bootstrap=0):
    # Independent source cal_B, no TARGET cal data for strict transfer.
    cal=prep_tuple(collect(data,source,'cal_B',schema),norm)
    test=prep_tuple(collect(data,(target,),'test',schema),norm)
    cscore=batched(model,cal,device)
    score=batched(model,test,device)
    _,_,y,groups,_,_=test
    entries=[]
    for fpr in (.01,.05):
        cutoff,n_honest=calibrate_score(cscore,cal[2],fpr)
        all_metrics=stats_at_threshold(y,score,cutoff)
        entry=dict(regime=regime,source='+'.join(source),target=target,schema=schema,
                   seed=seed,budget_fraction=budget,adaptation=adaptation,
                   target_fpr=fpr,calibration_source='+'.join(source),
                   cal_honest_n=n_honest,cutoff=None if not np.isfinite(cutoff) else float(cutoff),
                   **all_metrics)
        if bootstrap:
            rng=np.random.default_rng(seed)
            unique=np.unique(groups)
            members=[np.flatnonzero(groups==g) for g in unique]
            values=[]
            for _ in range(bootstrap):
                chosen=np.concatenate([members[j] for j in rng.integers(len(unique),size=len(unique))])
                values.append(stats_at_threshold(y[chosen],score[chosen],cutoff)['macro_f1'])
            entry['macro_f1_ci95']=[float(t) for t in np.quantile(values,[.025,.975])]
        entry['attack_label']='all'
        entries.append(entry)
        raw_labels=data[target].labels[data[target].splits['test']]
        for label in sorted(np.unique(raw_labels)):
            if int(label)==0: continue
            include=(raw_labels==0)|(raw_labels==label)
            if not (raw_labels[include]==0).any() or not (raw_labels[include]==label).any():continue
            per_attack=stats_at_threshold(y[include],score[include],cutoff)
            entries.append(dict(regime=regime,source='+'.join(source),target=target,
                schema=schema,seed=seed,budget_fraction=budget,adaptation=adaptation,
                target_fpr=fpr,calibration_source='+'.join(source),cal_honest_n=n_honest,
                cutoff=None if not np.isfinite(cutoff) else float(cutoff),
                attack_label=str(int(label)),**per_attack))
    return entries,dict(test_groups=groups.tolist(),labels=y.tolist(),score=score.tolist())


def cases(regimes,schema):
    results=[]
    if 'within' in regimes:
        results.extend(('within',(p,),(p,)) for p in PROTOCOLS)
    if schema in NATIVE:
        if any(r!='within' for r in regimes):
            raise ValueError('Native schemas are protocol-specific; choose only within. Use portable schema for transfer')
        return results
    if 'zero_shot' in regimes:
        results.extend(('zero_shot',(p,),tuple(q for q in PROTOCOLS if q!=p)) for p in PROTOCOLS)
    if 'lopo' in regimes:
        results.extend(('lopo',tuple(q for q in PROTOCOLS if q!=p),(p,)) for p in PROTOCOLS)
    if 'joint' in regimes:
        results.append(('joint',PROTOCOLS,PROTOCOLS))
    return results


def file_checksum(path):
    return sha256(path)


def ensure_disk_free(path, minimum_gib):
    free=shutil.disk_usage(path).free/(1024**3)
    if free < minimum_gib:
        raise RuntimeError(f'Disk guard: {free:.1f} GiB free, require {minimum_gib:.1f} GiB; safe to resume after cleanup')


def run(args):
    root=Path(args.out).resolve();source=Path(args.data_root).resolve()
    other=Path(args.original_matrix).resolve()
    if root==source or root in source.parents or root==other or root in other.parents or source in root.parents:
        raise ValueError('New output must be a distinct sibling directory')
    mainlock=other/'matrix.lock'
    if mainlock.exists() and not args.plan:
        raise RuntimeError('Original 40-stage matrix lock exists; do not overlap GPU experiments')
    data={p:load_runs(source,p) for p in PROTOCOLS}
    config={k:v for k,v in vars(args).items() if k not in ('device','plan','out')}
    identity=dict(config=config,source_sha={p:file_checksum(source/p/'arrays.npz') for p in PROTOCOLS},
          code_sha={p:sha256(Path(__file__).parent/p) for p in ('physics_model.py','physics_benchmark.py')})
    jobs=[(schema,ablation,regime,sources,targets,seed)
          for schema in args.schemas for ablation in args.ablations
          for regime,sources,targets in cases(args.regimes,schema) for seed in args.seeds]
    print('Source fits planned:',len(jobs),flush=True)
    if args.plan:
        print('PLAN ONLY: no files written and no GPU work started',flush=True)
        return
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        raise ValueError('Different config/code/data in existing output; choose a new directory')
    if not manifest.exists():
        temp=root/'manifest.tmp.json'
        temp.write_text(json.dumps(identity,indent=2,sort_keys=True))
        os.replace(temp,manifest)
    import fcntl
    with (root/'.physics_benchmark.lock').open('w') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Physics benchmark is already running')
        for index,(schema,ablation,regime,sources,targets,seed) in enumerate(jobs,1):
            name=f'{schema}/{ablation}/{regime}/{"+".join(sources)}/seed{seed}'
            job=root/name
            finished=job/'completion.json'
            if finished.exists():
                if not json.loads(finished.read_text()).get('completed'):
                    raise RuntimeError('Invalid completion marker: '+str(finished))
                print(index,'REUSE',name,flush=True);continue
            # A stage is restartable at its last complete, atomic fit or
            # adaptation artifact. Incomplete files are ignored and recomputed;
            # never delete the original suite or previously completed jobs.
            ensure_disk_free(root,args.min_free_gib)
            job.mkdir(parents=True,exist_ok=True)
            train=collect(data,sources,'train',schema)
            val=collect(data,sources,'val',schema)
            norm=Preprocessor.fit(train[0],train[1],train[3],train[-1])
            train=prep_tuple(train,norm);val=prep_tuple(val,norm)
            reproducible(seed)
            model=PhysicsMultibranch(len(train[-1]),sources,
                  hidden=args.hidden,**ABLATIONS[ablation])
            source_weights=job/'source_weights.pt'
            source_history=job/'source_history.csv'
            if source_weights.is_file() and source_history.is_file():
                state=torch.load(source_weights,map_location='cpu',weights_only=True)
                model.load_state_dict(state,strict=True)
                history=pd.read_csv(source_history).to_dict('records')
                print(f'[{index}/{len(jobs)}] REUSE SOURCE FIT {name}',flush=True)
            else:
                model,history=fit_model(model,train,val,args.device,seed=seed,
                    epochs=args.epochs,patience=args.patience,lr=args.lr,
                    loss=args.loss,residual_weight=args.residual_weight,
                    forecaster=args.forecaster,forecast_epochs=args.forecast_epochs)
                # Both files are written using rename; an interrupted save only
                # restarts this fit. No partial checkpoint is treated as complete.
                temp=source_weights.with_suffix('.tmp.pt')
                torch.save(model.cpu().state_dict(),temp)
                os.replace(temp,source_weights)
                histtmp=source_history.with_suffix('.tmp.csv')
                pd.DataFrame(history).to_csv(histtmp,index=False)
                os.replace(histtmp,source_history)
            results=[]
            for target in targets:
                score_file=job/f'source_eval_{target}.json'
                if score_file.is_file():
                    rec=json.loads(score_file.read_text())
                    results.extend(rec)
                else:
                    rec,raw=one_evaluation(model,norm,data,sources,target,schema,
                        args.device,seed,regime,bootstrap=args.bootstrap)
                    results.extend(rec)
                    tmpscores=job/f'scores_{target}.tmp.json'
                    tmpscores.write_text(json.dumps(raw))
                    os.replace(tmpscores,job/f'scores_{target}.json')
                    tmp=score_file.with_suffix('.tmp.json')
                    tmp.write_text(json.dumps(rec))
                    os.replace(tmp,score_file)
                if regime in ('zero_shot','lopo') and args.budgets:
                    for fraction in args.budgets:
                        subset,selected=subset_training(data[target],schema,fraction,seed)
                        subset=prep_tuple(subset,norm)
                        if len(np.unique(subset[2]))!=2:continue
                        for strategy in args.adaptations:
                            adaptation_dir=job/'adapt'/target/f'fraction_{fraction:g}'/strategy
                            adaptation_dir.mkdir(parents=True,exist_ok=True)
                            adaptation_results=adaptation_dir/'metrics.json'
                            if adaptation_results.is_file() and (adaptation_dir/'weights.pt').is_file():
                                rec=json.loads(adaptation_results.read_text())
                                results.extend(rec)
                                continue
                            ensure_disk_free(root,args.min_free_gib)
                            adapted=copy.deepcopy(model)
                            adapted,_=fit_model(adapted,subset,val,args.device,
                                seed=seed,epochs=args.few_shot_epochs,patience=0,lr=args.lr*0.2,
                                adaptation=strategy,loss=args.loss,residual_weight=0,
                                forecaster=args.forecaster,forecast_epochs=0)
                            rec,_=one_evaluation(adapted,norm,data,sources,target,schema,
                                args.device,seed,regime+'_few_shot',budget=fraction,
                                adaptation=strategy,bootstrap=args.bootstrap)
                            for r in rec:
                                r['target_train_count']=len(selected)
                                r['target_original_class_counts']={str(int(cls)):int((data[target].labels[selected]==cls).sum())
                                                               for cls in np.unique(data[target].labels[selected])}
                            # Save adapted checkpoint, followed by its completion
                            # marker (metrics.json). Restart missing pieces safely.
                            temp=adaptation_dir/'weights.tmp.pt'
                            torch.save(adapted.cpu().state_dict(),temp)
                            os.replace(temp,adaptation_dir/'weights.pt')
                            temp=adaptation_dir/'metrics.tmp.json'
                            temp.write_text(json.dumps(rec))
                            os.replace(temp,adaptation_results)
                            results.extend(rec)
            # Atomic source-normalizer, results, completion order.
            normtemp=job/'preprocessor.tmp.npz'
            np.savez_compressed(normtemp,mean=norm.mean,std=norm.std)
            os.replace(normtemp,job/'preprocessor.npz')
            feattemp=job/'feature_names.tmp.json'
            feattemp.write_text(json.dumps(train[-1]))
            os.replace(feattemp,job/'feature_names.json')
            outtemp=job/'results.tmp.csv'
            pd.DataFrame(results).to_csv(outtemp,index=False)
            os.replace(outtemp,job/'results.csv')
            temp=job/'completion.tmp.json'
            temp.write_text(json.dumps(dict(completed=True,results=len(results),
                source_training_sessions=len(train[2]),training_records=len(history)),indent=2))
            os.replace(temp,finished)
            print(f'[{index}/{len(jobs)}] COMPLETE {name}: {len(results)} evaluations',flush=True)
        frames=[pd.read_csv(p) for p in sorted(root.rglob('results.csv')) if p!=root/'results.csv']
        if frames:pd.concat(frames,ignore_index=True).to_csv(root/'results.csv',index=False)
        print('ALL REQUESTED NEW-ARCHITECTURE JOBS COMPLETED',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='out_full_new')
    p.add_argument('--original-matrix',default='out_qkd_exhaustive_full')
    p.add_argument('--out',default='out_qkd_physics_v2/physics_benchmark')
    p.add_argument('--schemas',nargs='+',default=['common','common_support','shared_observables'])
    p.add_argument('--regimes',nargs='+',default=['within','zero_shot','lopo','joint'])
    p.add_argument('--ablations',nargs='+',choices=sorted(ABLATIONS),default=list(ABLATIONS))
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--budgets',nargs='*',type=float,default=[.01,.05,.10,.20,.50,1.0])
    p.add_argument('--adaptations',nargs='+',choices=['head_only','adapter','full'],default=['head_only','adapter','full'])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--few-shot-epochs',type=int,default=15)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--hidden',type=int,default=48)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--loss',choices=['standard','balanced','focal'],default='balanced')
    p.add_argument('--residual-weight',type=float,default=0.0,
                   help='Auxiliary forecast loss weight in joint mode (default honest_pretrained=0)')
    p.add_argument('--forecaster',choices=['honest_pretrained','joint'],default='honest_pretrained')
    p.add_argument('--forecast-epochs',type=int,default=15)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--min-free-gib',type=float,default=12.0)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--plan',action='store_true')
    args=p.parse_args(argv)
    if any(s not in PORTABLE+NATIVE for s in args.schemas):
        p.error('Unrecognized schema')
    if any(r not in ('within','zero_shot','lopo','joint') for r in args.regimes):
        p.error('Unrecognized regime')
    if any(not 0<x<=1 for x in args.budgets):p.error('Invalid few-shot fraction')
    if args.epochs<=0 or args.patience<=0 or args.bootstrap<0 or args.few_shot_epochs<=0 or args.forecast_epochs<0 or args.min_free_gib<0:
        p.error('Invalid hyperparameters')
    run(args)

if __name__=='__main__':main()
