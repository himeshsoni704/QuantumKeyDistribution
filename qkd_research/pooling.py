"""Frozen-encoder pooling ablation using completed original shared checkpoints.

This comparison holds each trained multiscale encoder fixed, trains only a new
pooling/readout head, and uses distinct train/val/calibration/test splits. It
never edits source weights, simulator outputs or the exhaustive benchmark.
"""
from __future__ import annotations
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from qkd_transfer.data import load_runs, sha256
from qkd_transfer.features import features, Preprocessor
from qkd_cross_protocol.models import ProtocolDetector
from .diagnostics import honest_cutoff, stats_at_threshold

POOLS=('mean','max','topk','logsumexp','attention','gated','change')

class Readout(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        if mode not in POOLS:raise ValueError(mode)
        self.mode=mode
        self.query=nn.Linear(width,1) if mode in ('attention','gated') else None
        self.classifier=nn.Linear(width,1)

    def forward(self,h,valid):
        valid=valid.bool()
        if h.ndim!=3 or valid.shape!=h.shape[:2]:raise ValueError('bad input shapes')
        count=valid.sum(1,keepdim=True).clamp_min(1)
        if self.mode=='mean':
            z=(h*valid[...,None]).sum(1)/count
        elif self.mode=='max':
            z=h.masked_fill(~valid[...,None],-1e9).max(1).values
            z=torch.where(valid.any(1,keepdim=True),z,torch.zeros_like(z))
        elif self.mode=='topk':
            k=min(2,h.shape[1])
            top=h.masked_fill(~valid[...,None],-1e9).topk(k,dim=1).values
            usable=(valid.sum(1,keepdim=True).clamp(max=k)).float()
            top=torch.where(top< -1e8,torch.zeros_like(top),top)
            z=top.sum(1)/usable
        elif self.mode=='logsumexp':
            z=torch.logsumexp(h.masked_fill(~valid[...,None],-1e9),dim=1)-count.log()
            z=torch.where(valid.any(1,keepdim=True),z,torch.zeros_like(z))
        elif self.mode=='change':
            diff=torch.abs(h[:,1:,:]-h[:,:-1,:])
            ok=valid[:,1:]&valid[:,:-1]
            z=diff.masked_fill(~ok[...,None],0).max(1).values
        elif self.mode in ('attention','gated'):
            raw=self.query(h).squeeze(-1)
            if self.mode=='attention':
                scores=raw.masked_fill(~valid,-1e9)
                w=scores.softmax(1)
                w=torch.where(valid,w,torch.zeros_like(w))
            else:
                w=torch.sigmoid(raw)*valid
                w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
            z=(h*w[...,None]).sum(1)
        else:raise ValueError(self.mode)
        return self.classifier(z).squeeze(-1)


def get_encoded(data,schema,checkpoint,config,device):
    meta=json.loads((checkpoint/'metadata.json').read_text())
    with np.load(checkpoint/'preprocessor.npz',allow_pickle=False) as obj:
        norm=Preprocessor(meta['normalizer_mode'],obj['mean'],obj['std'],
                          meta['fit_groups'],meta['feature_names'])
    x,m,names=features(data,schema)
    if names != meta['feature_names']:raise ValueError('Input feature definitions changed')
    x=norm.transform(x,m)
    model=ProtocolDetector(len(names),hidden=config['hidden'],mode='shared',
        lora_rank=config['lora_rank'],scales=config['scales'],
        training_protocols=meta['trained_experts'])
    state=torch.load(checkpoint/'weights.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model.eval().to(device)
    h=[]
    with torch.inference_mode():
        for start in range(0,len(x),64):
            batch=torch.tensor(x[start:start+64],device=device)
            mask=torch.tensor(m[start:start+64],device=device)
            h.append(model.temporal_features(batch,mask).cpu())
    return torch.cat(h),torch.as_tensor(m.any(-1)),meta


def train_head(h,valid,y,splits,mode,seed,epochs,patience,device):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    head=Readout(h.shape[-1],mode).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    train,val=(np.asarray(splits[n]) for n in ('train','val'))
    y=torch.as_tensor(y,dtype=torch.float32,device=device)
    # Precomputed encoder outputs are immutable; optimization uses only training ids.
    tr=torch.as_tensor(train,device=device);va=torch.as_tensor(val,device=device)
    hh=h.to(device);vv=valid.to(device)
    npos=(y[tr]>0).sum().clamp_min(1).float()
    nneg=(y[tr]==0).sum().clamp_min(1).float()
    w=torch.where(y[tr]>0,(npos+nneg)/(2*npos),(npos+nneg)/(2*nneg))
    best=float('inf');stale=0;best_state=None;history=[]
    for epoch in range(epochs):
        head.train()
        # Deterministic epoch shuffle, minibatch gradient steps.
        ids=tr[torch.randperm(len(tr),device=device)]
        for indices in ids.split(32):
            opt.zero_grad()
            logits=head(hh[indices],vv[indices])
            ww=torch.where(y[indices]>0,(npos+nneg)/(2*npos),(npos+nneg)/(2*nneg))
            loss=(F.binary_cross_entropy_with_logits(logits,y[indices],reduction='none')*ww).mean()
            loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5)
            opt.step()
        head.eval()
        with torch.inference_mode():
            val_loss=float(F.binary_cross_entropy_with_logits(head(hh[va],vv[va]),y[va]))
        history.append(dict(epoch=epoch+1,validation_loss=val_loss))
        if val_loss<best-1e-4:
            best=val_loss;stale=0;best_state=copy.deepcopy(head.state_dict())
        else:stale+=1
        if stale>=patience:break
    head.load_state_dict(best_state);head.eval()
    with torch.inference_mode():
        prediction=head(hh,vv).sigmoid().cpu().numpy()
    return prediction,history,head


def run(data_root,stage_root,out,schemas,seeds,device):
    root=Path(out).resolve();root.mkdir(parents=True,exist_ok=True)
    original=Path(stage_root).resolve(); data_root=Path(data_root).resolve()
    if root==original or root in original.parents or root==data_root or root in data_root.parents:
        raise ValueError('Output must be separate from original results/datasets')
    manifest=dict(data_root=str(data_root),stage_root=str(original),schemas=schemas,seeds=seeds,
        original_data_sha={p:sha256(data_root/p/'arrays.npz') for p in ('bb84','bkm07','e91')})
    mp=root/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise ValueError('Existing manifest differs: choose new output root')
    mp.write_text(json.dumps(manifest,indent=2))
    for schema in schemas:
        cfg_path=original/'configs'/f'individual_architectures_{schema}.json'
        if not cfg_path.exists():
            raise FileNotFoundError('Original completed architecture config missing: '+str(cfg_path))
        config=json.loads(cfg_path.read_text())
        for protocol in ('bb84','bkm07','e91'):
            data=load_runs(data_root,protocol)
            for seed in seeds:
                checkpoint=original/'stages'/f'individual_architectures_{schema}'/'runs'/f'source_{protocol}'/f'shared_seed{seed}'
                if not (checkpoint/'metadata.json').exists():
                    raise FileNotFoundError('Shared encoder checkpoint missing: '+str(checkpoint))
                h,m,meta=get_encoded(data,schema,checkpoint,config,device)
                for pool in POOLS:
                    folder=root/schema/protocol/f'seed{seed}'/pool
                    done=folder/'metrics.json'
                    if done.exists():continue
                    folder.mkdir(parents=True,exist_ok=True)
                    output,history,head=train_head(h,m,data.binary,data.splits,pool,seed,
                                  int(config['epochs']),int(config['patience']),device)
                    cal=data.splits['cal_B']
                    honest=cal[data.binary[cal]==0]
                    test=data.splits['test']
                    records=[]
                    for alpha in (.01,.05):
                        cutoff=honest_cutoff(output[honest],alpha)
                        records.append(dict(schema=schema,protocol=protocol,seed=seed,
                            pooling=pool,target_fpr=alpha,baseline_checkpoint=str(checkpoint),
                            epochs_trained=len(history),**stats_at_threshold(data.binary[test],output[test],cutoff)))
                    (folder/'metrics.json').write_text(json.dumps(records,indent=2))
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    torch.save(head.cpu().state_dict(),folder/'head.pt')
                    np.savez_compressed(folder/'scores.npz',test_ids=test,scores=output[test])
                    print(schema,protocol,seed,pool,records[-1]['macro_f1'],flush=True)
    rows=[]
    for f in root.rglob('metrics.json'):
        rows.extend(json.loads(f.read_text()))
    pd.DataFrame(rows).to_csv(root/'results.csv',index=False)
    print('Pooling ablation finished:',len(rows),'thresholded evaluations',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='out_full_new')
    p.add_argument('--stage-root',default='out_qkd_exhaustive_full')
    p.add_argument('--out',default='out_qkd_physics_v1/pooling')
    p.add_argument('--schemas',nargs='+',choices=['full','specific'],default=['full','specific'])
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args(argv)
    run(args.data_root,args.stage_root,args.out,args.schemas,args.seeds,args.device)

if __name__=='__main__':main()
