"""Honest-only next-window prediction with persistence, GRU and causal TCN.

No test labels, oracle channel parameters or future windows enter training.
Prediction residuals are scored on held-out runs and calibrated using honest
cal_B. This is not a causal proof of eavesdropping, only anomaly evidence.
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
from qkd_transfer.features import features, Preprocessor
from qkd_transfer.data import load_runs,sha256
from .diagnostics import honest_cutoff,stats_at_threshold

MODES=('persistence','gru','tcn')

class Predictor(nn.Module):
    def __init__(self,n,mode,hidden=32):
        super().__init__()
        if mode not in ('gru','tcn'):raise ValueError(mode)
        self.mode=mode
        self.rnn=nn.GRU(2*n,hidden,batch_first=True) if mode=='gru' else None
        self.conv1=nn.Conv1d(2*n,hidden,3) if mode=='tcn' else None
        self.conv2=nn.Conv1d(hidden,hidden,3,dilation=2) if mode=='tcn' else None
        self.proj=nn.Linear(hidden,n)

    def forward(self,x,m):
        z=torch.cat([x*m,m.float()],dim=-1)
        if self.mode=='gru':h=self.rnn(z)[0]
        else:
            h=F.gelu(self.conv1(F.pad(z.transpose(1,2),(2,0))))
            h=F.gelu(self.conv2(F.pad(h,(4,0)))).transpose(1,2)
        return self.proj(h)


def masked_mse(model,x,m):
    # Predict window t+1 from input windows <= t only.
    pred=model(x[:,:-1],m[:,:-1])
    target=x[:,1:]
    target_mask=m[:,1:]
    squared=(pred-target).square()*target_mask
    return squared.sum()/target_mask.sum().clamp_min(1)


def train_honest(x,m,data,mode,seed,epochs,patience,device):
    if mode=='persistence':return None,[]
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    train=data.splits['train'];train=train[data.binary[train]==0]
    val=data.splits['val'];val=val[data.binary[val]==0]
    if len(train)<5 or len(val)<3:raise ValueError('Honest train/val support insufficient')
    net=Predictor(x.shape[-1],mode).to(device)
    optim=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    history=[];best=float('inf');best_state=None;stale=0
    for epoch in range(epochs):
        net.train();order=np.random.permutation(train)
        for ids in np.array_split(order,max(1,int(np.ceil(len(order)/64)))):
            xx=torch.as_tensor(x[ids],device=device)
            mm=torch.as_tensor(m[ids],device=device)
            optim.zero_grad();loss=masked_mse(net,xx,mm)
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5)
            optim.step()
        net.eval()
        with torch.no_grad():
            values=[]
            for ids in np.array_split(val,max(1,int(np.ceil(len(val)/64)))):
                values.append(float(masked_mse(net,torch.as_tensor(x[ids],device=device),
                    torch.as_tensor(m[ids],device=device))))
            value=float(np.mean(values))
        history.append(dict(epoch=epoch+1,validation_loss=value))
        if value<best-1e-4:
            best=value;stale=0;best_state=copy.deepcopy(net.state_dict())
        else:stale+=1
        if stale>=patience:break
    net.load_state_dict(best_state);return net,history


def predict_anomaly(net,mode,x,m,device,reduce):
    if x.shape[1]<2:raise ValueError('Need at least 2 temporal windows')
    scores=[]
    for ids in np.array_split(np.arange(len(x)),max(1,int(np.ceil(len(x)/64)))):
        a=torch.as_tensor(x[ids],device=device)
        b=torch.as_tensor(m[ids],device=device)
        with torch.inference_mode():
            prediction=a[:,:-1] if mode=='persistence' else net(a[:,:-1],b[:,:-1])
            errors=(prediction-a[:,1:]).square()
            valid=b[:,1:]
            per=(errors*valid).sum(-1)/valid.sum(-1).clamp_min(1)
            has=valid.any(-1)
            if reduce=='mean':
                sc=(per*has).sum(1)/has.sum(1).clamp_min(1)
            elif reduce=='topk':
                k=min(2,per.shape[1])
                high=per.masked_fill(~has,-1e9).topk(k,dim=1).values
                high=torch.where(high<0,torch.zeros_like(high),high)
                sc=high.sum(1)/has.sum(1).clamp(min=k).float().clamp_min(1)
            else:raise ValueError(reduce)
        scores.extend(sc.cpu().numpy().tolist())
    return np.asarray(scores)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='out_full_new')
    p.add_argument('--out',default='out_qkd_physics_v1/predictive')
    p.add_argument('--schemas',nargs='+',default=['common','specific','full'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    args=p.parse_args(argv)
    root=Path(args.out).resolve();source=Path(args.data_root).resolve()
    if root==source or root in source.parents or source in root.parents:
        raise ValueError('Output and source must be separate')
    root.mkdir(parents=True,exist_ok=True)
    manifest=dict(schemas=args.schemas,seeds=args.seeds,epochs=args.epochs,patience=args.patience,
         data_root=str(source),data_hashes={p:sha256(source/p/'arrays.npz') for p in ('bb84','bkm07','e91')})
    mp=root/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise ValueError('Manifest mismatch; new output root required')
    mp.write_text(json.dumps(manifest,indent=2))
    for protocol in ('bb84','bkm07','e91'):
        data=load_runs(source,protocol)
        for schema in args.schemas:
            x,m,names=features(data,schema)
            train=data.splits['train'];honest=train[data.binary[train]==0]
            norm=Preprocessor.fit(x[honest],m[honest],data.groups[honest],names)
            x=norm.transform(x,m)
            for mode in MODES:
                for seed in args.seeds:
                    folder=root/protocol/schema/mode/f'seed{seed}'
                    result=folder/'metrics.json'
                    if result.exists():continue
                    folder.mkdir(parents=True,exist_ok=True)
                    net,history=train_honest(x,m,data,mode,seed,args.epochs,args.patience,args.device)
                    records=[]
                    for reduce in ('mean','topk'):
                        scores=predict_anomaly(net,mode,x,m,args.device,reduce)
                        cal=data.splits['cal_B'];cal=cal[data.binary[cal]==0]
                        test=data.splits['test']
                        for alpha in (.01,.05):
                            cutoff=honest_cutoff(scores[cal],alpha)
                            stat=stats_at_threshold(data.binary[test],scores[test],cutoff)
                            records.append(dict(protocol=protocol,schema=schema,mode=mode,seed=seed,
                                aggregation=reduce,target_fpr=alpha,epochs=len(history),**stat))
                    result.write_text(json.dumps(records,indent=2))
                    pd.DataFrame(history,columns=['epoch','validation_loss']).to_csv(folder/'history.csv',index=False)
                    if net is not None:torch.save(net.cpu().state_dict(),folder/'weights.pt')
                    print(protocol,schema,mode,seed,'DONE',flush=True)
    rows=[]
    for f in root.rglob('metrics.json'):rows.extend(json.loads(f.read_text()))
    pd.DataFrame(rows).to_csv(root/'results.csv',index=False)
    print('Honest predictive anomaly benchmark complete:',len(rows),'evaluations')

if __name__=='__main__':main()
