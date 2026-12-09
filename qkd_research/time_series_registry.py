"""Compact, executable QKD temporal-model registry (experimental v0.3).

`timesnet_tiny` and `patchtst_tiny` are paper-motivated lightweight variants,
NOT reproductions of the authors' canonical training code/checkpoints.
`minirocket` and `multirocket` use the **official aeon implementations** if
installed; missing dependencies fail explicitly instead of faking a model.
Models operate on measured time-window x and measurement availability mask.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

NEURAL_MODELS=('mlp','cnn1d','resnet1d','inceptiontime','lstm','gru','tcn',
               'transformer','timesnet_tiny','patchtst_tiny','ae','dae')
ROCKET_MODELS=('minirocket','multirocket')


class ConvBlock(nn.Module):
    def __init__(self,width,kernel=3,dilation=1):
        super().__init__()
        self.pad=(kernel-1)*dilation
        self.conv=nn.Conv1d(width,width,kernel,dilation=dilation)
        self.norm=nn.LayerNorm(width)
    def forward(self,x):
        return F.gelu(self.norm(self.conv(F.pad(x.transpose(1,2),(self.pad,0))).transpose(1,2)))


class ResidualBlock(nn.Module):
    def __init__(self,width,kernel=3,dilation=1):
        super().__init__()
        self.a=ConvBlock(width,kernel,dilation)
        self.b=ConvBlock(width,kernel,dilation)
    def forward(self,x):return x+self.b(self.a(x))


class InceptionBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.bottle=nn.Conv1d(width,width,1)
        self.branches=nn.ModuleList([nn.Conv1d(width,width,3,padding=1),
                                     nn.Conv1d(width,width,5,padding=2),
                                     nn.Conv1d(width,width,9,padding=4)])
        self.combine=nn.Conv1d(3*width,width,1)
        self.norm=nn.LayerNorm(width)
    def forward(self,x):
        z=self.bottle(x.transpose(1,2))
        parts=torch.cat([branch(z) for branch in self.branches],1)
        return F.gelu(self.norm(x+self.combine(parts).transpose(1,2)))


class TimesNetTiny(nn.Module):
    """FFT-derived multi-period 2D inception, a SMALL offline classification variant."""
    def __init__(self,width,topk=2):
        super().__init__()
        self.topk=topk
        self.a=nn.Conv2d(width,width,(3,3),padding=1)
        self.b=nn.Conv2d(width,width,(5,5),padding=2)
        self.norm=nn.LayerNorm(width)
    def forward(self,x):
        b,t,h=x.shape
        # Periods from observed input only; no labels or oracle parameters.
        spectral=torch.fft.rfft(x.float(),dim=1).abs().mean((0,2))
        spectral=spectral.clone();spectral[0]=0
        if len(spectral)<=1:return x
        ranks=torch.topk(spectral,min(self.topk,len(spectral)-1)).indices
        accum=0
        for f in ranks.tolist():
            period=max(1,int(round(t/f)))
            period=min(period,t)
            steps=int(math.ceil(t/period));pad=steps*period-t
            source=F.pad(x.transpose(1,2),(0,pad)).reshape(b,h,steps,period)
            z=F.gelu(self.a(source)+self.b(source)).reshape(b,h,steps*period)
            accum=accum+z[:,:,:t].transpose(1,2)
        return self.norm(x+accum/max(1,len(ranks)))


class PatchTSTTiny(nn.Module):
    """Channel-mixed patch Transformer, NOT canonical channel-independent PatchTST."""
    def __init__(self,in_channels,width,patch=8,stride=4):
        super().__init__()
        self.patch=patch;self.stride=stride
        self.project=nn.Linear(in_channels*patch,width)
        self.encoder=nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width,4,2*width,dropout=.1,batch_first=True,norm_first=True),
            num_layers=1,enable_nested_tensor=False)
    def forward(self,x):
        b,t,f=x.shape
        if t<self.patch:
            x=F.pad(x.transpose(1,2),(0,self.patch-t)).transpose(1,2)
        patches=x.unfold(1,self.patch,self.stride).permute(0,1,3,2)
        z=self.project(patches.reshape(b,patches.shape[1],-1))
        return self.encoder(z).mean(1)


class QKDTemporalClassifier(nn.Module):
    def __init__(self,name,n_features,hidden=32):
        super().__init__()
        if name not in NEURAL_MODELS:raise ValueError(f'Unknown neural architecture: {name}')
        self.name=name
        self.n_features=n_features
        channels=2*n_features
        self.project=nn.Linear(channels,hidden)
        self.mlp=nn.Sequential(nn.Linear(hidden*3,hidden),nn.ReLU(),nn.Linear(hidden,hidden)) if name=='mlp' else None
        self.conv=nn.Sequential(ConvBlock(hidden),ConvBlock(hidden,5)) if name=='cnn1d' else None
        self.resnet=nn.Sequential(ResidualBlock(hidden),ResidualBlock(hidden,5)) if name=='resnet1d' else None
        self.inception=nn.Sequential(InceptionBlock(hidden),InceptionBlock(hidden)) if name=='inceptiontime' else None
        self.tcn=nn.Sequential(ResidualBlock(hidden,dilation=1),ResidualBlock(hidden,dilation=2),
                               ResidualBlock(hidden,dilation=4)) if name=='tcn' else None
        self.rnn=(nn.LSTM(hidden,hidden,batch_first=True) if name=='lstm' else
                  nn.GRU(hidden,hidden,batch_first=True) if name=='gru' else None)
        self.transformer=(nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden,4,2*hidden,dropout=.1,batch_first=True,norm_first=True),
            num_layers=2,enable_nested_tensor=False) if name=='transformer' else None)
        self.timesnet=TimesNetTiny(hidden) if name=='timesnet_tiny' else None
        self.patchtst=PatchTSTTiny(channels,hidden) if name=='patchtst_tiny' else None
        self.decoder=nn.Linear(hidden,n_features) if name in ('ae','dae') else None
        self.head=nn.Linear(hidden,1)

    def forward(self,x,mask):
        if x.ndim!=3 or x.shape!=mask.shape or x.shape[-1]!=self.n_features:
            raise ValueError('Expected [batch,windows,features] and equal mask shape')
        valid=mask.any(-1)
        raw=torch.cat([x*mask,mask.float()],-1)
        h=F.gelu(self.project(raw))
        if self.mlp is not None:
            n=valid.sum(1,keepdim=True).clamp_min(1)
            mean=(h*valid[...,None]).sum(1)/n
            sq=((h-mean[:,None])**2*valid[...,None]).sum(1)/n
            maxh=h.masked_fill(~valid[...,None],-1e6).max(1).values
            maxh=torch.where(valid.any(1,keepdim=True),maxh,torch.zeros_like(maxh))
            pooled=self.mlp(torch.cat((mean,sq.sqrt(),maxh),-1))
            hidden=h
        elif self.patchtst is not None:
            pooled=self.patchtst(raw)
            hidden=h
        else:
            if self.conv is not None:h=self.conv(h)
            if self.resnet is not None:h=self.resnet(h)
            if self.inception is not None:h=self.inception(h)
            if self.tcn is not None:h=self.tcn(h)
            if self.rnn is not None:h=self.rnn(h)[0]
            if self.transformer is not None:h=self.transformer(h,src_key_padding_mask=~valid)
            if self.timesnet is not None:h=self.timesnet(h)
            pooled=(h*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
            hidden=h
        logits=self.head(pooled).squeeze(-1)
        recon_loss=None
        if self.decoder is not None:
            recon=self.decoder(hidden)
            recon_loss=(((recon-x)**2)*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
        return dict(logits=logits,recon_loss=recon_loss,embedding=pooled)


def get_neural_model(name,features,hidden=32):
    return QKDTemporalClassifier(name,features,hidden)


def make_rocket(name,random_state=0):
    """Real aeon MiniRocket/MultiRocket implementations, no substitute/fallback."""
    if name not in ROCKET_MODELS:raise ValueError(name)
    try:
        if name=='minirocket':
            from aeon.classification.convolution_based import MiniRocketClassifier as Cls
        else:
            from aeon.classification.convolution_based import MultiRocketClassifier as Cls
    except ImportError as exc:
        raise RuntimeError('Install the tested aeon version; MiniRocket/MultiRocket were NOT run') from exc
    return Cls(random_state=random_state)


def to_aeon_series(x,m):
    import numpy as np
    a=np.asarray(x);mask=np.asarray(m)
    if a.ndim!=3 or a.shape!=mask.shape:raise ValueError('Invalid time-series arrays')
    return (a*mask).transpose(0,2,1).astype('float32')
