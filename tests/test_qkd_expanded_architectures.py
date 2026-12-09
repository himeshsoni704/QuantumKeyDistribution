"""Small synthetic fixtures: logic/splits/checkpoint safety, not QKD accuracy."""
import argparse
import json
import numpy as np
import pytest
import torch
from qkd_research.expanded_architectures import (
    get_classical,fit_neural,fit_any,model_score,evaluate,run)
from qkd_research.time_series_registry import get_neural_model
from qkd_research.physics_benchmark import collect
from qkd_transfer.features import Preprocessor
from test_qkd_physics_model import fixture


def test_three_classifiers_and_time_series_input():
    from sklearn.metrics import roc_auc_score
    rng=np.random.default_rng(8)
    x=rng.normal(size=(35,12,4)).astype('float32')
    m=np.ones_like(x,dtype=bool)
    y=(x[:,0,0]>0).astype(int)
    for name in ('logistic','rf','boosting','svm','isolation_forest'):
        cls=get_classical(name,0)
        from qkd_transfer.features import summaries
        z=summaries(x,m)
        if name=='isolation_forest':cls.fit(z[y==0]);sc=-cls.score_samples(z)
        else:cls.fit(z,y);sc=cls.predict_proba(z)[:,1]
        assert len(sc)==len(y)


def test_small_cpu_expanded_fit_source_calibration():
    torch.set_num_threads(2)
    d={p:fixture(p,i) for i,p in enumerate(('bb84','bkm07','e91'))}
    train=collect(d,('bb84',),'train','common')
    val=collect(d,('bb84',),'val','common')
    norm=Preprocessor.fit(train[0],train[1],train[3],train[-1])
    net=get_neural_model('gru',len(train[-1]),16)
    model,history=fit_neural(net,train,val,norm,device='cpu',seed=0,
                  epochs=2,patience=2,lr=.002)
    a=evaluate('gru',model,norm,d,('bb84',),'e91','common',0,'zero_shot','cpu')
    assert history and len(a)>=2
    assert all(r['source']=='bb84' and r['target']=='e91' for r in a)
    assert all(not r['target_calibration_used'] for r in a)


def test_small_cpu_werner_e91_objective():
    from qkd_transfer.data import Runs
    rng=np.random.default_rng(8)
    n=64;t=9
    raw=np.zeros((n,t,3),dtype='float32')
    raw[:,:,0]=rng.binomial(100,.04,size=(n,t))/100
    raw[:,:,1]=-2.65+rng.normal(0,.02,size=(n,t))
    raw[:,:,2]=.5
    mask=np.ones_like(raw,dtype=bool)
    y=np.asarray([0,1]*32)
    split=lambda i: (raw[i],mask[i],y[i],np.arange(n)[i],np.array(['e91']*len(i)),['qber_key','chsh_S','other'])
    train=split(np.arange(0,32));val=split(np.arange(32,64))
    norm=Preprocessor.fit(train[0],train[1],train[3],train[-1])
    net=get_neural_model('tcn',3,16)
    model,hist=fit_neural(net,train,val,norm,device='cpu',seed=0,epochs=2,
             patience=2,lr=.002,e91_weight=.1)
    assert model.uses_werner and len(hist)==2
    score=model_score(model,'tcn',val,norm,'cpu')
    assert np.all(np.isfinite(score)) and len(score)==32


def test_end_to_end_small_runner_with_stub(monkeypatch,tmp_path):
    import qkd_research.expanded_architectures as m
    data={p:fixture(p,i) for i,p in enumerate(('bb84','bkm07','e91'))}
    root=tmp_path/'source';root.mkdir()
    for p in data:
        (root/p).mkdir()
        np.savez(root/p/'arrays.npz',dummy=np.array([1]))
    matrix=tmp_path/'oldmatrix';matrix.mkdir()
    out=tmp_path/'runs'
    monkeypatch.setattr(m,'load_runs',lambda path,protocol:data[protocol])
    args=argparse.Namespace(data_root=str(root),original_matrix=str(matrix),out=str(out),
        models=['mlp'],schemas=['common'],regimes=['within'],seeds=[0],
        budgets=[],adaptations=['head_only'],epochs=1,few_shot_epochs=1,
        patience=1,hidden=16,lr=.001,e91_physics_loss_weight=0.,bootstrap=3,
        device='cpu',min_free_gib=0.,max_jobs=1,plan=False)
    run(args)
    markers=list(out.rglob('completion.json'))
    assert len(markers)==1
    assert json.loads(markers[0].read_text())['completed']
    run(args)
    # A second invocation reuses job 1 and safely advances to job 2.
    assert len(list(out.rglob('completion.json')))==2
