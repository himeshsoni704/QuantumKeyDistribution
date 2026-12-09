"""New physics-v2 model / scheduling controls. No real QKD metrics asserted."""
import numpy as np
import pytest
import torch
from qkd_research.physics_model import PhysicsMultibranch, loss_function
from qkd_research.physics_benchmark import subset_training, cases, collect, fit_model, one_evaluation
from qkd_transfer.data import Runs
from qkd_transfer.features import Preprocessor


def fixture(protocol='bb84',seed=17):
    rng=np.random.default_rng(seed)
    # 3 original classes, 1 honest + 2 attack types, independent IDs.
    # cal_B intentionally honest-only, large enough for 1% calibrated score.
    split_sizes={'train':60,'val':30,'cal_A':30,'cal_B':110,'test':30}
    n=sum(split_sizes.values()); t=9
    labels=np.array(([0,1,2]*20)+([0,1,2]*10)+([0]*30)+([0]*110)+([0,1,2]*10))
    den=np.full((n,t,4),100.,dtype=float)
    num=np.zeros_like(den)
    # Only weak measured shift, no unrealistic perfect separation.
    prob=.05+np.where(labels==1,.015,0)+np.where(labels==2,.004,0)
    num[:,:,0]=rng.binomial(100,prob[:,None],size=(n,t))
    num[:,:,1]=rng.binomial(100,.6,size=(n,t))
    num[:,:,2]=rng.binomial(100,.35,size=(n,t))
    num[:,:,3]=rng.binomial(100,.2,size=(n,t))
    splits={};off=0
    for k,size in split_sizes.items():splits[k]=np.arange(off,off+size);off+=size
    return Runs(protocol,num,den,labels,
        np.array([f'{protocol}:{i}' for i in range(n)]),splits,
        ['qber_key','detection_rate','accepted_fraction','key_count'],{})


@pytest.mark.parametrize('pool',['mean','topk','attention','max','logsumexp'])
def test_model_outputs_have_gradients_and_masks(pool):
    torch.manual_seed(3)
    model=PhysicsMultibranch(5,('bb84','bkm07'),hidden=8,pooling=pool)
    x=torch.randn(4,9,5)
    m=torch.ones_like(x,dtype=torch.bool)
    m[:,-2:]=False
    a=model(x,m,['bb84','bkm07','e91','e91'])
    changed=x.clone();changed[:,-2:]=1e4
    b=model(changed,m,['bb84','bkm07','e91','e91'])
    assert a['logits'].shape==(4,)
    assert torch.allclose(a['logits'],b['logits'],atol=1e-5)
    value=loss_function(a,torch.tensor([0.,1.,0.,1.]),honest_weight=.1)
    value.backward()
    assert torch.isfinite(value)
    assert any(p.grad is not None for p in model.shared.parameters())


def test_attack_family_stratification_and_no_split_leakage():
    d=fixture()
    t,ids=subset_training(d,'full',.05,4)
    assert set(ids).issubset(set(d.splits['train']))
    assert len(ids)==3 # ceil(20*.05)=1 for each original label
    assert set(d.labels[ids])=={0,1,2}
    assert set(t[2])=={0,1}
    assert ('lopo',('bkm07','e91'),('bb84',)) in cases(('lopo',),'common')
    with pytest.raises(ValueError):cases(('lopo',),'specific')


def test_small_cpu_train_and_infer_with_no_target_label_leakage():
    torch.set_num_threads(2)
    d={p:fixture(p,i) for i,p in enumerate(('bb84','bkm07','e91'))}
    train=collect(d,('bb84',),'train','common')
    val=collect(d,('bb84',),'val','common')
    norm=Preprocessor.fit(train[0],train[1],train[3],train[-1])
    from qkd_research.physics_benchmark import prep_tuple
    train,val=prep_tuple(train,norm),prep_tuple(val,norm)
    torch.manual_seed(0)
    model=PhysicsMultibranch(len(train[-1]),('bb84',),hidden=8)
    model,history=fit_model(model,train,val,'cpu',seed=0,epochs=2,patience=2,lr=.002)
    entries,raw=one_evaluation(model,norm,d,('bb84',),'e91','common','cpu',0,'zero_shot',bootstrap=3)
    assert len(history)>0
    assert len(entries)>=2
    assert len(raw['score'])==len(d['e91'].splits['test'])
    assert all(x['calibration_source']=='bb84' for x in entries)
    assert all(x['target']=='e91' for x in entries)
    assert {r['attack_label'] for r in entries}=={'all','1','2'}
