"""CPU checks for expanded v5 measurement likelihoods and gradient routing."""
import json
import numpy as np
import pandas as pd
import pytest
import torch
from qkd_research.count_likelihoods_v4 import DualHeadMonitor
from qkd_research.count_likelihoods_v5 import (
    DualHeadMonitorV5, HonestCountForecasterV5
)
from qkd_research.dataset_v4 import make_protocol, verify_protocol


@pytest.mark.parametrize('protocol',('bb84','bkm07','e91'))
def test_likelihood_finite_and_shared_encoder_gradients(protocol,tmp_path):
    folder=make_protocol(protocol,tmp_path/'seed00',seed=0,
                         pairs=24,windows=4,opportunities=200)
    verify_protocol(folder)
    with np.load(folder/'observations.npz') as data:
        n=torch.as_tensor(data['numerators'][:8],dtype=torch.float32)
        d=torch.as_tensor(data['denominators'][:8],dtype=torch.float32)
    names=json.loads((folder/'feature_names.json').read_text())
    labels=torch.as_tensor(pd.read_csv(folder/'runs.csv').label.to_numpy()[:8],
                           dtype=torch.float32)
    model=DualHeadMonitorV5(protocol,len(names),hidden=24)
    output=model(n,d,names,labels,physics_weight=0.12)
    for key in ('classification_loss','physics_loss','loss'):
        assert torch.isfinite(output[key]),(protocol,key)
    output['physics_loss'].backward()
    grads=[p.grad for p in model.encoder.parameters()]
    assert any(g is not None and bool(torch.isfinite(g).all())
               and float(g.abs().sum())>0 for g in grads)


@pytest.mark.parametrize('protocol',('bb84','bkm07','e91'))
def test_lambda0_same_classifier_initialization(protocol):
    features={'bb84':9,'bkm07':13,'e91':45}[protocol]
    torch.manual_seed(1234)
    v4=DualHeadMonitor(protocol,features)
    torch.manual_seed(1234)
    v5=DualHeadMonitorV5(protocol,features)
    for key,t in v4.encoder.state_dict().items():
        assert torch.equal(t,v5.encoder.state_dict()[key])
    for key,t in v4.classifier.state_dict().items():
        assert torch.equal(t,v5.classifier.state_dict()[key])


def test_bkm_ctrl_is_probabilistically_valid():
    model=HonestCountForecasterV5('bkm07',13)
    z=torch.zeros(2,3,13)
    predicted=model(z,torch.ones_like(z,dtype=torch.bool))
    assert bool((predicted['ctrl_x_error']>=0).all())
    assert bool((predicted['ctrl_z_error']<=1).all())
    assert torch.allclose(predicted['joint'].sum(-1),torch.ones(2,3))


def test_e91_joint_detector_and_born_probabilities():
    model=HonestCountForecasterV5('e91',45)
    predicted=model(torch.rand(2,3,45),torch.ones(2,3,45,dtype=torch.bool))
    assert torch.allclose(predicted['detector_categories'].sum(-1),
                          torch.ones(2,3),atol=1e-6)
    assert bool((predicted['detector_categories']>0).all())
    assert torch.allclose(predicted['joint'].sum(-1),
                          torch.ones(2,3,5),atol=1e-5)
