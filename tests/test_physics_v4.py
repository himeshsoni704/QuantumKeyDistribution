import numpy as np
import pytest
import torch
from qkd_research.dataset_v4 import (werner,born_prob,make_protocol,verify_protocol,
                                     poisson_photon_yields,pns_booster,SETTINGS)
from qkd_research.count_likelihoods_v4 import (born_density_matrix,born_outcome_probabilities,
                      count_nll,HonestCountForecaster, honest_measurement_nll, DualHeadMonitor)


def test_werner_born_and_chsh():
    p=born_prob(werner(.9))
    assert p.shape==(5,4) and np.allclose(p.sum(-1),1)
    cor=(p[:4,0]+p[:4,3]-p[:4,1]-p[:4,2])
    s=cor[0]+cor[1]+cor[2]-cor[3]
    assert abs(abs(s)-2*np.sqrt(2)*.9)<1e-12
    q=p[4,0]+p[4,3]
    # Singlet measured in Z/Z has anticorrelation; same-result is disagreement after bit inversion.
    assert abs(q-(1-.9)/2)<1e-12


def test_density_head_valid():
    torch.manual_seed(0)
    r=born_density_matrix(torch.randn(3,7,32))
    assert torch.allclose(r.diagonal(dim1=-2,dim2=-1).sum(-1).real,torch.ones(3,7),atol=1e-5)
    assert torch.linalg.eigvalsh(r).real.min()>=-1e-6
    p=born_outcome_probabilities(r)
    assert torch.allclose(p.sum(-1),torch.ones(3,7,5),atol=1e-5)


def test_matched_bb84_pns_signal_gain():
    eta,y0=.08,.00001
    c=pns_booster(eta,y0)
    assert abs(poisson_photon_yields(.5,eta,y0,1.,c) - poisson_photon_yields(.5,eta,y0))<2e-4


@pytest.mark.parametrize('protocol',['bb84','bkm07','e91'])
def test_generation_count_validation_and_backward(tmp_path,protocol):
    path=make_protocol(protocol,tmp_path,seed=7,pairs=30,windows=6,opportunities=400)
    result=verify_protocol(path)
    assert result['oracle_separation']
    with np.load(path/'observations.npz') as a:
        import json
        names=json.loads((path/'feature_names.json').read_text())
        n=torch.tensor(a['numerators'][:6],dtype=torch.float32)
        d=torch.tensor(a['denominators'][:6],dtype=torch.float32)
    y=torch.tensor([0.,1.,0.,1.,0.,1.])
    model=DualHeadMonitor(protocol,len(names))
    prediction=model(n,d,names,y,physics_weight=.12)
    assert torch.isfinite(prediction['loss'])
    prediction['loss'].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_nll_monotonic():
    n=torch.tensor([30.]);s=torch.tensor([24.])
    assert count_nll(s,n,torch.tensor([.8])) < count_nll(s,n,torch.tensor([.3]))


def test_e91_no_access_to_oracle(tmp_path):
    path=make_protocol('e91',tmp_path,seed=11,pairs=24,windows=5,opportunities=300)
    names=__import__('json').loads((path/'feature_names.json').read_text())
    assert not any(k in names for k in ['visibility','attack_strength','attack_start','attack_length'])


def test_first_window_physics_excluded():
    model=HonestCountForecaster('e91',45)
    x=torch.zeros(1,2,45);m=torch.ones_like(x)
    a=model(x,m)['joint']
    x[0,1,0]=.9
    b=model(x,m)['joint']
    assert torch.allclose(a[:,1],b[:,1],atol=1e-7)


def test_honest_auxiliary_shares_classifier_encoder_gradients():
    torch.manual_seed(11)
    from qkd_research.count_likelihoods_v4 import DualHeadMonitor
    names=['det_signal','err_signal','det_decoy','err_decoy','det_vacuum','err_vacuum']
    n=torch.tensor([[[4.,1.,2.,0.,0.,0.],[5.,1.,1.,0.,0.,0.],[3.,0.,2.,0.,0.,0.]]]*4)
    d=torch.tensor([[[100.,4.,80.,2.,60.,0.],[100.,5.,80.,1.,60.,0.],[100.,3.,80.,2.,60.,0.]]]*4)
    model=DualHeadMonitor('bb84',len(names))
    y=torch.tensor([0.,1.,0.,1.])
    o=model(n,d,names,y,physics_weight=.1)
    o['physics_loss'].backward()
    grad=model.encoder.weight_ih_l0.grad
    assert grad is not None and grad.abs().sum().item()>0


def test_exact_e91_depolarisation_observational_equivalence():
    from qkd_research.dataset_v4 import IDENTITY4
    v=.93;p=.12
    two_physics_causes=(1-p)*werner(v)+p*IDENTITY4/4
    honest_lower_v=werner((1-p)*v)
    assert np.allclose(two_physics_causes,honest_lower_v,atol=1e-14)
    assert np.allclose(born_prob(two_physics_causes),born_prob(honest_lower_v),atol=1e-14)


@pytest.mark.parametrize('protocol',['bb84','e91'])
def test_fixed_emission_opportunity_accounting(tmp_path,protocol):
    path=make_protocol(protocol,tmp_path,pairs=24,windows=5,opportunities=123)
    with np.load(path/'observations.npz') as z:
        n=z['numerators']
    import json
    names=json.loads((path/'feature_names.json').read_text())
    if protocol=='bb84':
        cols=[names.index('n_'+c) for c in ('signal','decoy','vacuum')]
    else:
        cols=[names.index('emitted_'+c) for c in SETTINGS]
    assert np.all(n[:,:,cols].sum(-1)==123)


def test_bkm07_joint_error_reductions_exact(tmp_path):
    path=make_protocol('bkm07',tmp_path,pairs=24,windows=5,opportunities=400)
    with np.load(path/'observations.npz') as z:n=z['numerators']
    import json
    names=json.loads((path/'feature_names.json').read_text())
    get=lambda k:n[:,:,names.index(k)]
    assert np.array_equal(get('sift_forward_err'),get('joint_10')+get('joint_11'))
    assert np.array_equal(get('sift_return_err'),get('joint_01')+get('joint_11'))
    assert np.array_equal(get('sift_key_err'),get('joint_10')+get('joint_01'))


def test_dataset_idempotent_checksum_and_mismatch_rejection(tmp_path):
    path=make_protocol('bb84',tmp_path,seed=5,pairs=24,windows=5,opportunities=300)
    from qkd_research.dataset_v4 import hashlib_file
    digest=hashlib_file(path/'observations.npz')
    assert make_protocol('bb84',tmp_path,seed=5,pairs=24,windows=5,opportunities=300)==path
    assert digest==hashlib_file(path/'observations.npz')
    with pytest.raises(FileExistsError):make_protocol('bb84',tmp_path,seed=5,pairs=24,windows=7,opportunities=300)
