import math
import numpy as np
import pytest
import torch
from qkd_research.protocol_physics import (
    TSIRELSON,werner_expectations,e91_werner_residual,
    chsh_variance_from_counts,bb84_decoy_gain_consistency,
    bkm07_xor_error,bkm07_roundtrip_transmission,
    E91HonestWernerForecast,e91_honest_physics_loss,
    available_physics)
from qkd_research.e91_paired_study import expected_correlators,generate
from qkd_research.time_series_registry import NEURAL_MODELS,get_neural_model,make_rocket
from qkd_research.physics_augmented import PhysicsAugmentedDetector,training_loss


def test_werner_equal_visibility_ambiguity():
    v0=.96;p=.15
    v_attack=v0*(1-p)
    q0,s0=werner_expectations(v_attack)
    q1,s1=werner_expectations(v0*(1-p))
    assert q0==q1 and s0==s1
    assert abs(e91_werner_residual(q0,s0))<1e-10


def test_phaseflip_is_anisotropic_and_physical():
    v=.95;p=.14
    a=expected_correlators(v,phase_flip=p)
    expected_s=a[0]+a[1]+a[2]-a[3]
    assert abs(abs(expected_s)-TSIRELSON*v*(1-p))<1e-10
    assert abs(e91_werner_residual(.5*(1-v),expected_s))>0.3
    assert np.all(np.abs(a)<=1)


def test_finite_sample_simulator_and_oracle_exclusion():
    a=generate(3,100,64,128)
    assert set(a)=={'honest','matched_depolarizing_attack','phase_flip_attack'}
    assert all(x.shape==(100,8) for x in a.values())
    assert not np.isnan(np.vstack(list(a.values()))).any()


def test_chsh_propagated_variance():
    c=np.zeros((4,4));n=np.full((4,4),100.)
    v,valid=chsh_variance_from_counts(c,n)
    assert np.all(valid) and np.allclose(v,.04)
    n[1,2]=0
    _,valid=chsh_variance_from_counts(c,n)
    assert not valid[1]


def test_bb84_tensor_gain_uses_public_intensities():
    import torch
    y0=torch.tensor([1.7e-6]);eta=.023;u=.5;nu=.1
    Q=lambda mu:1-(1-y0)*torch.exp(torch.tensor(-eta*mu))
    r=bb84_decoy_gain_consistency(Q(u),Q(nu),y0,u,nu)
    assert torch.max(r.abs())<1e-6


def test_bkm07_independent_leg_only():
    assert np.isclose(bkm07_roundtrip_transmission(.1,.2),.02)
    assert np.isclose(bkm07_xor_error(.02,.03),.02+.03-2*.02*.03)


def test_bb84_public_intensity_gain_residual():
    y0=1.7e-6;eta=.023;u=.5;nu=.1
    Q=lambda intensity:1-(1-y0)*math.exp(-intensity*eta)
    assert abs(bb84_decoy_gain_consistency(Q(u),Q(nu),y0,u,nu)) < 1e-10
    assert abs(bb84_decoy_gain_consistency(Q(u),Q(nu)+.01,y0,u,nu))>.009


def test_missing_physically_required_channels_explicit():
    assert not available_physics('e91',['qber_key']).enabled
    assert not available_physics('bb84',['gain_mu']).enabled
    assert not available_physics('bkm07',['qber_zs','qber_xc']).enabled
    assert available_physics('e91',['qber_key','chsh_S']).enabled


def test_e91_honest_loss_requires_named_features_and_has_gradients():
    names=['qber_key','chsh_S','other']
    x=torch.zeros(3,5,3)
    x[:,:,0]=.03;x[:,:,1]=-TSIRELSON*.94
    m=torch.ones_like(x,dtype=torch.bool)
    forecaster=E91HonestWernerForecast(3,hidden=8)
    result=forecaster(x,m)
    loss=e91_honest_physics_loss(result,x,m,names,torch.tensor([True,False,True]))
    assert torch.isfinite(loss)
    loss.backward()
    assert forecaster.visibility_head.weight.grad is not None
    with pytest.raises(ValueError):
        e91_honest_physics_loss(result,x,m,['unknown','missing','other'],torch.tensor([True,True,True]))


def test_physics_model_readout_and_loss():
    x=torch.zeros(4,12,3);x[:,:,0]=.02;x[:,:,1]=-2.6
    m=torch.ones_like(x,dtype=torch.bool)
    net=PhysicsAugmentedDetector(get_neural_model('cnn1d',3,16),3,
             ['qber_key','chsh_S','other'])
    out=net(x,m,['e91']*4,x_raw=x,y=torch.tensor([0,1,0,1]))
    total=training_loss(out,torch.tensor([0,1,0,1]),aux_weight=.1)
    total.backward()
    assert out['logits'].shape==(4,)
    assert out['physics_eligible']


def test_non_e91_does_not_invent_measured_physics():
    x=torch.rand(2,8,3);m=torch.ones_like(x,dtype=torch.bool)
    net=PhysicsAugmentedDetector(get_neural_model('cnn1d',3,16),3,['qber_key'],'bb84')
    assert not net(x,m,['bb84','bb84'])['physics_eligible']


@pytest.mark.parametrize('model',NEURAL_MODELS)
def test_all_temporal_registry_models_trainable(model):
    x=torch.randn(2,16,3);m=torch.ones_like(x,dtype=torch.bool)
    net=get_neural_model(model,3,hidden=16)
    z=net(x,m)
    score=z['logits'].square().mean()
    if z['recon_loss'] is not None:score=score+z['recon_loss'].mean()
    score.backward()
    assert z['logits'].shape==(2,)


def test_missing_aeon_is_not_mislabeled_as_minirocket():
    try:
        z=make_rocket('minirocket',random_state=0)
    except RuntimeError as e:
        assert 'NOT run' in str(e)
    else:
        assert z is not None


def test_pns_poisson_multiphoton_mass_recurrence():
    from qkd_research.controlled_protocols import pns_gain,coherent_gain,bb84_toy,bkm07_toy
    mu=.5;eta=.2;y0=1e-6
    pns=pns_gain(mu,eta,y0,1.0)
    expected=y0+(1-y0)*sum(math.exp(-mu)*mu**n/math.factorial(n)*
                            (1-(1-eta)**(n-1)) for n in range(2,22))
    assert abs(pns-expected)<1e-12
    assert abs(pns_gain(mu,eta,y0,0)-coherent_gain(mu,eta,y0))<1e-12
    bb=bb84_toy(0,100,shots=100)
    bk=bkm07_toy(0,100,comparisons=100)
    assert all(a.shape==(100,3) for a in bb.values())
    assert all(a.shape==(100,4) for a in bk.values())
