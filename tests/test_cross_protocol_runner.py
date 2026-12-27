"""Small synthetic unit fixtures, NEVER a source of QKD research scores."""
import json
import numpy as np
import torch
from qkd_transfer.data import Runs, validate
from qkd_cross_protocol.runner import Cfg, training_run, evaluate, load_config

def fixture(protocol):
    rng=np.random.default_rng(71)
    n,t,f=20,8,1
    den=np.ones((n,t,f))*8
    num=rng.binomial(8,.08,size=(n,t,f)).astype(float)
    labels=np.tile([0,1],10)
    splits=dict(train=np.arange(0,8),val=np.arange(8,12),cal_A=np.arange(12,14),
                cal_B=np.arange(14,16),test=np.arange(16,20))
    obj=Runs(protocol,num,den,labels,
             np.array([protocol+':'+str(i) for i in range(n)]),splits,
             ['qber_key'],dict(source='unit-test fixture ONLY'))
    return validate(obj)

def test_source_original_features_fit_checkpoint(tmp_path):
    bundles={p:fixture(p) for p in ('bb84','bkm07','e91')}
    cfg=Cfg(schema='common',hidden=12,epochs=1,patience=1,batch_size=8,
            bootstrap=2,alpha=.05,lora_rank=4)
    destination=tmp_path/'new_results'
    model,norm,lock,folder=training_run(destination,bundles,['bb84'],cfg,
                 'shared',0,'cpu','within','source_bb84')
    assert (folder/'weights.pt').is_file()
    assert (folder/'metadata.json').is_file()
    assert (folder/'calibration.json').is_file()
    row=evaluate(model,norm,lock,bundles['bkm07'],cfg,'cpu',
                 folder/'zero_bkm07','zero_shot',['bb84'],0)
    assert row['target']=='bkm07'
    assert row['metrics']['runs']==4
    with np.load(folder/'zero_bkm07'/'predictions.npz',allow_pickle=False) as predictions:
        assert len(predictions['groups'])==4
        assert not any('bb84:' in group for group in predictions['groups'])
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    recovered,n2,lock2,p2=training_run(destination,bundles,['bb84'],cfg,
                 'shared',0,'cpu','within','source_bb84')
    assert p2==folder
    assert all(torch.equal(original[k],v) for k,v in recovered.state_dict().items())
    assert lock2['threshold']==lock['threshold']

def test_full_schema_not_strictly_portable(tmp_path):
    config=tmp_path/'invalid.json'
    config.write_text(json.dumps({'schema':'full'}))
    try:
        load_config(config)
    except ValueError as error:
        assert 'portable' in str(error)
    else:
        raise AssertionError('Full/specific cannot be strict portable zero-shot inputs')
