"""Strict dataset support and resume checks for corrected-count architecture sweep."""
from __future__ import annotations
import json
import numpy as np
import pytest
from qkd_research.dataset_v4 import make_protocol
from qkd_research.architecture_matrix_v4 import make_inputs,run_model


def test_count_support_available_with_train_only_normalization():
    n=np.array([[[1,1]],[[10,10]],[[15,5]]],dtype=np.int32)
    d=np.array([[[2,3]],[[100,100]],[[30,0]]],dtype=np.int32)
    a,m,p=make_inputs(n,d,np.array([0,1]),'rates_plus_support')
    assert a.shape==(3,1,4) and m.shape==(3,1,4)
    assert p['log_support_mean'][0]==pytest.approx((np.log1p(2)+np.log1p(100))/2)
    assert a[2,0,0]==pytest.approx(.5)
    assert not m[2,0,1] and m[2,0,3]
    # Held-out example cannot influence fitted support normalization.
    d[2,0,0]=3000
    b,_,p2=make_inputs(n,d,np.array([0,1]),'rates_plus_support')
    assert p2==p and a[0,0,2]==pytest.approx(b[0,0,2])


def test_resume_reuses_completed_fit_and_rejects_different_budget(tmp_path):
    path=make_protocol('bkm07',tmp_path/'data',seed=0,pairs=30,windows=6,opportunities=300)
    job=tmp_path/'job'
    first=run_model(path,0,'mlp',epochs=2,input_schema='rates_plus_support',
                    checkpoint_dir=job,hidden=12)
    assert len(first)==2
    assert (job/'weights.pt').is_file() and (job/'result.json').is_file()
    assert first==run_model(path,0,'mlp',epochs=2,input_schema='rates_plus_support',
                            checkpoint_dir=job,hidden=12)
    with pytest.raises(ValueError,match='differs'):
        run_model(path,0,'mlp',epochs=3,input_schema='rates_plus_support',
                  checkpoint_dir=job,hidden=12)


def test_partial_job_is_not_silently_rerun(tmp_path):
    path=make_protocol('e91',tmp_path/'data',seed=0,pairs=30,windows=5,opportunities=400)
    job=tmp_path/'job';job.mkdir();(job/'weights.tmp.pt').write_bytes(b'partial')
    with pytest.raises(FileExistsError,match='Partial job'):
        run_model(path,0,'mlp',epochs=1,checkpoint_dir=job,hidden=12)
