"""Minimal unit controls; does not invoke simulator or expensive training."""
import numpy as np
import torch
import pytest
from qkd_research.diagnostics import honest_cutoff, stats_at_threshold
from qkd_research.pooling import Readout, POOLS


def test_cutoff_uses_calibration_scores_only():
    cal=np.arange(100,dtype=float)
    assert honest_cutoff(cal,.05)==95.0
    assert honest_cutoff(cal,.01)==99.0
    with pytest.raises(ValueError):honest_cutoff([], .05)


def test_threshold_metrics():
    y=np.array([0,0,1,1]); s=np.array([.1,.2,.8,.9])
    metrics=stats_at_threshold(y,s,.5)
    assert metrics['macro_f1']==1.0
    assert metrics['honest_false_alarm_rate']==0
    assert metrics['attack_recall']==1
    assert metrics['auroc']==1.0


@pytest.mark.parametrize('pool',POOLS)
def test_masked_windows_do_not_influence_pool(pool):
    torch.manual_seed(7)
    head=Readout(4,pool)
    h=torch.randn(2,5,4)
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,0,0]],dtype=torch.bool)
    altered=h.clone();altered[:,3:,:]+=100000
    x=head(h,mask)
    y=head(altered,mask)
    assert torch.allclose(x,y,atol=1e-5),pool
