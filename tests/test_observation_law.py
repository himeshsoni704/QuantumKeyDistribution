import numpy as np
import pytest
import torch
from qkd_physics.observation_law import (
    physical,
    objective,
    CountGRU,
    Counts,
    measurements,
)
from qkd_physics.session_scan import scan
from qkd_physics.monitor import cutoff
from types import SimpleNamespace


def test_poisson():
    z = torch.logit(torch.tensor([0.03, 0.1, 0.001]))
    result = physical(z, "bb84", torch.tensor([0.48, 0.05, 0]), None)
    assert np.allclose(
        result,
        [0.03, 0.03, 1 - 0.999 * np.exp(-0.048), 1 - 0.999 * np.exp(-0.005), 0.001],
        atol=1e-6,
    )


def test_two_leg():
    z = torch.logit(torch.tensor([0.02, 0.03, 0.01, 0.2]))
    result = physical(z, "bkm07", None, None)
    assert np.allclose(result, [0.02, 0.0394, 0.0394, 0.0488, 0.0488, 0.2])


def test_angle():
    assert np.allclose(
        physical(
            torch.logit(torch.tensor([0.9, 0.64])),
            "e91",
            None,
            torch.tensor([1.0, 0.0, -1.0]),
        ),
        [0.05, 0.5, 0.95, 0.64],
    )


def test_parity_invalid():
    data = SimpleNamespace(
        protocol="e91",
        names=["correlation_a1_b1"],
        num=np.array([[[1]]]),
        den=np.array([[[2]]]),
    )
    with pytest.raises(ValueError, match="parity"):
        measurements(data)


def test_likelihood_and_mask():
    k = torch.tensor([2.0, 0.0])
    n = torch.tensor([10.0, 0.0])
    p = torch.tensor([0.2, 0.18], requires_grad=True)
    loss = objective(k, n, p)
    assert abs(float(loss.detach())) < 1e-5
    loss.backward()
    assert p.grad[1] == 0
    assert objective(k, n, torch.tensor([0.5, 0.3])) > loss


@pytest.mark.parametrize("tied", [True, False])
def test_causality(tied):
    n = np.ones((3, 6, 5)) * 100
    obs = Counts("bb84", list("abcde"), n * 0.01, n, 2, (0.48, 0.05, 0))
    model = CountGRU(obs, [0, 1], tied)
    torch.nn.init.normal_(model.head.weight)
    k = torch.Tensor(obs.k.copy())
    n = torch.Tensor(n)
    before = model(k, n)
    k[:, 2:] = 40
    after = model(k, n)
    assert torch.equal(before[:, :3], after[:, :3])
    assert not torch.equal(before[:, 3:], after[:, 3:])


def test_stationarity():
    n = np.full((2, 10, 1), 100.0)
    k = np.full_like(n, 5.0)
    k[1, :2] = 25
    k[1, 2:] = 0
    flat, burst = scan(k, n)
    assert flat < 1e-5 and burst > 10
    assert np.all(scan(k * 0, n * 0) == 0)


def test_resolution():
    assert cutoff(np.arange(98), 0.01) is None
    assert cutoff(np.arange(300), 0.01) == 297


def test_unsupported_key_does_not_hide_delivery(monkeypatch):
    from qkd_physics import coverage

    d = SimpleNamespace(
        splits={"cal_B": np.arange(100), "test": np.arange(100, 102)},
        labels=np.r_[np.zeros(101), 1],
        binary=np.r_[np.zeros(101), 1],
        names=["qber_key", "detection_rate"],
        num=np.zeros((102, 1, 2)),
        den=np.zeros((102, 1, 2)),
    )
    d.den[..., 1] = 100
    d.num[:101, :, 1] = 20
    monkeypatch.setattr(coverage, "load_runs", lambda *args: d)
    rows = coverage.audit("fixture")
    assert (rows[rows.label == 1].zero_key_alerts == 1).all()
    assert (rows[rows.label == 0].zero_key_alerts == 0).all()
