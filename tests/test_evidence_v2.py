import numpy as np
import pytest
import torch
from types import SimpleNamespace
from qkd_physics.evidence import prefix, statistics, deviance, evidence
from qkd_physics.monitor import cutoff
from qkd_physics.forecast import Forecast, loss


def test_threshold():
    assert cutoff(np.arange(98), 0.01) is None
    assert cutoff(np.arange(99), 0.01) == 98
    with pytest.raises(ValueError):
        cutoff([np.nan], 0.05)


def test_prefix():
    k = np.array([[0, 0, 1, 1]])
    n = np.array([[0, 10, 10, 10]])
    r, m = prefix(k, n)
    assert m.tolist() == [[False, False, True, True]]
    assert r[0, 2] == pytest.approx(deviance(1, 10, 0.5 / 11))
    with pytest.raises(ValueError):
        deviance(3, 2, 0.1)


def test_local():
    n = np.full((2, 50), 100)
    k = np.full_like(n, 2)
    k[0, :2] = 12
    k[1, :20] = 3
    assert k[0].sum() == k[1].sum()
    s = statistics(k, n, 0.02)
    assert s["multiscale"][0] > s["multiscale"][1]


@pytest.mark.parametrize("kind", ["tcn", "gru"])
@pytest.mark.parametrize("law", ["beta_binomial", "binomial"])
def test_lag(kind, law):
    model = Forecast(kind)
    k = torch.zeros(3, 8)
    n = torch.full_like(k, 20)
    before = model(k, n)[0]
    k[:, 4:] = 10
    assert torch.allclose(before[:, :5], model(k, n)[0][:, :5])
    value = loss(model, k, n, law)
    value.backward()
    assert torch.isfinite(value)


def test_anisotropy_and_roundtrip():
    import qkd_pipeline as sim

    names = list(sim.FEATURES) + ["roundtrip_observed"]
    n = np.zeros((1, 1, len(names)))
    k = n.copy()
    for a, u in sim.ALICE_ANGLES.items():
        for b, v in sim.BOB_ANGLES.items():
            i = names.index(f"correlation_{a}_{b}")
            x, y = np.deg2rad([2 * u, 2 * v])
            n[..., i] = 100
            k[..., i] = -100 * (
                0.95 * np.cos(x) * np.cos(y) + 0.65 * np.sin(x) * np.sin(y)
            )
    for field, count in (("qber_key", 10), ("qber_zs", 20), ("roundtrip_observed", 30)):
        n[..., names.index(field)] = 100
        k[..., names.index(field)] = count
    x, m, cols = evidence(SimpleNamespace(names=names, num=k, den=n), True)
    assert x[0, 0, cols.index("anisotropy")] == pytest.approx(0.30)
    assert x[0, 0, cols.index("roundtrip_residual")] == pytest.approx(0.04)
