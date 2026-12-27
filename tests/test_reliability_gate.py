import numpy as np
import pytest
import torch
from qkd_physics.reliability_gate import (
    Gate,
    MODES,
    disagreement,
    fit,
    predict,
    prepare,
)
from qkd_physics.observation_law import Counts
from qkd_physics.fast_intervals import bootstrap, reference
from qkd_physics.gate_study import designs, comparison
from qkd_transfer.data import Runs
import pandas as pd


@pytest.mark.parametrize("mode", MODES)
def test_gate(mode):
    torch.manual_seed(7)
    model = Gate(mode)
    x, u = torch.randn(7, 4, 4), torch.randn(7, 4, 2)
    m = torch.ones(7, 4, dtype=torch.bool)
    m[1, 1] = False
    z, w = model(x, u, m)
    assert z.shape == (7,) and torch.allclose(w.sum(1), torch.ones(7))
    assert w[1, 1] == 0
    if mode == "equal":
        assert torch.allclose(w[0], torch.ones(4) / 4)
    if mode == "support_only":
        assert torch.equal(z, model(x + 1, u, m)[0])
    z.sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    x[1, 1] += 500
    u[1, 1] += 30
    assert torch.equal(z, model(x, u, m)[0])


def test_split_and_reload(tmp_path):
    names = [
        "qber_zs",
        "qber_key",
        "ret_monitor",
        "qber_zc",
        "qber_xc",
        "detection_rate",
    ]
    n = np.full((30, 4, 6), 20.0)
    k = np.random.default_rng(7).binomial(20, 0.1, n.shape).astype(float)
    d = Runs(
        "bkm07",
        k,
        n,
        np.arange(30) % 2,
        np.arange(30),
        dict(
            train=np.arange(12),
            val=np.arange(12, 18),
            cal_B=np.arange(18, 24),
            test=np.arange(24, 30),
        ),
        names,
        {},
    )
    z = prepare(d, 10)
    d.num[18:] = 0
    again = prepare(d, 10)
    assert not set(z["ref"]) & set(z["train"])
    np.testing.assert_array_equal(z["x"][:18], again["x"][:18])
    from qkd_physics.reliability_gate import bundle

    model, meta = fit(
        *(bundle({"bkm07": z}, ["bkm07"], s) for s in ("train", "val")), "gate", 11, 2
    )
    path = tmp_path / "fit.pt"
    torch.save(model.state_dict(), path)
    new = Gate("gate")
    new.load_state_dict(torch.load(path, weights_only=True))
    np.testing.assert_array_equal(predict(model, meta, z)[0], predict(new, meta, z)[0])


def test_consistency_missing():
    n = np.zeros((4, 5, 5))
    k = n.copy()
    n[..., 0] = 20
    k[..., 0] = 1
    o = Counts("bb84", [], k, n, 2, (0.48, 0.05, 0))
    r, s = disagreement(o)
    assert not s.any() and not r.any()


def test_directions():
    assert sum(len(t) for _, t in designs()) == 15
    assert sum(len(t) - 1 for s, t in designs() if len(s) == 1) == 6


@pytest.mark.parametrize("paired", [True, False])
def test_batched_intervals(paired):
    y = np.array([0, 1, 0, 1, 0, 1, 0])
    scores = np.array([1, 0.5, 0.35, 0.2, 0.5, 0.1, 0.0])
    args = (y, scores, np.array(list("xabdcfe")), 0.5, 135, 4)
    if paired:
        args += (np.round(1 - scores, 2), 0.6)
    old, new = reference(*args), bootstrap(*args)
    assert old.keys() == new.keys()
    for k in old:
        assert old[k]["valid_resamples"] == new[k]["valid_resamples"]
        np.testing.assert_allclose(old[k]["ci95"], new[k]["ci95"], atol=1e-12)


def test_pair_direction():
    frame = pd.DataFrame(
        dict(model=["gate", "flat"], alpha=[0.05, 0.05], threshold=[0.5, 0.5])
    )
    scores = dict(gate=np.array([0.5, 0.8]), flat=np.array([0.6, 0.4]))
    assert [v["delta"] for v in comparison(scores, frame, np.array([0, 1]))] == [-1, 1]


def test_stage_integrity(tmp_path):
    from qkd_physics.three_studies import staged, locked

    dest = tmp_path / "results"

    def make(d):
        d.mkdir()
        (d / "report.csv").write_text("results")

    staged(dest, make)
    staged(dest, lambda d: pytest.fail("unexpected rebuild"))
    (dest / "report.csv").unlink()
    with pytest.raises(ValueError, match="missing"):
        staged(dest, make)
    with locked(tmp_path / "lock"):
        with pytest.raises(BlockingIOError):
            with locked(tmp_path / "lock"):
                pytest.fail("duplicate lock")


def test_stage_failure(tmp_path):
    from qkd_physics.three_studies import staged

    dest = tmp_path / "results"
    with pytest.raises(ZeroDivisionError):
        staged(dest, lambda d: 1 / 0)
    assert not dest.exists()
