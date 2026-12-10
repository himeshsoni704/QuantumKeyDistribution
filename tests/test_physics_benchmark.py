import copy
import numpy as np
import pytest
import torch
from qkd_physics.models import Detector, Pool, NEURAL, POOLINGS, Reverse
from qkd_physics.benchmark import DEFAULT, make_plan
from qkd_physics.diagnostics import exact_binomial_observability
from qkd_physics.features import nested_budget, representation
from qkd_transfer.data import Runs


@pytest.mark.parametrize("kind", NEURAL)
def test_forward_backward_roundtrip(kind):
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = Detector(3, kind, width=16)
    model.seen_protocols[:] = True
    x = torch.randn(4, 7, 3)
    m = torch.ones_like(x, dtype=torch.bool)
    m[0] = False
    m[1, 3] = False
    out = model(x, m, torch.tensor([0, 1, 2, 0]))
    assert out["logit"].shape == (4,) and torch.isfinite(out["logit"]).all()
    out["logit"].sum().backward()
    restored = Detector(3, kind, width=16)
    restored.load_state_dict(model.state_dict())
    assert torch.allclose(
        out["logit"], restored(x, m, torch.tensor([0, 1, 2, 0]))["logit"]
    )


@pytest.mark.parametrize("kind", POOLINGS)
def test_pool_missing_and_padding(kind):
    pool = Pool(4, kind)
    x = torch.randn(2, 4, 4)
    valid = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    y = pool(x, valid)
    assert torch.isfinite(y).all() and torch.equal(y[1], torch.zeros(4))
    x[:, 2:] = 1e6
    assert torch.allclose(y, pool(x, valid))


def test_unknown_private_falls_back():
    net = Detector(3, "shared_private", 16)
    net.seen_protocols[0] = True
    x = torch.randn(2, 5, 3)
    m = torch.ones_like(x, dtype=torch.bool)
    a = net(x, m, torch.tensor([1, 2]))
    assert torch.allclose(a["shared"], a["private"])


def test_domain_reverse():
    x = torch.tensor([1.0], requires_grad=True)
    Reverse.apply(x, 0.2).sum().backward()
    assert x.grad.item() == pytest.approx(-0.2)


def test_plan_six_pairs_and_lopo():
    c = copy.deepcopy(DEFAULT)
    c.update(models=["tcn"], schemas=["common"], seeds=[0], fractions=[0.2])
    jobs, _ = make_plan(c)
    source = [j for j in jobs if j["regime"] == "source"]
    assert sum(len(j["targets"]) - 1 for j in source) == 6
    assert len([j for j in jobs if j["regime"] == "lopo"]) == 3
    assert len([j for j in jobs if j["regime"] == "few_transfer"]) == 18
    assert len({j["id"] for j in jobs}) == len(jobs)


def test_identical_observation_bound():
    d = exact_binomial_observability(100, 0.02, 0.02)
    assert d["total_variation"] == 0 and d["equal_prior_bayes_accuracy"] == 0.5
    assert d["recall"] == pytest.approx(d["false_alarm"])


def test_nested_selection_and_schema():
    n = 40
    num = np.ones((n, 3, 2))
    den = num * 20
    d = Runs(
        "bb84",
        num,
        den,
        np.arange(n) % 2,
        np.arange(n),
        {"train": np.arange(30)},
        ["qber_key", "detection_rate"],
        {},
    )
    assert set(nested_budget(d, 0.1, 3)) <= set(nested_budget(d, 0.5, 3))
    x, m, names = representation(d, "physics_v1")
    assert x.shape == m.shape and x.shape[2] == len(names)
    with pytest.raises(ValueError):
        nested_budget(d, 0, 3)


def test_bkm_forward_attack_is_invisible_to_return_key_in_ideal_limit():
    import qkd_pipeline as s

    r = s.simulate_bkm07_batch(
        40000,
        0,
        "symmetric",
        1.0,
        0.0,
        rng=np.random.default_rng(4),
        eta_bob=1.0,
        e_detector=0.0,
        p_prep=0.0,
        p_meas=0.0,
        p_ret=0.0,
    )
    key = r["survived"] & (r["round_type"] == "SIFT_KEY")
    assert np.mean(r["bit_B"][key] != r["bit_A_final"][key]) == 0
    assert 0.22 < np.mean(r["bit_A"][key] != r["bit_B"][key]) < 0.28


def test_e91_isotropic_noise_exact_observable_equivalence():
    import qkd_pipeline as s

    V = 0.94
    fraction = 0.2
    delta = 0.1
    rho = (1 - fraction) * s.werner_state(V) + fraction * s.eve_loss_manipulation(
        s.werner_state(V), delta
    )
    equivalent = s.werner_state(V * (1 - fraction * delta))
    assert np.allclose(rho, equivalent)
    for a in s.ALICE_ANGLES.values():
        for b in s.BOB_ANGLES.values():
            assert np.allclose(
                list(s.joint_probs(rho, a, b).values()),
                list(s.joint_probs(equivalent, a, b).values()),
            )


def test_e91_ancilla_density_matrix_valid():
    import qkd_pipeline as s

    rho = s.eve_ancilla_bob(s.RHO_SINGLET, 0.4)
    assert np.isclose(np.trace(rho), 1)
    assert np.linalg.eigvalsh(rho).min() > -1e-10


def test_matched_pns_negative_control():
    import qkd_pipeline as s

    kwargs = dict(N=10000, distance_km=80, eve_intensity=0.5)
    h = s.simulate_bb84_decoy(eve_mode="none", rng=np.random.default_rng(13), **kwargs)
    a = s.simulate_bb84_decoy(
        eve_mode="pns_matched", rng=np.random.default_rng(13), **kwargs
    )
    assert np.array_equal(h["click"], a["click"])
    assert np.array_equal(h["bit_B"], a["bit_B"])


def test_real_runner_isolated_groups_resume_and_provenance(tmp_path):
    from qkd_physics.smoke import fixture
    from qkd_physics.benchmark import run
    import json

    fixture(tmp_path / "data")
    c = copy.deepcopy(DEFAULT)
    c.update(
        models=["logistic", "tcn"],
        schemas=["common"],
        seeds=[0],
        epochs=1,
        bootstrap=0,
        fractions=[0.2],
        width=16,
        batch_size=8,
        device="cpu",
    )
    status = run(c, tmp_path / "data", tmp_path / "results")
    assert status["failed"] == 0 and status["pending"] == 0
    assert (
        run(c, tmp_path / "data", tmp_path / "results")["completed"]
        == status["completed"]
    )
    for p in (tmp_path / "results" / "jobs").glob("*/training.json"):
        info = json.loads(p.read_text())
        assert not set(info["train_groups"]) & set(info["validation_groups"])
    c["epochs"] = 2
    with pytest.raises(ValueError, match="changed"):
        run(c, tmp_path / "data", tmp_path / "results")


def test_completion_requires_unchanged_artifacts(tmp_path):
    import json
    from qkd_physics.benchmark import verify_complete
    from qkd_transfer.data import sha256

    path = tmp_path / "metric.json"
    path.write_text("{}")
    (tmp_path / "complete.json").write_text(
        json.dumps({"artifacts": {"metric.json": sha256(path)}})
    )
    verify_complete(tmp_path)
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="changed"):
        verify_complete(tmp_path)


def test_common_physics_precision_preserves_missingness():
    n = np.array([[[0.0], [2.0], [0.0]]])
    d = np.array([[[0.0], [10.0], [10.0]]])
    runs = Runs("bb84", n, d, np.array([0]), np.array(["run"]), {}, ["qber_key"], {})
    x, mask, names = representation(runs, "common_physics_v1")
    assert x.shape == (1, 3, 6)
    assert not mask[0, 0, 4] and not mask[0, 1, 5]
    assert mask[0, 2, 5]
    assert x[0, 2, 4] > 0  # Zero observed errors does not mean zero uncertainty.
    assert np.isfinite(x).all()
