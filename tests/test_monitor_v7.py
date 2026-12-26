import json
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import torch
from qkd_physics.cohort import generate
from qkd_physics.v7 import data, evaluation as ev, models, report, study
from qkd_physics.v7.run import task
from qkd_transfer.data import load_runs
from sklearn.metrics import f1_score


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("v7") / "cohort"
    generate(path, seed=171, windows=4, rounds=1500, calibration=20, per_class=8)
    return path


@pytest.fixture
def views(root):
    return {p: dict(data.public_views(root, p, [0.1]))[0.1] for p in data.PROTOCOLS}


@pytest.mark.parametrize("p", data.PROTOCOLS)
def test_disclosure(root, p):
    raw = load_runs(root, p)
    small, medium, full = [v for _, v in data.public_views(root, p, [0.1, 0.5, 1])]
    assert np.all(small.support <= medium.support)
    assert np.all(medium.support <= full.support)
    assert full.undisclosed.sum() == 0
    for name in data.COMMON + data.NATIVE[p]:
        j = data.NAMES.index(name)
        k = raw.names.index(name)
        np.testing.assert_allclose(full.support[..., j], raw.den[..., k])
        np.testing.assert_allclose(
            full.x[..., j] * full.support[..., j], raw.num[..., k], atol=1e-4
        )
    if p == "bkm07":
        for name in ("qber_zs", "roundtrip_observed"):
            np.testing.assert_array_equal(
                small.support[..., 0], small.support[..., data.NAMES.index(name)]
            )
    if p == "e91":
        np.testing.assert_array_equal(
            small.support[..., 0],
            sum(small.support[..., data.NAMES.index(j)] for j in data.KEY),
        )


def test_split_guard(root, tmp_path):
    import shutil

    dst = tmp_path / "copy"
    shutil.copytree(root, dst)
    f = dst / "bb84" / "splits.json"
    a = json.loads(f.read_text())
    a["val"].append(a["train"][0])
    f.write_text(json.dumps(a))
    with pytest.raises(ValueError, match="crosses splits"):
        list(data.public_views(dst, "bb84", [0.1]))


def test_nested_and_label_blind(views):
    v = views["bb84"]
    ids = data.budget(v, 0.1, 1)
    assert len(ids) == 5 and set(ids) <= set(data.budget(v, 0.5, 1))
    assert not set(ids) & set(v.splits["val"])
    # Build a counterfactual view instead of mutating the immutable source labels.
    label_blind = replace(v, labels=np.zeros_like(v.labels))
    assert np.array_equal(data.budget(label_blind, 0.1, 1), ids)
    with pytest.raises(ValueError):
        data.budget(v, 0, 1)


def test_calibration_ties():
    assert ev.cutoff(np.arange(10), 0.01) is None
    assert ev.cutoff(np.arange(998), 0.001) is None
    assert ev.cutoff(np.arange(999), 0.001) == 998
    a = np.repeat(np.arange(5), 20)
    s = np.arange(6)
    np.testing.assert_array_equal(ev.p_values(a, s) <= 0.05, s > ev.cutoff(a, 0.05))


def test_rates():
    y = np.array([0, 0, 1, 1, 1])
    a = np.array([0, 1, 0, 1, 1], bool)
    r = ev.rates(y, a)
    assert r["far"] == 0.5 and r["recall"] == 2 / 3
    assert r["macro_f1"] == pytest.approx(f1_score(y, a, average="macro"))


def test_causal_and_film():
    net = models.Monitor("tcn").eval()
    x = torch.randn(3, 10, len(data.NAMES) * 3)
    pid = torch.arange(3)
    before = net(x, pid)[1]
    x[:, 6:] = 100.0
    torch.testing.assert_close(before[:, :6], net(x, pid)[1][:, :6])
    assert torch.all(net.film.weight == 0)


@pytest.mark.parametrize("p", data.PROTOCOLS)
def test_gradients(p):
    x = torch.randn(3, 5, len(data.NAMES), requires_grad=True)
    loss = models.consistency(x, p, [0.48, 0.05, 0])
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0


def test_frozen_source_and_checkpoint(views, tmp_path):
    cfg = dict(models=["mlp", "tcn"], epochs=1, batch=32, device="cpu", lr=0.001)
    ps = ["bb84"]
    scores, parents, scale = study.source_scores(views, ps, False, 0, cfg, tmp_path)
    v = views["e91"]
    saved = torch.load(tmp_path / "tcn.pt", weights_only=True)
    net = models.Monitor(saved["kind"])
    net.load_state_dict(saved["state"])
    z = scale.transform(v.x, v.support, False)
    np.testing.assert_allclose(models.predict(net, z, v.code)[0], scores["tcn"]["e91"])
    assert not z[..., len(data.COMMON) : len(data.NAMES)].any()
    # Use an isolated counterfactual target view. This keeps the source arrays
    # untouched while testing that target labels/validation observations cannot
    # alter frozen-source predictions on the target test split.
    counterfactual_views = dict(views)
    counterfactual = replace(
        v,
        labels=np.zeros_like(v.labels),
        x=v.x.copy(),
    )
    counterfactual.x[counterfactual.splits["val"]] = 100
    counterfactual_views["e91"] = counterfactual
    later, _, _ = study.source_scores(counterfactual_views, ps, False, 0, cfg, tmp_path)
    for name in scores:
        np.testing.assert_array_equal(
            scores[name]["e91"][v.splits["test"]], later[name]["e91"][v.splits["test"]]
        )
    for mode in ("head", "adapter"):
        model = models.train(
            "tcn", z, v.code, np.arange(len(z)) % 2, 0, cfg, parents["tcn"], mode
        )
        for name, w in model.named_parameters():
            if not name.startswith("classifier") and not (
                mode == "adapter" and name.startswith("film")
            ):
                torch.testing.assert_close(w, parents["tcn"][name])


def test_rejections_not_double_counted(views, tmp_path):
    v = views["e91"]
    ids = v.splits["test"]
    h = ids[v.y[ids] == 0]
    path = tmp_path / "ledger.csv"
    pd.DataFrame(
        dict(
            group_id=v.groups[h],
            protocol_accept=[0] + [1] * (len(h) - 1),
            eligible_bits=7,
            emissions=100,
        )
    ).to_csv(path, index=False)
    ledger = ev.ledger(path, v)
    s = np.zeros(len(v.y))
    s[h[0]] = 1
    row = next(
        ev.evaluate(
            {},
            v,
            s,
            np.zeros(20),
            "target_reference",
            [20],
            dict(alphas=[0.05]),
            utility=ledger,
        )
    )
    assert row["fp"] == 1 and row["lost_bits"] == 0


def test_cluster_unit_and_tost():
    frame = pd.DataFrame(
        dict(acquisition=[1, 1, 2, 2], name="m", score=[0.1, 0.1, 0.3, 0.3])
    )
    r = report.paired_summary(frame, ["name"], ["score"]).iloc[0]
    assert r.score_n == 2 and r.score_mean == pytest.approx(0.2)
    assert report.tost([0.001, -0.001, 0.002, 0.003, 0], 0.01)["p"] < 0.05
    assert report.tost([0.02, 0.022, 0.017, 0.018, 0.019], 0.01)["p"] > 0.05
    np.testing.assert_allclose(report.holm([0.02, 0.5, 0.01]), [0.04, 0.5, 0.03])


def test_resume(tmp_path):
    folder = tmp_path / "job"
    task(folder, lambda _: [{"x": 1}])
    task(folder, lambda _: pytest.fail("retrained"))
    (folder / "metrics.csv").write_text("damaged")
    with pytest.raises(ValueError, match="checksum"):
        task(folder, lambda _: [])
