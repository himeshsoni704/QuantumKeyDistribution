"""The paper's numbers, tables and figures follow from the archived results."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import qkd_pipeline as sim
from experiments.generate_study1 import configuration, sessions
from experiments.run import STAGES, commands
from paper import build_data, check_values, error_model, exploratory, figures, simulator_checks, tables
from paper.common import REFERENCE, RESULTS, ROOT, binomial_interval, holm, result, threshold

SHA = json.loads((RESULTS / "archived_hashes.json").read_text())


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    build_data.build(out)
    return out


@pytest.fixture(scope="session")
def exploratory_tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("exploratory")
    for analysis in exploratory.ANALYSES:
        analysis().to_csv(out / f"{analysis.__name__}.csv", index=False)
    return out


def test_simulator_is_the_archived_one():
    digest = hashlib.sha256((ROOT / "qkd_pipeline.py").read_bytes()).hexdigest()
    assert digest == SHA["simulator_sha256"]


def test_research_code_is_unchanged():
    """Files taken over from the research history, with their original content."""
    lines = (ROOT / "results" / "frozen_code.sha256").read_text().splitlines()
    assert len(lines) > 30
    for line in lines:
        digest, name = line.split()
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("name", sorted(p.stem for p in REFERENCE.glob("*.csv")))
def test_rebuilt_table_equals_the_one_in_the_paper(data, name):
    new, old = pd.read_csv(data / f"{name}.csv"), pd.read_csv(REFERENCE / f"{name}.csv")
    pd.testing.assert_frame_equal(new, old, check_exact=False, rtol=1e-9, atol=1e-9, check_like=True)


def test_numbers_quoted_in_the_text(data, exploratory_tables):
    reported = pd.read_csv(RESULTS / "reported_values.csv", dtype=str, keep_default_na=False)
    status = check_values.compare(check_values.compute(data, exploratory_tables), reported)
    assert not (status.status == "DIFFERS").any(), status[status.status == "DIFFERS"]
    # The information limit takes a minute to simulate and has its own script.
    assert status[status.status == "not computed"].key.str.startswith("information_limit").all()


def test_tables_and_figures_are_written(data, tmp_path):
    tables.write(data, tmp_path / "tables")
    figures.draw(data, tmp_path / "figures")
    assert len(list((tmp_path / "tables").glob("*.tex"))) == 10
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 8


@pytest.mark.parametrize(
    "protocol, index", [("bb84", 0), ("bb84", 700), ("bkm07", 3), ("e91", 11), ("e91", 900)]
)
def test_simulator_regenerates_archived_sessions(protocol, index):
    cfg = configuration("unused", [protocol])
    job = next(s for s in sessions(cfg) if s[1] == index)
    _, _, attack, seed, stress = job
    _, _, features = sim.simulate_observations(cfg, protocol, attack, seed, stress)
    archived = result("study1_sessions.csv.gz").set_index("run_id").loc[f"{protocol}_{index:06d}"]
    assert archived.seed == seed and archived.attack == ("honest" if attack == "none" else attack)
    for name, value in features.items():
        name = name.lstrip("_")
        if name in archived and isinstance(value, (int, float)) and np.isfinite(value):
            assert float(archived[name]) == pytest.approx(float(value), abs=1e-9), name


def test_simulated_statistics_agree_with_closed_forms():
    assert simulator_checks.checks(1_000_000).z.abs().max() < 4


def test_false_alarm_equation_agrees_with_direct_sampling():
    rng = np.random.default_rng(1)
    q = error_model.e91_qber(rng.uniform(0.85, 0.99, 200_000))
    sampled = (rng.binomial(2000, q) / 2000 > 0.0415).mean()
    assert error_model.far(*error_model.study1()["e91"], 0.0415) == pytest.approx(sampled, abs=0.005)


def test_false_alarm_equation_needs_a_rate_above_the_threshold():
    # 2 errors in 100 equal the threshold and do not alarm; 3 do.
    assert error_model.far(np.array([0.02]), 100, 0.02) == pytest.approx(
        1 - sum(_binomial(100, k, 0.02) for k in range(3))
    )


def _binomial(n, k, p):
    from math import comb

    return comb(n, k) * p**k * (1 - p) ** (n - k)


def test_threshold_rank():
    scores = np.arange(1, 201)
    assert threshold(scores, 0.05) == 191
    assert threshold(np.arange(18), 0.05) is None and threshold(np.arange(19), 0.05) == 18
    assert threshold(np.arange(98), 0.01) is None and threshold(np.arange(99), 0.01) == 98


def test_holm_and_exact_intervals():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert binomial_interval(0, 30) == pytest.approx((0, 0.1157), abs=1e-4)
    assert binomial_interval(30, 30) == pytest.approx((0.8843, 1), abs=1e-4)


def test_no_session_is_in_two_splits():
    table = result("study1_sessions.csv.gz")
    assert (
        not table.duplicated(["protocol", "run_id"]).any()
        and not table.duplicated(["protocol", "seed"]).any()
    )
    assert set(table.split) == {"train", "val", "cal_A", "cal_B", "test", "stress"}


@pytest.mark.parametrize("stage", STAGES)
def test_every_stage_has_commands(stage, tmp_path):
    for smoke in (False, True):
        steps = commands(stage, tmp_path, smoke=smoke)
        assert steps and all(str(out).startswith(str(tmp_path)) for out, _ in steps)
