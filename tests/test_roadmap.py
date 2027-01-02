"""The follow-up experiments: simulation, monitors, key length, solvers and the runner."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import qkd_pipeline as sim
from paper.common import ROOT
from paper.error_model import far, study2
from qkd_physics.diagnostics import fixed_run
from qkd_physics.loss_pilot import run as loss_pilot
from roadmap import b1, e1, e2, e3, g1, h1, h1_advance, h1_explore, h1_public, h2, h3, h5, l3, monitors, o3, run_all, sessions
from roadmap.common import Run, alarm_row, write_table

COUNTS = dict(train=(24, 12), val=(8, 6), cal_A=(8, 4), cal_B=(30, 0), test=(12, 6))


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    return sessions.cohort(tmp_path_factory.mktemp("cohort") / "5", 5, COUNTS, 8, 1500, 1)


@pytest.fixture(scope="module")
def views(cohort):
    return {p: monitors.static_view(d) for p, d in sessions.load(cohort).items()}


@pytest.mark.parametrize("protocol", ["bb84", "bkm07", "e91"])
def test_sessions_equal_those_of_study_2(protocol):
    """With a constant attack the new generator repeats the archived one draw by draw."""
    attack = dict(bb84="blocking", bkm07="symmetric_attack", e91="ancilla")[protocol]
    noise = dict(error=0.03, visibility=0.95, distance=12.0)
    plan = sessions.block(attack, 0.4, 2, 3, 6)
    a, b = sessions.simulate((protocol, plan, noise, 9, 1500))
    old = fixed_run(protocol, attack, 0.4, noise, 3, 2, 9, windows=6, rounds_per_window=1500)
    np.testing.assert_array_equal(a, np.asarray(old[0], "float32"))
    np.testing.assert_array_equal(b, np.asarray(old[1], "float32"))


def test_cohort_design(cohort):
    rows = sessions.table(cohort, "bb84")
    splits = json.loads((cohort / "bb84" / "splits.json").read_text())
    matched = rows[rows.attack == "pns_matched"]
    assert set(matched.index) <= set(splits["test"])
    assert matched.distance.min() >= sessions.MATCHED_PNS_KM
    assert (rows.label.iloc[splits["cal_B"]] == 0).all()
    assert json.loads((cohort / "bb84" / "config.json").read_text())["data_origin"] == "SIMULATED"


def test_fixed_reference_monitors_equal_the_archived_code(cohort, views, tmp_path):
    from argparse import Namespace

    settings = dict(epochs=1, seed=11, device="cpu", scan=True)
    # The archived program writes its settings as JSON and cannot store path objects.
    settings.update(data_root=str(cohort), out=str(tmp_path / "out"), intensities=None)
    loss_pilot(Namespace(**settings))
    for source in views:
        head = monitors.fit_head(views[source].scan_features, views[source])
        for target, view in views.items():
            ids = view.ids("test")
            with np.load(tmp_path / "out" / f"{source}_to_{target}.npz") as z:
                np.testing.assert_allclose(monitors.score(head, view.scan_features)[ids], z["static_scan"])


def test_seeds_of_trials_and_real_runs_differ():
    assert len(e1.SEEDS) == 10
    assert not set(e1.SEEDS) & set(e1.TRIAL_SEEDS)
    assert not set(e1.SEEDS) & {841, 842, 843, 844, 845}


def test_committed_predictions_follow_from_the_formula():
    committed = pd.read_csv(e1.PREDICTIONS)
    pd.testing.assert_frame_equal(committed, e1.predictions(), rtol=1e-3, atol=1e-6)
    assert len(committed) == 18


def test_preregistration_names_the_seeds():
    text = (ROOT / "docs" / "PREREGISTRATION.md").read_text()
    assert str(e1.SEEDS[0]) in text and str(e1.SEEDS[-1]) in text


def test_primary_analysis_recovers_a_perfect_prediction():
    rng, rows = np.random.default_rng(0), []
    for dataset in range(10):
        for alpha in (0.01, 0.05):
            for source, target in e1.PAIRS:
                exact = far(*study2()[target], 0.06)
                value = np.clip(exact + rng.normal(0, 0.01), 0, 1)
                keys = dict(dataset=dataset, model="qber", procedure="source threshold", alpha=alpha)
                rows.append(dict(keys, source=source, target=target, threshold=0.06, far=value))
    _, table = e1.primary(pd.DataFrame(rows), 100_000)
    main = table[table.primary]
    assert len(main) == 6 and main.within_margin.all() and (main.p_equivalence_holm < 0.05).all()


def test_primary_analysis_survives_a_direction_without_scatter():
    rng, rows = np.random.default_rng(0), []
    taus = dict(bb84=0.0667, bkm07=0.1262, e91=0.0605)
    for dataset in range(10):
        for source, target in e1.PAIRS:
            # BKM07 to E91 is zero in every dataset, as expected in the real run.
            exact = far(*study2()[target], taus[source])
            value = 0.0 if exact < 1e-3 else exact + rng.normal(0, 0.005)
            keys = dict(dataset=dataset, model="qber", procedure="source threshold", alpha=0.01)
            rows.append(dict(keys, source=source, target=target, threshold=taus[source], far=value))
    _, table = e1.primary(pd.DataFrame(rows), 100_000)
    main = table[table.primary]
    assert len(main) == 6 and (main.p_equivalence_holm < 0.05).all() and main.within_margin.all()


@pytest.mark.parametrize("protocol", ["bb84", "bkm07", "e91"])
def test_drift_term_describes_the_simulator(protocol):
    bits, drift, width = 250, 1.0, 1.0
    seeds = np.random.SeedSequence(3).spawn(150)
    counts = np.array(e2.chunk([(protocol, bits, width, drift, s) for s in seeds]))
    rate = counts[:, 0] / bits
    q = e2.settings(protocol, width, drift)
    spread = np.sqrt(q.var() + q.mean() / bits)
    assert abs(rate.mean() - q.mean()) < 4 * spread / np.sqrt(len(rate))
    assert np.isfinite(rate).all()


def test_gaussian_threshold_is_the_midpoint_for_equal_spreads():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    assert e3.gaussian_threshold(x, x + 3) == pytest.approx(x.mean() + 1.5, abs=0.01)


def test_sequential_statistics_use_the_past_only(views):
    obs = views["bkm07"].obs
    full = monitors.causal_scan_path(obs.k, obs.n)
    np.testing.assert_allclose(monitors.causal_scan_path(obs.k[:, :5], obs.n[:, :5]), full[:, :5])
    k, n = np.full((1, 6), 20.0), np.full((1, 6), 100.0)
    for path in (monitors.cusum_path, monitors.ratio_path):
        assert (np.diff(path(k, n, 0.05, 0.2)[0]) > 0).all()
        assert path(np.zeros((1, 6)), n, 0.05, 0.2).max() <= 0


def test_physical_residual_is_standardised(views):
    for view in views.values():
        honest = view.ids("train", honest=True)
        score = monitors.physical_residual(view)[honest]
        assert np.isfinite(score).all() and abs(np.median(score)) < 3


def test_simulated_blocks_are_marked_and_refused_as_real(tmp_path):
    run = Run(tmp_path, 1, smoke=True)
    h1.run(run)
    table = pd.read_csv(tmp_path / "tables" / "TRIAL_H1_SIMULATED_observed_and_predicted.csv")
    assert table.data_origin.str.contains("SIMULATED").all()
    with pytest.raises(ValueError, match="SIMULATED"):
        h1.run(run, tmp_path / "h1" / "SIMULATED_blocks.csv")


def test_measured_blocks_are_checked(tmp_path):
    good = h1.simulated_blocks(300).drop(columns="data_origin")
    good.to_csv(tmp_path / "blocks.csv", index=False)
    h1.run(Run(tmp_path, 1), tmp_path / "blocks.csv")
    assert (tmp_path / "tables" / "H1_MEASURED_observed_and_predicted.csv").exists()
    good.assign(n_errors=good.n_bits + 1).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="error counts"):
        h1.read_blocks(tmp_path / "bad.csv")


def test_beta_fit_predicts_the_rate_of_independent_blocks():
    rng = np.random.default_rng(1)
    n = np.full(20000, 2000)
    k = rng.binomial(n, rng.beta(90, 2910, len(n)))
    a, b = h1.beta_fit(k, n)
    assert h1.predicted_far(n, 0.038, a, b) == pytest.approx((k / n > 0.038).mean(), abs=0.01)


def test_adaptive_threshold_keeps_the_long_run_rate_under_drift():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=3000) + np.r_[np.zeros(300), np.linspace(0, 4, 2700)]
    rate = {m: (h2.decide(scores, np.zeros(3000), 300, m) == 1).mean() for m in ("fixed", "adaptive")}
    assert rate["fixed"] > 0.4
    assert rate["adaptive"] == pytest.approx(h2.ALPHA, abs=0.02)


def test_deviation_ignores_scale():
    x = np.random.default_rng(0).normal(size=(500, 3))
    np.testing.assert_allclose(h3.Deviation(x)(x), h3.Deviation(x * 100)(x * 100), rtol=1e-3)


def test_block_counts_agree_with_the_pulse_simulator():
    pulses, distance, error, strength = 2_000_000, 10.0, 0.04, 0.5
    r = sim.simulate_bb84_decoy(
        pulses, distance, "intercept_resend", strength, rng=np.random.default_rng(2), e_detector=error
    )
    detected, wrong = h5.block(
        np.random.default_rng(3), pulses, np.full(400, distance), np.full(400, error), strength
    )
    for basis in (0, 1):
        for j in range(2):
            use = r["sift"] & (r["bas_A"] == basis) & (r["k"] == j)
            errors = (use & (r["bit_A"] != r["bit_B"])).sum()
            for seen, drawn in ((use.sum(), detected[basis, :, j]), (errors, wrong[basis, :, j])):
                assert abs(seen - drawn.mean()) < 5 * drawn.std()


def test_key_length_behaves():
    rng = np.random.default_rng(0)
    rates = []
    for pulses in (10**5, 10**10, 10**13):
        (n, t), (m, w) = h5.block(rng, pulses, np.array([10.0]), np.array([0.02]), 0.0)
        rates.append(h5.key_length(n, m.sum(1), t, w)[0] / pulses)
    assert rates[0] == 0 < rates[1] < rates[2]
    # Never more than the asymptotic decoy rate with one key basis.
    link = sim.channel_model(10.0, e_detector=0.02)
    signal = sim.MU_SIGNAL * np.exp(-sim.MU_SIGNAL) * link["Y1"] * (1 - h5.h2(link["e1"]))
    decoys = (h5.P * h5.MU * np.exp(-h5.MU)).sum() * link["Y1"] * (1 - h5.h2(link["e1"]))
    assert 0.25 * signal * 0.3 < rates[2] < 0.25 * decoys
    (n, t), (m, w) = h5.block(rng, 10**10, np.array([10.0]), np.array([0.02]), 1.0)
    assert h5.key_length(n, m.sum(1), t, w)[0] == 0


def test_attack_search_finds_a_known_optimum():
    check = o3.known_answer()
    assert check["found_information"] == pytest.approx(check["exact_information"], rel=0.02)
    assert check["found_information"] <= check["exact_information"] * 1.0001


def test_information_of_an_attacker():
    assert o3.information("intercept_resend", 1.0, 1.0, 20.0)[0] == 0.5
    assert o3.information("pns", 1.0, 1.0, 20.0)[0] > 0.99
    # Matched splitting reveals the share of detections that come from multi-photon pulses.
    link, mu = sim.channel_model(20.0), sim.MU_SIGNAL
    single = mu * np.exp(-mu) * link["eta"]
    expected = 1 - (single + link["Y0"]) / link["gain"]
    assert o3.information("pns_matched", 1.0, 1.0, 20.0)[0] == pytest.approx(expected, abs=0.01)


def test_game_solver():
    for row in l3.solver_check():
        assert row["found_value"] == pytest.approx(row["exact_value"], abs=1e-9)


def test_transfer_game_solver():
    for row in g1.solver_check():
        assert row["found_value"] == pytest.approx(row["exact_value"], abs=1e-9)
        assert row["gap"] < 1e-9


def test_transfer_game_information():
    assert g1.information("bb84", "intercept_resend", 1.0, 1.0) == 0.5
    assert g1.information("bkm07", "symmetric_attack", 1.0, 1.0) == 0.75
    # E91 from the simulator: Eve's outcome against Alice's bit at the key settings.
    total = 0
    for a, b in sim.KEY_PAIRS:
        for angle in sim.EVE_BASES:
            p = sim.joint_probs(sim.RHO_SINGLET, sim.ALICE_ANGLES[a], angle)
            joint = np.array([[p[x, y] for y in (1, -1)] for x in (1, -1)])
            part = joint / np.outer(joint.sum(1), joint.sum(0))
            total += (joint * np.log2(np.where(joint > 1e-12, part, 1))).sum() / 8
    assert g1.information("e91", "intercept_resend", 1.0, 1.0) == pytest.approx(total)


def test_transfer_game_prefers_a_better_monitor():
    known, far = np.array([0.1, 0.5]), np.full((2, 2), 0.01)
    detected = np.repeat([[[0.1, 0.2], [0.6, 0.9]]], 2, axis=0)
    weak, _ = g1.play(np.array([0]), detected, far, known, 0.01)
    good, _ = g1.play(np.array([1]), detected, far, known, 0.01)
    assert (weak["value"], good["value"]) == pytest.approx((0.4, 0.05))
    # A rule with ten times too many false alarms may be used one time in ten only.
    diluted, _ = g1.play(np.array([1]), detected, far * 10, known, 0.01)
    assert diluted["value"] == pytest.approx(0.5 * (1 - 0.1 * 0.9))


def test_alarm_row_leaves_out_families_that_do_not_count():
    row = alarm_row([1, 0, 1, 0], [0, 0, 1, 2], ["a", "b"], pooled=["a"])
    assert (row["far"], row["recall"], row["recall_b"]) == (0.5, 1.0, 0.0)


def test_trial_tables_are_marked(tmp_path):
    write_table(Run(tmp_path, 1, smoke=True), "E1", "x", [dict(a=1)])
    assert [p.name for p in (tmp_path / "tables").iterdir()] == ["TRIAL_E1_x.csv"]


def test_runner_goes_on_after_a_failure_and_skips_finished_parts(tmp_path, monkeypatch, capsys):
    calls = []

    def execute(run, name, real):
        calls.append(name)
        (run.folder("status") / f"{name}.json").write_text(json.dumps(dict(finished=name != "H1"), indent=2))
        return dict(finished=name != "H1")

    monkeypatch.setattr(run_all, "execute", execute)
    command = ["--root", str(tmp_path / "r"), "--only", "H1", "H5"]
    assert run_all.main(command) == 1
    assert calls == ["H1", "H5"]
    run_all.main(command)
    assert calls == ["H1", "H5", "H1"]


def test_returned_file_has_no_paths_of_this_computer(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all.Path, "home", lambda: run_all.Path("/home/someone"))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "a.log").write_text(
        f"{ROOT}/x {tmp_path}/w /home/someone/y /home/other/z C:\\Users\\me\\q"
    )
    (tmp_path / "weights.pt").write_bytes(b"0")
    with zipfile.ZipFile(run_all.pack(tmp_path)) as archive:
        assert "weights.pt" not in archive.namelist()
        text = archive.read("logs/a.log").decode()
    assert "someone" not in text and "other" not in text and "Users\\me" not in text and str(ROOT) not in text
    assert str(tmp_path) not in text


def test_every_part_has_a_module_and_a_command(tmp_path):
    run = Run(tmp_path, 2)
    for name in run_all.names():
        assert run_all.child(run, name, None)[0] == "-m"
    for name in run_all.ROADMAP:
        assert (ROOT / "roadmap" / f"{name.lower()}.py").exists()


def test_public_measurements(tmp_path):
    rng = np.random.default_rng(3)
    levels = np.repeat(np.arange(5, 15, 0.5), 200)
    rate = 0.01 + 0.002 * (levels - 5)

    def table(rate, bits):
        return pd.DataFrame(dict(VOA_dB=levels, QBER=rng.binomial(bits, rate) / bits))

    table(rate, 2000).to_csv(tmp_path / "characterisation_new_full_sweep.csv", index=False)
    (found, note) = h1_public.read(tmp_path / "characterisation_new_full_sweep.csv")
    assert list(found) == ["new"] and note["rows"] == len(levels)
    names = dict(VOA_dB="level", QBER="q")
    old, other = table(rate + 0.003, 3000).rename(columns=names), table(rate, 1000).rename(columns=names)
    cases, _, decision = h1_public.summary(
        h1_public.compare({"old": old}, {"new": found["new"], "other": other})
    )
    assert cases.informative.any()
    assert cases[cases.informative].error_formula.max() < 0.05
    assert decision[decision.rule == "formula"].mean_error.max() < 0.03
    # Percent values and runs are recognised.
    runs = table(rate, 2000).assign(Run=np.arange(len(levels)) % 2)
    runs.QBER = 100 * rate
    runs.to_csv(tmp_path / "runs.csv", index=False)
    found, _ = h1_public.read(tmp_path / "runs.csv")
    assert len(found) == 2 and max(g.q.max() for g in found.values()) < 0.05


def test_random_halves_undo_sorting():
    """Readings sorted by QBER break the planned split and not the random one."""
    rng = np.random.default_rng(3)

    def recording(shift):
        rows = [(v, rng.binomial(4000, q + shift) / 4000) for v, q in ((10, 0.03), (12, 0.04), (14, 0.05)) for _ in range(300)]
        return pd.DataFrame(rows, columns=["level", "q"])

    source, target = recording(0), recording(0.006).sort_values(["level", "q"])
    planned = h1_public.compare({"a": source}, {"b": target})
    repeat = h1_explore.explore({"a": source}, {"b": target}, splits=5)
    worst = (planned.formula - planned.observed).abs().max()
    assert (repeat.formula - repeat.observed).abs().groupby(repeat.variant).mean().max() < 0.02 < worst
    assert set(repeat.variant) == {"A", "B"}


def test_threshold_before_any_honest_reading():
    """The law of earlier recordings gives the intended rate on a later one of the same system."""
    rng, truth = np.random.default_rng(5), np.log([0.02, 1e-4])

    def recording(levels):
        q = rng.binomial(12000, h1_advance.law(levels, truth)) / 12000
        return pd.DataFrame(dict(level=levels, q=q))

    known = [h1_advance.learn(recording(np.repeat(np.arange(6, 28, 0.1), 3))) for _ in range(2)]
    later = recording(np.repeat([9.0, 12.0, 24.0], 4000))
    tau = h1_advance.advance(known, later.level, 0.05)
    assert abs((later.q > tau).mean() - 0.05) < 0.015
    assert h1_advance.chance(15, [300], [300], 0.05) > 0.2 > 0.001 > h1_advance.chance(60, [300], [300], 0.05)


def test_bkm07_definitions_plan_is_fixed():
    assert not set(b1.SEEDS) & (set(e1.SEEDS) | set(e1.TRIAL_SEEDS) | set(b1.TRIAL_SEEDS))
    pd.testing.assert_frame_equal(pd.read_csv(b1.PREDICTIONS), b1.predictions(), rtol=1e-3, atol=1e-6)
    text = (ROOT / "docs" / "BKM07_DEFINITION_PLAN.md").read_text()
    assert str(b1.SEEDS[0]) in text and str(b1.SEEDS[-1]) in text
    # The returned bit is the definition of E1, so its predictions are those of E1.
    both = b1.predictions().query("definition == 'returned'").merge(e1.predictions(), on=["alpha", "source", "target"])
    assert len(both) == 10
    np.testing.assert_allclose(both.predicted_far_x, both.predicted_far_y, atol=1e-12)


def test_bkm07_definitions_follow_their_error_laws():
    e, rounds = 0.04, 400_000
    noise = dict(error=e, visibility=0.95, distance=5.0)
    names = list(sim.FEATURES)

    def errors(attack, strength):
        num, den = sessions.simulate(("bkm07", [(attack, strength)], noise, 3, rounds))
        return {k: v[0] for k, v in b1.error_rates("bkm07", num[None], den[None], names).items()}

    honest = errors("none", 0.0)
    assert honest["sent"] == pytest.approx(e, abs=0.01)
    assert honest["returned"] == pytest.approx(2 * e * (1 - e), abs=0.013)
    assert honest["ctrl"] == pytest.approx(2 * e * (1 - e), abs=0.008)
    # An attack on the way back leaves the sent-bit error alone and raises the two others.
    attacked = errors("return_attack", 1.0)
    assert attacked["sent"] == pytest.approx(e, abs=0.01)
    assert min(attacked["returned"], attacked["ctrl"]) > 0.25


def test_bkm07_information_about_both_bits():
    """Count all cases: is a leg attacked, and does Eve use the key basis (0) there?"""
    for family, share in dict(symmetric_attack=1, asymmetric_attack=0.25, return_attack=0).items():
        for s in (0.2, 1.0):
            bob = alice = 0
            for forward, first, back, second in np.ndindex(2, 2, 2, 2):
                f = share * s
                p = (f if forward else 1 - f) * (s if back else 1 - s) / 4
                read, read_back = forward and first == 0, back and second == 0
                bob += p * bool(read or read_back)
                # A forward measurement in the other basis makes Bob's bit independent of Alice's.
                alice += p * bool(read or (read_back and not forward))
            assert b1.information(family, s, 1.0, "bit of Bob") == pytest.approx(bob)
            assert b1.information(family, s, 1.0, "bit sent by Alice") == pytest.approx(alice)
        if family != "return_attack":
            assert b1.information(family, 0.3, 0.5, "bit of Bob") == g1.information("bkm07", family, 0.3, 0.5)


def test_bkm07_swapped_dataset(cohort, tmp_path):
    new = sessions.load(b1.swapped(cohort, tmp_path, "ctrl"))["bkm07"]
    old = sessions.load(cohort)["bkm07"]
    j = list(old.names).index("qber_key")
    k, n = b1.pooled(old.num, old.den, list(old.names), ("qber_zc", "qber_xc"))
    np.testing.assert_array_equal(new.num[..., j], k)
    np.testing.assert_array_equal(new.den[..., j], n)
