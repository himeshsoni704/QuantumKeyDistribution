import numpy as np
import pytest
from qkd_physics.ideal_key_pilot import fixed_budget, limit, public_tests
from qkd_physics.key_utility import accounting, read_ledger


def test_approved_output_only():
    # Second flag costs no output. Last row is outside honest utility.
    row = accounting(
        [1, 1, 1, 1, 0], [1, 1, 0, 0, 1], [1, 1, 0, 1, 1], [140, 0, 170, 220, 5000]
    )
    assert row["honest_far"] == pytest.approx(2 / 3)
    assert row["honest_incremental_aborts"] == 1
    assert row["honest_bits_before"] == 530
    assert row["honest_bits_lost"] == 140
    assert row["honest_bits_held"] == 170
    assert row["honest_bits_retained"] == 220


def test_unavailable_different_from_zero():
    assert accounting([1], [1], [1])["honest_bits_lost"] is None
    zero = accounting([1], [1], [1], [0])
    assert zero["honest_bits_lost"] == 0
    assert zero["honest_bit_loss_fraction"] is None
    assert accounting([1], [0], [0])["honest_far"] is None


@pytest.mark.parametrize(
    "args",
    [
        ([1], [1], [0], [10]),
        ([1], [1], [1], [-2]),
        ([1], [0], [1], [1.1]),
        ([1, 0], [1], [1], [1]),
    ],
)
def test_invalid_costs(args):
    with pytest.raises(ValueError):
        accounting(*args)


def test_disjoint_reference_required(tmp_path):
    path = tmp_path / "ledger.csv"
    header = "protocol,arrays_sha256,group,approved_bits,accounting_reference,separate_key_block\n"
    item = "bb84," + "1" * 64 + ",bb84:0,500,demo,yes\n"
    path.write_text(header + item)
    assert list(read_ledger(path).values()) == [500]
    for bad in [
        item + item,
        item.replace("yes", "no"),
        item.replace("demo", ""),
        item.replace("500", "-1"),
    ]:
        path.write_text(header + bad)
        with pytest.raises(ValueError):
            read_ledger(path)


def test_published_formula():
    # Independently evaluated with 42-digit decimal arithmetic.
    assert fixed_budget(18000, 2000, 0.04, 5016, 1e-10, 1e-12) == 1611
    assert fixed_budget(180000, 20000, 0.04, 50155, 1e-10, 1e-12) == 59375
    assert fixed_budget(1800, 200, 0.04, 502, 1e-10, 1e-12) == 0
    assert fixed_budget(10000, 2, 0.04, 0, 1e-10, 1e-12) == 0
    with pytest.raises(ValueError):
        fixed_budget(10000, 0, 0.04, 0, 1e-10, 1e-12)


def test_calibration_and_counts():
    assert limit(np.arange(99), 0.01) == 98
    with pytest.raises(ValueError):
        limit(np.arange(98), 0.01)
    a = public_tests(np.random.default_rng(8), 50, 1000, 0.01, 0.035)
    b = public_tests(np.random.default_rng(8), 50, 1000, 0.01, 0.035)
    np.testing.assert_array_equal(a, b)
    assert np.all(a[:, 0] <= a[:, 2] + 1e-14)
