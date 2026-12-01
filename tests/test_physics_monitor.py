"""Checks for count semantics and threshold-only comparisons."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from scipy.stats import binom

from qkd_transfer.physics_monitor import CHSH_SETTINGS, HonestCountModel, chsh
from run_physics_monitor import calibration_deltas, overlap_control, score_metrics


class PhysicsMonitorTests(unittest.TestCase):
    def test_binomial_tails_consider_support(self):
        model = HonestCountModel(.05)
        values = model.score(np.array([1, 10, 0]), np.array([10, 100, 0]))
        np.testing.assert_allclose(values[:2], -binom.logsf([0, 9], [10, 100], .05))
        self.assertGreater(values[1], values[0])
        self.assertTrue(np.isnan(values[-1]))

    def test_chsh_aggregates_by_setting(self):
        data = SimpleNamespace(names=CHSH_SETTINGS,
                               num=np.array([[[1, -1, 1, 1], [-9, -9, 9, 9]]]),
                               den=np.array([[[1, 1, 1, 1], [9, 9, 9, 9]]]))
        score, _, support = chsh(data)
        np.testing.assert_allclose(score, [2.2])
        np.testing.assert_array_equal(support, [[10, 10, 10, 10]])

    def test_equal_laws_have_equal_power_and_size(self):
        for row in overlap_control(.05):
            self.assertLessEqual(row["exact_far"], .05)
            if row["honest_rate"] == row["alternative_rate"]:
                self.assertEqual(row["exact_power"], row["exact_far"])

    def test_threshold_transfer_uses_equal_rankings_and_paired_changes(self):
        labels, scores = np.array([0, 0, 1, 1]), np.array([.1, .6, .5, .8])
        rows = []
        for policy, threshold in [("source_frozen", .4), ("honest_target_threshold", .7)]:
            stats, _ = score_metrics(labels, scores, threshold, .05)
            rows.append(dict(source="bb84", target="e91", model="fixed", split="test",
                             calibration=policy, budget=25, threshold=threshold,
                             insufficient_resolution=False, **stats))
        delta = calibration_deltas(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(delta.far_change, -.5)
        self.assertEqual(delta.recall_change, -.5)
        self.assertLessEqual(delta.far_change_ci_high, 0.)


if __name__ == "__main__":
    unittest.main()
