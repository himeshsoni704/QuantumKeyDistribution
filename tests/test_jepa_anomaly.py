"""Synthetic integration checks for the honest-only anomaly runner."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import run_jepa_anomaly as runner
from test_transfer_study import fixture


class AnomalyTests(unittest.TestCase):
    def test_masking_uses_equal_counts_and_keeps_real_availability(self):
        valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1],
                              [0, 1, 0, 1, 1, 0, 1, 1, 1]], dtype=torch.bool)
        original = valid.clone()
        for mode in ('random', 'block'):
            mask = runner.pretraining_mask(valid, mode, torch.Generator().manual_seed(13), .5)
            self.assertEqual(mask.sum(1).tolist(), [4, 2])
            self.assertFalse((mask & ~runner.maskable_windows(valid)).any())
            if mode == 'block':
                for row, eligible in zip(mask, runner.maskable_windows(valid)):
                    selected = row[eligible].nonzero().flatten()
                    self.assertEqual(int(selected[-1] - selected[0] + 1), len(selected))
        torch.testing.assert_close(valid, original)

    def test_anomaly_experiment_exports_paired_scores_and_unchanged_stress_threshold(self):
        data = fixture('e91')
        data.splits['stress'] = data.splits['test'][-4:]
        data.splits['test'] = data.splits['test'][:-4]
        data.den[data.splits['stress'][-1]] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'analysis'
            with patch.object(runner, 'load_runs', return_value=data):
                runner.main(['--data-root', '/unused', '--out', str(path), '--epochs', '2',
                             '--seeds', '0', '--threads', '1', '--trees', '5', '--device', 'cpu'])
            results = pd.read_csv(path / 'metrics.csv')
            predictions = pd.read_csv(path / 'predictions.csv')
            manifest = json.loads((path / 'manifest.json').read_text())
            for split, groups in manifest['honest_groups'].items():
                expected = data.splits[split]
                self.assertEqual(groups, data.groups[expected[data.labels[expected] == 0]].tolist())
            self.assertEqual(results.detector.nunique(), 6)
            self.assertTrue(results.insufficient_resolution.all())
            self.assertTrue(np.isposinf(results.threshold).all())
            self.assertTrue((results.honest_false_alarms == 0).all())
            self.assertTrue((results.attacks_flagged == 0).all())
            self.assertTrue((results.query('split == "stress"').scored_runs == 3).all())
            self.assertEqual(predictions.score.isna().sum(), 6)
            self.assertEqual(predictions.alerted.isna().sum(), 6)


if __name__ == '__main__':
    unittest.main()
