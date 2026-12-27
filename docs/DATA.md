# Data

All data are simulated. No measured or personal data are included.

## Files in `results/`

| File | Contents | Rows | SHA-256, first 16 digits |
|---|---|---|---|
| `gate_runs.csv.gz` | Study 2: gated fusion and its baselines | 600 | `3bba242ccebbe4e2` |
| `label_budget_gains.csv.gz` | Label budget: macro-F1 gain per matched pair | 3,240 | `49bb1f130c95031d` |
| `protocol_probe.csv` | Archived protocol probes of the Study 1 networks | 30 | `2757086635fcce88` |
| `reported_values.csv` | Numbers as printed in the paper | 111 | `585dad36f1097522` |
| `short_sessions.csv.gz` | The same for two sets with 64 key bits per session | 4,560 | `663651ad618e67a6` |
| `study1_runs.csv.gz` | Study 1 and replication: one row per fit and evaluation | 1,860 | `78ad4ffe5523e172` |
| `study1_sessions.csv.gz` | Study 1: settings, split and session features of all sessions | 8,400 | `7f01319a1d71bf88` |
| `study2_runs.csv.gz` | Study 2: one row per monitor, source, target, dataset and target rate | 1,650 | `9e7091c1f99a7c44` |

- `reference/` holds the tables behind the figures of the paper. Tests compare rebuilt tables with them.
- `archived_hashes.json` holds SHA-256 values of the simulator and of the archived Study 1 arrays.
- `frozen_code.sha256` holds SHA-256 values of the research code.

## Session files

One row is one session. Empty cells mean that the quantity does not exist for this protocol.

| Column | Meaning |
|---|---|
| `protocol`, `run_id`, `seed` | protocol, session name, random seed of the session |
| `split` | `train`, `val`, `cal_A`, `cal_B`, `test` or `stress` |
| `attack`, `strength` | attack family (`honest` for none), fraction of signals attacked |
| `distance_km`, `visibility_setting`, `drift_amp` | honest settings drawn by the simulator |
| `qber_total`, `qber_z`, `qber_x` | BB84 error rate, overall and per basis |
| `qber_key` | key error rate of BKM07 and E91 |
| `qber_zc`, `qber_xc` | BKM07 error rate of reflected photons per basis |
| `gain_mu`, `gain_ratio_nu_mu` | BB84 signal gain, decoy to signal ratio |
| `gain_vs_expected` | BB84 gain divided by the gain expected at the exact simulated distance |
| `chsh_S` | E91 CHSH value |
| `k_achieved` | key bits compared |
| `N_used`, `N_generated` | rounds used and simulated |
| `dataset` | data seed, short sessions only |

`strength`, `distance_km`, `visibility_setting`, `drift_amp`, `attack_duty_cycle` and the round counts are simulator settings or bookkeeping. A detector must not use them. `gain_vs_expected` uses the exact distance, which a real link does not know. The remaining columns are further session statistics; `qkd_pipeline.py` computes them in `simulate_observations`.

## Result files

`study1_runs` identifies a fit by `study`, `stage`, `regime`, `source`, `target`, `model`, `representation`, `normalization` and training `seed`. Metrics are `auroc`, `attack_recall`, `honest_false_alarm_rate` and others, with the counts `TP`, `FP`, `TN` and `FN` where they were stored.

| `stage` or `study` | Launcher stage |
|---|---|
| `primary` | `zero_shot` |
| `individual_qber` | `qber` |
| `pairwise_baselines_common` | `repairs`, source threshold |
| `pairwise_baselines_common_norm_honest` | `repairs`, renormalised |
| `pairwise_baseline_target_honest_common` | `repairs`, threshold reset |
| `out_crossproto_full_paper` (`study`) | `architectures` |
| `replication_*` | `replication` |

`study2_runs` identifies a result by `seed` (dataset), `source` (labels), `protocol` (tested), `model` and `alpha`. `recall` is the share of all attacked test sessions that raise an alarm, and `recall_1` to `recall_5` are the same per attack family, in the order of `ATTACKS` in `paper/common.py`.

| `model` | Name in the paper |
|---|---|
| `qber` | QBER rule |
| `static_errors`, `static_delivery`, `static` | errors, delivery, both, against a fixed honest reference |
| `static_scan` | scan monitor |
| `free`, `free_scan` | learned forecast |
| `physics`, `physics_scan` | forecast constrained by the measurement laws |

## Window-level data

The detectors read arrays with 50 windows per session. They are not in the repository. `python -m experiments.run data --root runs` generates them from the seed and checks them against the archived hashes. Each protocol folder then contains:

| File | Contents |
|---|---|
| `arrays.npz` | `num` and `den`, sessions × windows × 26 features; the statistic is `num / den` |
| `runs.csv` | session name, seed and label (0 is honest) |
| `splits.json` | session indices per split |
| `eval_meta.json` | simulator settings per session, for evaluation only |
| `../feature_schema.json` | names of the 26 features |
