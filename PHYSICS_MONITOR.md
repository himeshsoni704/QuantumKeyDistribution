# Count-aware QKD monitoring pilot

The runner evaluates the same saved observations under source thresholds, pooled
honest thresholds, and target thresholds fitted on honest calibration sessions.
It covers within-protocol monitoring and the six directed BB84, BKM07 and E91
transfers. The pooled threshold contains target honest data. The target-reference
arm also fits the target count null on honest training sessions. Both differ
from source-only transfer.

```bash
project="$HOME/Documents/QuantumKeyDistribution"
"$project/.venv/bin/python" -u run_physics_monitor.py \
  --data-root "$project/out_full_new" \
  --out "$project/out_physics_monitor_$(date +%Y%m%d-%H%M%S)" \
  --target-budgets 25 50 100 200 -1 --few-shot 5
```

The optional few-shot arms use the same labelled target sessions for scratch
and source-plus-target fitting. Both derive the target count reference from
the selected honest training sessions. The ordinary target calibration set
is additional. A budget of -1 selects the full available honest set. Requested
positive budgets exceeding the available target split are omitted.

Use `--stress-calibration N` for a separate honest stress reference if that
split supports the desired sample size. The runner reserves those simulation
sessions before scoring and excludes them from every stress test for that
protocol. With the default zero reserve, the nominal calibration policies can
still be evaluated under stress. A reserved calibration partition and a
stress test share a generator scenario and require independent session draws.
The nominal target FAR is 5 percent. Calibration with too few valid scores
explicitly disables alerts and records insufficient resolution.

The common feature comparison uses raw session QBER and peak-window QBER,
with matched logistic models using either raw rates or predictive tail scores.
The binomial and beta-binomial nulls use disclosed support and are fit on
honest sessions. Peak-window scores and combined native scores are calibrated
as session statistics. E91 CHSH is calculated from pooled per-setting signed
counts. Native score comparisons share their observation cohort and report
coverage. BB84 uses basis and decoy statistics, BKM07 uses CTRL and return
monitors, and E91 includes CHSH and joint QBER/CHSH.

The exports contain per-session scores, alerts, per-family results and
exact binomial intervals. The paired threshold table reports conditional
intervals based on the sessions whose decision changed. Fixed-score threshold
changes must leave AUROC unchanged. The low-FAR test ROC recall is a
descriptive comparison calculated from the test curve. The operational
recall column uses an independently selected threshold. The overlap control
calculates exact finite-sample power for specified Bernoulli mismatch laws.
The equal-law case is an analytic control on what QBER alone can resolve.

This pilot models an unconditional honest error rate for each fitted
protocol, with support-aware scoring. It uses preselected stress suites
rather than a model conditioned on measured channel telemetry. Finite-key
security proof and abort decisions are outside the monitor.

## Complete staged pilot

Run from the pilot branch. The data audit and evaluation run in order. The
time ranges describe the research schedule, so the script advances as soon as
each step finishes.

```bash
project="$HOME/Documents/QuantumKeyDistribution"
"$project/.venv/bin/python" -u run_physics_pilot.py \
  --data-root "$project/out_full_new" \
  --out "$project/out_staged_physics_pilot_$(date +%Y%m%d-%H%M%S)" \
  --acgan-run "$project/out_detector_smoke_20261201-093829" \
  --generate drift visibility --data-seeds 2026120103 2026120104
```

The saved-data stage uses existing test and stress sets with nominal honest
calibration. Fresh stress suites reserve 25 independently simulated honest
sessions per protocol by default. Each fresh dataset uses 64 accepted key
events, 50 ordinary sessions per original class, 45 additional sessions per
class for each calibration split and 50 stress sessions per original class.
Drift changes the drift parameter. Visibility changes the E91 simulator's
visibility parameter. BB84 and BKM07 rows in the visibility suite serve as
non-E91 reference conditions. The suites can be reduced to a single condition
or reused through `--stress-root`. Use data seeds absent from the baseline
dataset for independent confirmation. When both stress suites share a new
seed, their nominal sessions may duplicate, so count that seed once in any
nominal aggregate. Generation is CPU work and usually dominates runtime.

| Stage | Output location under each case |
|---|---|
| Data and generator audit | `audit/audit.json`, `audit/budgets.csv`, `audit/e91_chsh_by_setting.csv` |
| Matched scoring and calibration | `monitor/metrics.csv`, `monitor/predictions.csv.gz`, `monitor/calibration_scores.csv.gz` |
| Transfer and overlap diagnostics | `monitor/calibration_deltas.csv`, `monitor/qber_overlap_control.csv`, `monitor/threshold_transfer.png`, `monitor/low_far_roc.png` |
| Reports and costs | `monitor/by_key_support.csv`, `monitor/per_attack.csv`, `monitor/failure_inventory.csv`, `monitor/pilot_scale_screen.csv`, `monitor/timings.csv`, `complete.json` |

The verifier recomputes thresholds, decisions, and metrics from exported scores
and the audited session labels. It checks separate training, calibration and
evaluation groups. The fit consumes the saved train groups or a subset of
them. Stress reference groups are excluded from every evaluated stress test.
The audit distinguishes an archived data checksum from the hash of the
current simulator. Archive and generated data retain their declared versions.

AC-GAN replay is optional. It exports the auxiliary classifier's honest
calibration scores only after matching archived data hashes, recorded training
groups, archived test scores, and frozen alerts. A missing or incompatible
archive is recorded in `acgan_status.json`. PyTorch is needed for replay and
fresh simulation. The saved-data statistics and figures also need Matplotlib.

The pilot screen flags directions with at least five points of recall gain
for residual logistic over raw logistic, both observed FARs at or below the
target, and identical coverage of at least 95%. This is a screening rule.
Candidates require independent replication. The failure inventory records the
first applicable warning for each operating point. Timing rows are CPU wall
time per batch, including feature computation separately from logistic
inference. Generation time is recorded for datasets produced during the pilot.
