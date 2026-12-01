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
