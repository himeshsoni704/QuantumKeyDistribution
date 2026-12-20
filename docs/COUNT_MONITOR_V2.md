# Count-aware QKD monitoring experiments

Based on physics-observability-20261209 (f49da98). Use a separate worktree and output root. Other experimental branches, including v05, are independent and have not been merged. This release extends the observable-count benchmark. Historical model outputs remain separate. See EXPERIMENT_GUIDE.md for dependencies and older analyses.

## Run from the new worktree

Use the existing physics environment or create a separate virtual environment with torch and requirements-physics.txt. Set QKD_PYTHON to its absolute python path. On Linux run

```bash
export QKD_PYTHON=/home/himesh/Documents/QuantumKeyDistribution/.venv-physics/bin/python
P="$QKD_PYTHON"
BASE=/home/himesh/Documents
DATA="$BASE/QuantumKeyDistribution/out_full_new"
df -h "$BASE"
"$P" -m pytest -q tests test_research_extension.py
bash run_evidence_v2.sh pilot "$BASE/evidence_smoke_01"
"$P" -m qkd_physics.benchmark plan --config configs/physics/evidence.json
```

Pilot uses 430 generated sessions over three protocols, five windows, 1,000 emissions/window, two epochs, 100 honest calibration sessions per protocol and five bootstrap draws for training smoke checks. Use a fresh root for each pilot. Test samples are too small for performance claims.

### Honest forecasts on historical arrays

```bash
for seed in 0 1 2 3 4; do
  DIR="$BASE/evidence_monitor_$seed"
  "$P" -m qkd_physics.monitor --data-root "$DATA" --out "$DIR" --seed "$seed" --device cuda || break
  "$P" -m qkd_physics.strata --data-root "$DATA" --out "$DIR" || break
done
```

Monitor uses a new directory per run, saves checkpoints, provenance, held-out scores, metrics.csv and complete.json. It is separate from the resumable supervised matrix. strata.csv reports paired differences versus pooled error at independently calibrated cutoffs. Group label 0 is honest, so a positive difference there means *more false alarms*. Other labels measure detection. Intervals are empirical percentile bootstrap for paired session differences with thresholds held fixed. Sparse strata may give degenerate intervals. Do not claim significance from those, or pool model seeds as independent datasets. Compare targets at both 1% and 5%, report achieved test FAR and abstention counts. Partial AUROC is standardised. Test precision depends on class prevalence.

### Supervised matrix and resume

```bash
nohup bash run_evidence_v2.sh full "$BASE/evidence_full_01" "$DATA" > "$BASE/evidence_full_01.log" 2>&1 < /dev/null &
tail -F "$BASE/evidence_full_01.log"
```

Repeat the same full command for checkpoint resume, using append redirection to retain the old log. Check benchmark/status.json and benchmark/results.csv. The focused matrix has 4,690 fits before optional extra studies. Models are logistic, RF, MLP, TCN and physics_multibranch. Five initialization seeds, six directions, within, LOPO, joint and applicable few-shot methods. Only common and portable_v2 support unseen protocols. Full and rich_v2 include protocol-specific masks that may reveal protocol. A private-only target expert cannot be trained zero-shot. For the earlier architecture sweep use configs/physics/full.json in a separate output. Do not resume older experiments with changed source hashes.

### Separate fixed-emission datasets

```bash
"$P" -m qkd_physics.cohort --out "$BASE/cohort_71" --seed 71 --per-class 300 --calibration 1000 --windows 50 --rounds 1000
"$P" -m qkd_physics.cohort --out "$BASE/shift_71" --seed 71 --per-class 300 --calibration 1000 --windows 50 --rounds 1000 --shift
```

Use either directory as DATA with new outputs. Equal seeds here intentionally match the development splits. Shift changes only test settings (bursty profile and 35 km where distance applies). Refit deterministically and verify identical pre-test models for strict comparisons. Repeat with new cohort seeds for independent data. Change rounds per window for observation budgets. These budgets control emissions, not accepted bits. Attack strength, position and duration are sampled, not a balanced factorial. Metadata is used for analysis only. Test groups can be sparse. BB84 includes a matched PNS control, so historical aggregate scores with a different class mixture are not directly comparable.

## How to interpret the code

* evidence.py uses signed square-root binomial deviance against the strictly preceding cumulative rate with Jeffreys smoothing. This prefix is untrusted and may absorb persistent changes. Keep absolute rates and support alongside it. Detection rate denominators refer to different events across protocols. Test support-only shortcuts and ablate delivery features, especially on exact-key sessions.
* rich_v2 adds BB84 per-intensity changes, BKM07 directional differences and E91 setting-count weighted visibility fitting. It inherits the original decoy residual only when public intensities are known. The BKM07 joint disagreement requires paired disclosed rounds. New cohorts store it, old marginal totals cannot reconstruct it. E91 estimates are unconstrained diagnostics and can leave the physical range at low counts. Singular designs are masked.
* forecast.py fits separate lagged GRU and TCN predictors per protocol on honest training and validation only. Binomial and beta-binomial objectives omit the parameter-independent combinatorial term. The beta-binomial peak NLL uses full probabilities. Other scan statistics use the forecast mean and binomial working variance, even for beta-binomial training. Inspect calibration by count because raw surprise depends on support. These predictors cover key errors only.
* monitor.py compares constant reference, pooled and mean QBER, two-sided CUSUM, peak and multiscale scans. Each score uses its own session-level cal_B honest cutoff with strict greater-than. Insufficient support gives a missing operating point. No key observations means abstention. This correction applies to this monitor, not historical baselines. The supervised matrix retains its previous threshold contract.
* Cohorts call the historical simulator separately per window. Optical memory resets at boundaries. Time is emission index. These are offline stress tests, with no continuous-device or real-time latency claim. Test-bit disclosure has a key cost. Anomaly evidence does not establish eavesdropping or key security.
* Primary contrast to preregister before confirmation is recall improvement at 1% intended FAR against pooled QBER, with achieved FAR, by attack and independent dataset. Select architecture using validation, keep final test untouched. The exploratory scans require independent confirmation. A positive transfer gain over scratch can still lose to QBER.

Remaining research includes continuous hardware state, matched raw legacy ML features, separate physical likelihood forecasters for gains and joint entanglement outcomes, independent hardware traces, and end-to-end streaming calibration. No improvement or novelty follows from passing smoke tests.
