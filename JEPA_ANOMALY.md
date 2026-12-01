# Honest-only anomaly detection

This experiment reuses saved QKD sufficient statistics. The default is E91
with the full feature schema, including protocol-specific measurements such
as CHSH where available. Use `--schema common` to repeat it with key-disagreement
features. The simulator's original honest noise and drift settings are kept.

## Run on the experiment host

From a checkout of `codex/qkd-jepa-anomaly`:

```bash
project="$HOME/Documents/QuantumKeyDistribution"
out="$project/out_e91_jepa_anomaly_$(date +%Y%m%d-%H%M%S)"
"$project/.venv/bin/python" -u run_jepa_anomaly.py \
  --data-root "$project/out_full_new" --out "$out" --protocol e91 --schema full
```

The output directory must be new. For a quick execution check, use
`--seeds 0 --epochs 2 --trees 20` and a separate output path. The full run
uses five training seeds on the same dataset and selects epochs using the
honest validation split. Multiple model seeds do not give independent
datasets.

## Comparison and outputs

- Mean window QBER and an Isolation Forest on raw session summaries are
  reference detectors.
- JEPA pretrains on honest training sessions. The frozen encoder and its
  corresponding EMA teacher/predictor provide a session score based on the
  95th percentile of causal prediction errors. A separate Isolation Forest
  uses pooled encoder outputs and mean and upper-tail prediction errors.
- Random and block masking hide the same number of eligible observed windows
  per session. The block is contiguous in the sequence of observed windows.
  The first observed window is kept as context and real availability masks
  are preserved. Both encoders use the same validation and inference masking
  schemes. The run does not use a learned masking generator.
- Forest fitting and preprocessing use honest training runs. The nominal
  5% alarm threshold uses honest `cal_B` rows alone. The same threshold is
  applied to the untouched test split and the saved stress split when
  available. The stress suite and simulator settings are recorded in the
  manifest. When there are too few honest calibration runs to resolve the
  target, the threshold disables alarms and is flagged as insufficiently
  resolved.
- All detectors share an eligible evaluation cohort. Sessions lacking a
  QBER observation or at least two observed feature windows abstain. Rate
  denominators count scored sessions and the exports retain total and
  scored counts, including per-family coverage. A blank prediction denotes
  abstention.
- `metrics.csv` reports AUROC, macro-F1, recall and actual honest false
  alarms. `per_attack.csv` reports individual attack families and honest false
  alarms with exact binomial intervals. `predictions.csv` includes paired
  session IDs, scores and decisions for further comparisons. The JSON files
  record calibration, training history and data/code provenance.

This measures departures from the observed honest distribution in the
simulator. A signature that is indistinguishable from honest noise in the
observed features is outside what this experiment can detect.
