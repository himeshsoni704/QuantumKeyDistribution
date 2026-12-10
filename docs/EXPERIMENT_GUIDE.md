# Running the physics/observability benchmark

## What has and has not run

Development ran on a cloud **CPU**, not the user's workstation or RTX 4090.
The large historical feature arrays are not in the uploaded export. No full
new scientific benchmark, real-data SHAP analysis or GPU performance test has
run here. Historical data and implementations were not overwritten.

The new registry's 35 model entries completed tiny fit/score smoke checks.
Compact TimesNet/PatchTST-style implementations and the inception block are
explicitly documented variants, not reproductions of published experiments.
The complete plan contains many thousands of fits; inspect `plan` before
launching. Incompatible schema/architecture/regime cells are recorded with
reasons rather than silently mapped to different physics.

## Setup (on the workstation)

```bash
cd /home/himesh/Documents/QuantumKeyDistribution
git fetch origin
git switch research/physics-observability-20261209
git pull --ff-only
python3 -m venv .venv-physics
source .venv-physics/bin/activate
python -m pip install --upgrade pip
# On the workstation, select the PyTorch wheel matching its driver/CUDA support.
python -m pip install torch
python -m pip install -r requirements-physics.txt
python -m pip freeze > physics_environment.txt
export QKD_PYTHON="$PWD/.venv-physics/bin/python"
```

The historical pinned `requirements.txt` is untouched. The new requirements
are compatibility ranges, not a reproducible lock by themselves; keep the
freeze output with the run. GPU availability must be checked explicitly:

```bash
"$QKD_PYTHON" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
df -h .
"$QKD_PYTHON" -m pytest tests/test_physics_benchmark.py tests/test_transfer_study.py tests/test_qkd_storage.py tests/test_qkd_followup.py tests/test_output_review.py test_research_extension.py -q
"$QKD_PYTHON" -m qkd_physics.smoke --root /tmp/qkd_physics_smoke_20261209
```

Use a new smoke directory if one already exists with a different source
fingerprint. Test data are deliberately not scientific QKD results.

## Inspect old outputs first

```bash
"$QKD_PYTHON" -m qkd_physics.audit \
  audit_exports/qkd_results_audit_20261207_181014.zip \
  --out output_reviews/physics_archive_audit
# Existing local review includes files missing from the uploaded export:
QKD_PYTHON="$QKD_PYTHON" bash run_output_review.sh out_full_new out_transfer_final/primary --with-probes
```

The archive reader does not execute untrusted model objects. The benchmark's
own resume reads trusted local joblib checkpoints and verifies their checksum.
Hashes detect changed bytes; they do not make arbitrary pickle code safe.

## Physics checks and controlled pilot

```bash
"$QKD_PYTHON" -m qkd_physics.diagnostics analytic --out out_physics_analytic_v1
"$QKD_PYTHON" -m qkd_physics.diagnostics pooling --out out_physics_pooling_toy_v1
"$QKD_PYTHON" -m qkd_physics.diagnostics physics --pilot \
  --replicates 4 --rounds 300 --out out_physics_controls_pilot_v1
# Larger controlled effects study, separate from historical data:
"$QKD_PYTHON" -m qkd_physics.diagnostics physics \
  --replicates 32 --rounds 1000 --out out_physics_controls_v1
```

This generator changes **no** historical files. Its fixed-emission, segmented
physics assumptions are in its manifest. It does not yet provide a trained
classifier benchmark across the complete attack-duration/noise factorial.
It saves paired aggregate measurements, effect sizes and exploratory intervals.
For persistent detector/drift memory across windows, a further continuous-trace
simulator version is required before deployment claims.

## Matched data model pilot and complete executable matrix

```bash
"$QKD_PYTHON" -m qkd_physics.benchmark plan --config configs/physics/full.json
# Run a small number of actual historical-data fits, then inspect runtime/storage:
"$QKD_PYTHON" -m qkd_physics.benchmark run \
  --config configs/physics/full.json --data-root out_full_new \
  --out out_physics_benchmark_v1 --limit 3
```

The cap limits successful fits in this invocation, not total configured jobs.
The same command without `--limit` resumes completed fits and runs remaining
compatible jobs serially. Config, code and data hashes must match. A changed
experiment needs a new output directory; do not remove manifests to force reuse.
No duplicate dataset copies are generated. Whole-session arrays stay on CPU;
only training/inference batches move to the GPU. Defaults use batch size 32 and
width 32. Mixed precision is not enabled or benchmarked in this version.

```bash
mkdir -p physics_logs
nohup bash run_physics_benchmark.sh \
  out_full_new out_physics_benchmark_v1 configs/physics/full.json \
  > physics_logs/benchmark.log 2>&1 < /dev/null &
echo "$!" > physics_logs/benchmark.pid
tail -f physics_logs/benchmark.log
```

Ctrl-C exits `tail`; it does not stop the background benchmark. To resume,
repeat the same `nohup` command. Per-output and GPU-device advisory locks
prevent concurrent duplicate runners using the same output/device identifier.
This does not coordinate unrelated third-party training processes or different
CUDA aliases for the same physical device.

```bash
cat out_physics_benchmark_v1/status.json
"$QKD_PYTHON" -m qkd_physics.benchmark summarize --out out_physics_benchmark_v1
"$QKD_PYTHON" -m qkd_physics.analysis paired --out out_physics_benchmark_v1
```

Failed jobs retain a traceback. They retry on the next run. A failed dependency
prevents transfer rather than substituting a random source model. Completed
fits are checksummed and reused; mid-epoch optimizer continuation is **not**
implemented. Bootstrap uncertainty is session-level, not individual windows.

## Count baselines, explainability and ablations

```bash
"$QKD_PYTHON" -m qkd_physics.count_baselines \
  --data-root out_full_new --out out_physics_counts_v1
"$QKD_PYTHON" -m qkd_physics.ablations --out out_physics_ablation_configs
# Each generated configuration can be run independently; --run executes serially:
"$QKD_PYTHON" -m qkd_physics.ablations --out out_physics_ablation_configs \
  --data-root out_full_new --run
```

New count baselines have a `v1` suffix. They do not replace historical pooled
threshold procedures. For posthoc attribution, set `JOB` to an actual completed
source-job directory listed in `plan.json`/`training.json`:

```bash
"$QKD_PYTHON" -m qkd_physics.analysis explain \
  --data-root out_full_new --job "$JOB" --out out_physics_explanations_v1
# Add --shap only for rf, decision_tree or xgboost.
"$QKD_PYTHON" -m qkd_physics.frozen_pooling \
  --data-root out_full_new --job "$JOB" --out out_physics_frozen_pooling_v1
```

Frozen pooling requires a source-trained plain TCN/CNN/GRU/LSTM/Transformer.
Never select features or retune hyperparameters based on these held-out
explanations. Correlated-feature permutation and SHAP explain model dependence,
not physical causality. Controlled feature removal with refitting is a further
experiment, not equivalent to posthoc permutation.

## Runtime, storage and status honesty

The initial three-model infrastructure smoke completed 66 jobs in about 8.6 s
on cloud CPU and used 7.5 MiB. This is **not** a forecast for real training:
it used 100 toy sessions/protocol, 10 windows, two epochs and five bootstrap
resamples. Mini/MultiRocket's first tiny fits took roughly 16–17 s each,
including compilation. These measurements are useful only as sanity checks.

Use `complete.json:wall_seconds` and actual directory bytes from your local
three-fit pilot. Measure at least one representative job per architecture and
regime before projecting the full run; bootstrap cost can dominate tiny neural
fits. No unsupported hours/days or RTX4090 timing is claimed. At least 512 MiB
free is required before each fit; this is a stopping guard, not a guaranteed
sufficient space estimate. More space is needed for the full matrix.

Pending: full scientific model runs, full continuous-channel duration sweep,
independent-data replications for new models, CUDA validation, exact published
architecture reproductions, LoRA, physical-likelihood loss ablations, complete
historical missing-output recovery, and hardware/streaming validation.

Release verification on 10 December: **67 tests passed**; the final 66-job
infrastructure smoke completed with no failures in about 7.74 seconds on CPU.
Current full configuration plans **30,440 fits**, before extra ablations, and
records 3,415 compatibility exclusions (including repeated configurations).
This is a large experiment, not an overnight runtime promise. Start with the
local pilot and inspect its costs. The new transferable `common_physics_v1`
representation adds finite-count precision; original schemas remain intact.
Completion markers now contain artifact checksums and are verified on resume;
missing/corrupted completed files stop reuse. Runtime package versions are also
recorded and must match for strict resumption.
