# Running the QKD cross-protocol research experiments

**Source branch:** `research/cross-protocol-robust-20261207` (forked from `codex/standalone-qkd-dl@d9dccf8`). The four new experimental models are in `qkd_cross_protocol/models.py`; the runner in `qkd_cross_protocol/runner.py`. **They reuse original `qkd_transfer.data.load_runs`, `qkd_transfer.features`, `Preprocessor`, `metrics`, `bootstrap`, temperature calibration and honest order-statistic threshold.**

The simulator `qkd_pipeline.py` and historical `out_transfer_final/`, `out_full_20261113/`, `out_full_new/`, `out/` are **not modified** by the runner.

## 1. Research integrity before running

The first two documents to review are [RESULTS_AUDIT.md](RESULTS_AUDIT.md) and [ARCHITECTURE_DESIGN.md](ARCHITECTURE_DESIGN.md). Existing results describe synthetic datasets and a previous simulator revision; they do not establish performance of any new architecture.

The runner loads the original `data/bb84`, `data/bkm07`, `data/e91` through the original loader, validates arrays against manifests (when available), and checks split group separation. **It does not generate new data or substitute synthetic values.** If arrays are missing, it fails; no output scores are synthesized.

Each new study output has its own manifest with config, dataset hashes and model/runner SHA256; checkpoint weights and hash, preprocessing, calibration, fit groups, training history, per-session `predictions.npz`, evaluation metrics, group-bootstrap intervals and `results.csv`.

## 2. Install, test, plan

```bash
git fetch origin
git switch research/cross-protocol-robust-20261207
git pull --ff-only

python -m pip install -r requirements.txt
python -m pip install pytest

python -m pytest tests/test_cross_protocol_models.py -q
python -m unittest discover -s tests -p test_transfer_study.py -v
python qkd_pipeline.py selftest

# Real original workstation dataset; do not point to out_full_20261113
# unless arrays for all three protocols are actually complete.
DATA=/absolute/path/to/out_full_new

python -m qkd_cross_protocol.runner plan \
  --data-root "$DATA" --out out_crossproto_pilot \
  --config configs/cross_protocol_pilot.json --device cpu
```

**Disk guard:** verify `df -h`, `du -sh "$DATA"`, plus the plan's measured input array RAM. For CUDA verify `nvidia-smi` and available GPU memory. Avoid launching the large full configuration until the selected pilot genuinely finishes and its measured fit durations, checkpoint sizes and GPU memory have been recorded.

## 3. Deterministic integration smoke (not a paper result)

Use only original generator code and *new* output roots. Original `--smoke` means 40 main runs/class, target 64 accepted key events, 50 windows. It is a small simulation, not a physically representative study. **Run generation only if you explicitly want a new disposable fixture**:

```bash
python qkd_pipeline.py gen --smoke \
  --out out_crossproto_source_fixture \
  --protocols bb84 bkm07 e91 --seeds 0 --threads 2

python -m qkd_cross_protocol.runner run \
  --data-root out_crossproto_source_fixture \
  --out out_crossproto_smoke \
  --config configs/cross_protocol_smoke.json --device cpu --threads 2
```

**Local integration validation achieved in this audit environment** using a newly generated original-source fixture (these files were **not pushed**):
- Original generated sessions: BB84 230; BKM07 138; E91 184; 50 windows, K=64.
- Model unit tests: 8 passed (forward/backward shape, GRL, LoRA, causal no-future prefix, unknown-target MoE fallback).
- Three source fits and 9 within/strict-zero-shot score evaluations completed (shared TCN, 2 epochs, bootstraps 10).
- Separate 1-epoch few-shot adaptation exercised matched target scratch, head-only and LoRA with original group-index selection; saved paired gains were calculated.
- Four-mode 1-epoch integration test: **28 fits** (7 per mode) and **60** within/zero-shot/LOPO/joint evaluations completed; original test labels and groups were saved.
- Smoke calibration sets contain too few honest examples for precise 5% conformal thresholds; the original method deliberately chooses threshold=1 and alarms can all be zero. Do **not** interpret this as a trained detector's measured research ability.

**Measured fixture only (CPU, 2 threads, hidden=12, one epoch):** median training time across 28 fits approximately 0.03 seconds each, final runner artifacts 1.9 MiB. A **single-session** 50-window shared-model forward pass on the same local CPU had median 0.322 ms and 95th percentile 0.459 ms across 200 post-warmup calls, 1,925 parameters. These are *smoke hardware observations*, **not reliable forecasts** of large-dataset runtime or actual streaming latency.

## 4. Pilot original-data experiments

```bash
python -m qkd_cross_protocol.runner run \
  --data-root "$DATA" \
  --out out_crossproto_pilot \
  --config configs/cross_protocol_pilot.json \
  --device cuda --threads 2
```

The pilot fits four model modes on source/LOPO/joint data, one fit seed, 5 epochs max and 100 bootstrap resamples, using only the original portable `common` schema. **It does not run the complete few-shot grid** (that belongs to the full config). Report actual cost from each `training_seconds`, `actual_epochs` and `parameters` in `runs/**/metadata.json`.

Each of these names has a distinct meaning:
- `shared`: original `common` rates + original mask → causal 3-scale TCN → shared attack head.
- `dann`: same shared encoder plus honest-only domain discriminator **when at least two source protocols are available**; single-source degenerates to shared representation.
- `shared_private`: trained common-feature private expert for known protocol plus shared branch; held-out/unseen target gets **shared-only**, not a random private model.
- `moe`: trained expert routing for protocols available at fitting; shared head always participates in explicit routing, and unknown target uses shared-only.

The input of all four is identical; do **not** compare within-protocol `full/specific` rich-feature historical results against strict zero-shot portable results as if they had the same input information.

## 5. Full matrix (DO NOT launch until pilot passes)

```bash
python -m qkd_cross_protocol.runner plan \
  --data-root "$DATA" --out out_crossproto_full \
  --config configs/cross_protocol_full.json --device cuda

# Only after review of plan, logs, measured pilot training costs and disk:
python -m qkd_cross_protocol.runner run \
  --data-root "$DATA" --out out_crossproto_full \
  --config configs/cross_protocol_full.json --device cuda \
  2>&1 | tee out_crossproto_full_console.log
```

The default full configuration declares 4 modes × five fit seeds × three single-source fits, three LOPO fits and one joint fit (**up to 140 core fits**). Few-shot adds up to **1,920 potential target adaptation/scratch fits** before skipping ineligible budgets, so **this is a large planned grid**, not a quick 2-day guarantee. The exact job count depends on original per-class training size and selected regimes. Always inspect `plan` and reduce cases in a separate pilot config before full training.

It covers 0 strict source-only, 5, 20, 100 and all labels *per original simulator class*; scratch, head-only, LoRA and full fine-tuning use matching target train groups, but target validation, temperature calibration and honest threshold groups are extra supervision and must be disclosed.

The original `--alpha 0.05` is a **calibration target**, not a guaranteed observed FAR. Temperature uses original labeled source/target `cal_A` and the threshold uses disjoint original honest `cal_B`. On a very small calibration set, the original quantile code chooses threshold=1 (no alerts), which is deliberate and must be reported.

## 6. Resume and duplicate-process protection

```bash
python -m qkd_cross_protocol.runner run \
  --data-root "$DATA" --out out_crossproto_full \
  --config configs/cross_protocol_full.json --device cuda --resume
```

`--resume` requires **exact manifest identity**, confirms every saved checkpoint SHA256, loads complete fits using `torch.load(weights_only=True)`, and reuses saved complete predictions/evaluations. The runner writes an exclusive `process.lock` so two processes do not use the same output directory. A power-loss lock can remain. **Check its PID and confirm the process is no longer running before removing the stale lock manually.** Interrupted incomplete fit/checkpoint files require inspection; this is job-level recovery, not mid-epoch optimizer-state resumption. Do not silently delete partial checkpoints or disable the fingerprint guard.

## 7. Inspect and consolidate results

```bash
python -m qkd_cross_protocol.runner report \
  --data-root "$DATA" --out out_crossproto_pilot \
  --config configs/cross_protocol_pilot.json | head -20

find out_crossproto_pilot -name metrics.json | wc -l
find out_crossproto_pilot -name weights.pt | wc -l
find out_crossproto_pilot -name paired_gain.json | wc -l
cat out_crossproto_pilot/manifest.json
cat out_crossproto_pilot/completion.json
```

`results.csv` contains a row per recorded evaluation with AUROC, average precision, binary macro-F1, recall, FAR, Brier, ECE, n and intervals. The `predictions.npz` files preserve original test run groups/labels/scores and the actual frozen threshold. Compare old and new only when **same source-revision physics, original data root, split, feature budget and decision/threshold exposure** are confirmed.

## 8. Scientific publication gates

- Pre-register one primary comparison (for example matched-FAR worst-protocol recall, shared TCN vs Logistic/Boosting).
- Before showing significance, add independent **fresh simulator seed** replications. Existing five optimization seeds share a test population.
- Recompute every new score with the original evaluation function and preserve ROC/PR source predictions.
- Compare **achieved honest FAR** and attack recall first, not merely best test AUROC.
- Correct multiple exploratory comparisons; report family-wise uncertainty, not just best-of-grid.
- Add target-honest vs strict zero-shot vs supervised target few-shot as separately labeled regimes.
- Evaluate physically credible channel drift and unseen attacks; a QKD monitor is not a composable security proof.
- Do not claim trained-model deployment, early attack prediction, guaranteed 5% FAR or novelty until independently demonstrated.

The original **LoRa** wireless system is unrelated to **LoRA** low-rank model adaptation; the repository's old `LOPO` means leave-one-protocol-out.


## 9. Additional controlled architectural ablations

The default portable full matrix only uses the original `common` feature schema. The runner now supports a `scales` configuration; the original multi-scale arm uses dilations `[1,2,4]` and the control below uses only `[1]`. Both keep the *same source feature information*.

```bash
python -m qkd_cross_protocol.runner plan --data-root "$DATA" \
  --out out_crossproto_single_scale --config configs/cross_protocol_single_scale.json

python -m qkd_cross_protocol.runner plan --data-root "$DATA" \
  --out out_crossproto_native --config configs/cross_protocol_native_within.json
```

The latter separately tests original `full` native measurement features with **within/joint only**; full/specific inputs are prohibited for strict unseen-protocol transfer. Do not interpret native-feature improvements as an effect of the model architecture alone. Distinguish known-protocol routing from learned invariance.

The **local source-compatible integration test** exercised a four-mode, single-seed, one-epoch grid on a fresh original-generator `--smoke` dataset: 28 completed training fits and 60 evaluations. Median fit time was about 0.03 s on this tiny CPU fixture and saved artifacts occupied about 1.9 MiB. These values are *not* estimates for a full research dataset; the GPU CI and five-seed research matrix have not completed.

The GitHub Actions workflow `.github/workflows/qkd-cross-protocol-tests.yml` checks the pushed Python source and ten unit tests when GitHub runners are available. A pending workflow is **not** a passing check. Review its run result before claiming repository-side verification.
