# QKD physics-informed attack detection — additive research branch v0.2

**Last verified:** 9 December 2026. **Current status:** implementation and local synthetic-fixture tests passed; **no live workstation experiment was launched from this chat**. The original 40-stage matrix is not modified by any of these files. New detector metrics must be generated on the workstation after the original matrix finishes. A full audit of simulator physics, independent datasets and all requested published architectures remains ongoing work, not a completed deliverable.

The research rationale, historical baseline evidence, mathematical observational-equivalence analysis, QKD literature and outstanding implementation limitations are in [`RESEARCH_AUDIT_AND_OBSERVABILITY.md`](RESEARCH_AUDIT_AND_OBSERVABILITY.md).

## Implemented modules

| Path | What is implemented | Output |
|---|---|---|
| `qkd_research/diagnostics.py` | Original `common`, `specific`, `full` feature ablations; descriptive held-out per-attack one-feature discrimination; validation-only permutation importance and optional random-forest SHAP; logistic, tree, forest, histogram boosting, SVM, Isolation Forest, optional XGBoost; honest calibration at nominal 1% and 5% FAR. No hidden simulator values. | CSVs per protocol, completion status, optional SHAP importance rows |
| `qkd_research/pooling.py` | Freeze previously trained original Shared TCN encoder, retrain mean/max/top-2/attention/gated/log-sum-exp/maximum-change classifier heads under common splits. | Per-head weights, histories, two calibrated operating points |
| `qkd_research/predictive.py` | Honest-only persistence, GRU and causal TCN one-step prediction with mean/top-2 anomaly scores. | Per-seed prediction model weights and metrics |
| `qkd_research/observability_theory.py` | Mathematical Werner, BB84 simplified intercept-resend, photon statistics and exact one-sided binomial test power examples. **Illustrations, not dataset results.** | `binomial_power_example.json` |
| `qkd_research/physics_model.py` | Multiscale causal shared TCN, independent private temporal TCNs per *seen* protocol, local disturbance TCN, honest next-window GRU, learned shared/private gate, low-rank adapter, balanced/focal/standard loss. Unseen protocols use shared branch only. | Model forward/loss interface |
| `qkd_research/physics_benchmark.py` | Native `full`/`specific` within-protocol runs; portable `common`, `common_support`, `shared_observables` within, six directed zero-shot, joint and LOPO; 1/5/10/20/50/100% *original class stratified* target train budgets; head-only/adapter/full adaptation. Source-honest GRU pretraining, masked inference, held-out per-attack evaluation and 1%/5% source-honest calibration. Atomic source and adaptation checkpoint resume, code/data/config manifests, duplicate-lock and low-disk guards. | Each fit's weights, metrics, histories, CSV and completion JSON |
| `qkd_research/research_report.py` | Read-only scan of **completed** original CSV stages and new extension CSVs, with descriptive means and optional figure. | Snapshot Markdown, CSVs, manifest and optional PNG |
| `scripts/queue_physics_full.sh` | Waits for the original matrix completion, checks disk and GPU compute processes, sequentially executes diagnostics/pooling/predictive/pilot, optionally new-model full matrix. Never starts duplicate queue. | Logs, per-stage status files, independent output root |
| `scripts/physics_status_full.sh` | Inspect main and extension stage progress without interfering with training. | Terminal progress |

## Installation without changing the running original benchmark

**DO NOT** `git checkout`, `git pull`, change `qkd_transfer`, or edit the active experiment source tree while the original matrix process is running. Install the new version in a separate Git worktree after fetching the research branch; the worktree can be created safely while the old job continues:

```bash
cd /home/himesh/Documents/QuantumKeyDistribution
ORIGINAL="$PWD"
git fetch origin research/physics-informed-qkd-v02:refs/remotes/origin/research/physics-informed-qkd-v02
WORKTREE=/home/himesh/Documents/QuantumKeyDistribution-physics-v02
git worktree add -b physics-informed-v02 "$WORKTREE" origin/research/physics-informed-qkd-v02
for item in .venv out_full_new out_qkd_exhaustive_full qkd_exhaustive_logs; do
    ln -s "$ORIGINAL/$item" "$WORKTREE/$item"
done
cd "$WORKTREE"
```

This setup shares the **read-only original datasets and completed outputs**, but new outputs are written only under the new worktree's `out_qkd_physics_v2` directory. Using the same `.venv` does not require reinstalling CUDA Torch; only install *missing optional dependencies after checking compatibility*.

## Fast verification / planning (no GPU training)

```bash
cd /home/himesh/Documents/QuantumKeyDistribution-physics-v02
.venv/bin/python -m pytest -q tests/test_qkd_physics_extension.py tests/test_qkd_physics_model.py tests/test_qkd_physics_theory.py
.venv/bin/python -m qkd_research.observability_theory --out out_qkd_physics_v2/theoretical
.venv/bin/python -m qkd_research.physics_benchmark --data-root out_full_new \
  --original-matrix out_qkd_exhaustive_full --out out_qkd_physics_v2/multibranch_pilot \
  --schemas common --regimes within zero_shot lopo joint --ablations full \
  --seeds 0 --epochs 2 --bootstrap 5 --plan
```

The mathematical power example is an analytical calculation (QBER 3.5% vs 4% across 2,000 independent comparisons); it is not a simulator experiment, and must not be quoted as measured attack recall. `--plan` never writes a manifest, starts training or requires the original benchmark to be finished.

## Sequential execution **after** original matrix completion

Start an unattended queue **from the new worktree**. It defers itself while the full matrix or any other GPU compute process is active. A successful completion marker from the original 40-stage log is mandatory.

```bash
cd /home/himesh/Documents/QuantumKeyDistribution-physics-v02
nohup bash scripts/queue_physics_full.sh pilot > out_qkd_physics_queue.log 2>&1 < /dev/null &
disown
```

Monitoring from SSH / Termux:

```bash
cd /home/himesh/Documents/QuantumKeyDistribution-physics-v02
bash scripts/physics_status_full.sh
tail -F out_qkd_physics_queue.log
```

After the diagnostic pilot finishes and its saved results are reviewed, the `full` option schedules the **new model's** complete portable-schema matrix and native within-protocol ablations:

```bash
nohup bash scripts/queue_physics_full.sh full > out_qkd_physics_full_queue.log 2>&1 < /dev/null &
disown
```

`full` first reuses verified completed diagnostic/pilot stage status files. This can require substantial compute and storage. The new driver reuses fully saved source-fit and few-shot-adaptation checkpoints; if a process dies during one *fit*, that particular incomplete fit is retrained rather than resumed mid-epoch. It is not a general bitwise-resumable PyTorch trainer. Output code/data/config mismatches stop with an error rather than silently mixing results. An existing source dataset is never overwritten.

Run read-only results consolidation:

```bash
.venv/bin/python -m qkd_research.research_report \
 --matrix out_qkd_exhaustive_full --physics out_qkd_physics_v2 \
 --out out_qkd_physics_v2/report --chart
```

## Study design and labels

**No target data in strict zero-shot:** source training/validation/calibration only. Few-shot samples explicitly include original-attack-family-stratified subsets from target **training** partitions; target validation/calibration are not used. LOPO trains on the other two protocols, and joint uses all three. Thresholds come from source `cal_B` honest sessions. Source-only calibration under source/target drift may cause high target FAR; this is a measured failure, not permission to recalibrate target using test labels. On very small calibration sets the conservatively chosen 1% threshold is infinity; do not force a false precision.

**Feature compatibility:** the original `full` and `specific` feature vectors have protocol-specific names/semantics. The new model evaluates them separately within each protocol, *not* as unverified zero-shot native feature matches. Portable `common`, `common_support`, and `shared_observables` represent strictly aligned comparisons with explicit domain-shift warnings.

**Attack identifiers:** per-family rows retain the original numeric `runs.csv` label. Do not label number 1 as PNS, for example, until the generation config establishes the mapping. All current detectors are binary honest-versus-attack; per-attack statistics are stratified evaluations, not a trained multi-class classifier.

**No invented physics features:** if dataset `num/den` does not include verified intensity-resolved gains, event timing or four-setting Bell measurements, neither the model nor diagnostics can reconstruct those from QBER. New photon/CHSH counters require a separately versioned physical-simulator change and audited dataset generation.

**Scope limits:** not all requested algorithms have been added (exact MiniRocket/MultiRocket, TimesNet/PatchTST, complete published architecture variants, full physics corrected data generator or all historical checkpoints). Those are explicitly future work. Five weight seeds on one split are not five independent data-generation seeds; publication claims need independent data replicates, matched false-alarm tests, paired confidence intervals and correction for multiple testing.

## Literature

- Ma et al. (2005), *Practical Decoy State for Quantum Key Distribution*, DOI 10.1103/PhysRevA.72.012326.
- Liu et al. (2025), *Deep anomaly detection for active attacks on the receiver in QKD*, DOI 10.1364/OE.575434.
- Ismail Fawaz et al. (2020), *InceptionTime: Finding AlexNet for Time Series Classification*, DOI 10.1007/s10618-020-00710-y.
- Tan et al. (2022), *MultiRocket*, DOI 10.1007/s10618-022-00844-1.

See `RESEARCH_AUDIT_AND_OBSERVABILITY.md` for equations, comparative limitations and the research novelty boundary.
