# Corrected-count neural registry: observed execution boundary (v0.4)

**Date:** 2026-12-09. **Data:** 720 synthetic sessions per protocol across three generated seeds (2,160 total). **This appendix's architecture smoke test used only seed 0** (240 sessions/protocol, 22 untouched test sessions and nine honest cal_B sessions per protocol), not all three seeds.

## Verified local CPU execution

- 12 architecture names: MLP, CNN1D, ResNet1D, InceptionTime, LSTM, GRU, TCN, Transformer, TimesNetTiny, PatchTSTTiny, AE, DAE.
- 3 independent physics-inspired protocol generators: BB84, BKM07, E91.
- 2 feature representations: native observed **rates**, versus native rates concatenated with **train-standardised log(1+support counts)**.
- **72 successful two-epoch model fits**; 144 test metric rows (calibration targets 1% and 5%), with 72 saved PyTorch weight files, per-fit metadata, SHA256 input identity, and automatic exact resume.
- **18 unit/integration tests passed**, including safe resume and train-only count normalisation.
- Original 40-stage benchmark, model implementations and historical datasets unchanged. No external hardware dataset was used.

**Important:** Two-epoch and seed-0 results provide zero basis for best-architecture rankings or inferential comparison. The nine honest calibration cases make the nominal 1%/5% FAR targets statistically unresolved. Any observed 0% false alarms reflects an extremely small cohort; a model with AUROC near 0.8 might have very poor calibrated practical recall.

The complete measured table is in `results/neural_registry_support_pilot/results.csv` and `summary.csv`. The runner `qkd_research.architecture_matrix_v4` can resume complete jobs independently. The Tiny TimesNet and PatchTST **are approximations, not canonical implementations**. MiniRocket/MultiRocket require the genuine `aeon` library; they were not executed here.

## Full within-protocol schedule (NOT executed)

Run once the previous original benchmark is confirmed complete and the new 60,000-session synthetic generator has finished:

```bash
PYTHON_QKD="$HOME/Documents/QuantumKeyDistribution/.venv/bin/python" \
ORIGINAL_QKD_REPO="$HOME/Documents/QuantumKeyDistribution" \
bash scripts/run_v4_architectures.sh full
```

This schedules five data seeds, three protocols, both measured-feature representations, 12 neural models, up to 100 epochs with early stopping, one GPU job at a time, checkpoint reuse and fixed held-out splits. It does NOT run cross-protocol transfer because BB84 photon counts, BKM07 two-way tests and E91 joint-outcome counts are not semantically interchangeable. First define an actually shared measured feature space or explicitly compare protocol-conditional fusion without pretending a generic zero-shot feature map is portable.

For genuine MiniRocket/MultiRocket comparisons, install and test `aeon` in an isolated environment; then run:

```bash
bash scripts/run_v4_architectures.sh full --rockets
```

The script fails explicitly if `aeon` is absent, rather than replacing the official estimators with an approximation.
