# QKD Physics v0.4 — reproducible counts, probabilistic losses, baseline pilot

**This package is a standalone, additive v0.4 extension to [QuantumKeyDistribution](https://github.com/himeshsoni704/QuantumKeyDistribution).** It does not overwrite your legacy datasets, checkpoints or running 40-stage matrix. The existing v0.3 research branch contains additional architecture registries and prior controlled pilots.

## Outputs from this session (verified)

- Primary new synthetic dataset: 2,160 sessions (720 BB84, 720 BKM07, 720 E91), three independent dataset-generation seeds; 20 fixed-emission windows, 700 emitted opportunities each. See `results/pilot/seedXX/{protocol}/observations.npz` and manifests.
- Separate independent honest-only physics reference Monte Carlo: five seeds, 120,000 event trials each, see `results/independent_reference/`.
- Classic feature benchmark: three dataset seeds; logistic regression, random forest, SVM, Isolation Forest, two feature schemas; see `results/fast_classic/`.
- Exploratory validation-set SHAP on all three protocols (seed 0): `results/shap/shap_validation.csv`.
- Five-epoch single-seed neural pilot GRU versus shared-encoder physics auxiliary loss: `results/neural_seed0/`.
- Tests: **15 passed** locally (not a full QKD protocol fidelity or security certification).
- Research notebook: `notebooks/QKD_Physics_v04_Research.ipynb`.

## Run this independent extension

Use an isolated worktree or extracted directory, and activate the appropriate Python environment. Local tests used Python 3.13, NumPy, pandas, SciPy, scikit-learn, PyTorch (CPU), pytest and SHAP.

```bash
python -m pytest -q tests/test_physics_v4.py
python -m qkd_research.dataset_v4 --out out_physics_v4/pilot --pairs 120 --windows 20 --opportunities 700 --seeds 0 1 2
python -m qkd_research.reference_validation_v4 --out out_physics_v4/reference --seeds 0 1 2 3 4
python -m qkd_research.pilot_v4 --data out_physics_v4/pilot --out out_physics_v4/classic --seeds 0 1 2 --skip-neural --skip-importance --skip-shap
python -m qkd_research.shap_v4 --data out_physics_v4/pilot --out out_physics_v4/shap --seed 0
python -m qkd_research.pilot_v4 --data out_physics_v4/pilot --out out_physics_v4/gru --seeds 0 --skip-importance --skip-shap --neural-epochs 5
```

### Full production configuration (NOT executed in this session)

60,000 synthetic sessions = 3 protocols × 5 seeds × 2,000 matched pairs/seed × 2 labels/pair. The generator is streaming, resumable at the completed protocol/seed cohort boundary, and hash-validates reused cohort files. To avoid GPU conflicts with your historical matrix, use `scripts/queue_v4_full.sh` after the 40-stage matrix completes. It runs the corrected dataset, classical benchmarks, exploratory SHAP and a GRU physics/no-physics ablation. **It does NOT implement every requested canonical architecture or the complete cross-protocol matrix**, which are separate pending scientific tasks.

## Important security limitations

The BB84 yield model is simplified; the BKM07 CTRL coherence simulator is not complete; E91 coincidence/detector and finite-key security are not certified. Honest/attack identifiability is observational, not proof of a cryptographic weakness or security. Do not classify an unmeasured simulator variable as a feature or use a non-attacked channel parameter oracle at test time. The provided public data adapter has NOT been run locally due to unavailable external network downloads.

See `RESEARCH_AUDIT_V04.md` for detailed physical equations, results, citations and limitations.
