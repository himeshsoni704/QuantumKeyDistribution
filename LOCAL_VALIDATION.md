# Local validation evidence — version 0.2

- Date: 9 December 2026.
- New extension source compiled successfully with `python -m compileall`.
- `pytest` ran **19 passing tests** across `tests/test_qkd_physics_extension.py`, `tests/test_qkd_physics_model.py`, and `tests/test_qkd_physics_theory.py`.
- Tests include masked-window invariance, all five pooling options in the multibranch model, train-only family-stratified few-shot sampling, no-target-label zero-shot inference on a tiny synthetic fixture, and exact binomial-power / Werner-visibility mathematical examples.
- Because the research repository was not locally clonable in this container, the fixture tests used a **test-only local compatibility shim** for `qkd_transfer` and `qkd_cross_protocol` imports. That shim is **not included** in this release. The real repository implementations were inspected through the connected GitHub repository, but the integration tests have **not** been executed on the original workstation environment or its saved dataset/checkpoint files.
- Neither the complete original 40-stage benchmark nor any new QKD attack detection experiment was executed from this conversation. **No new performance values are claimed.**
- The mathematical binomial recall demonstration is theoretical under i.i.d. sample assumptions; it is not a QKD simulator output.
- New model code is committed only to `research/physics-informed-qkd-v02`, leaving the running experimental branch and old data unchanged.

## Remote verification required before a real run

```bash
cd /home/himesh/Documents/QuantumKeyDistribution-physics-v02
.venv/bin/python -m pytest -q tests/test_qkd_physics_extension.py tests/test_qkd_physics_model.py tests/test_qkd_physics_theory.py
.venv/bin/python -m qkd_research.physics_benchmark --data-root out_full_new --original-matrix out_qkd_exhaustive_full --out out_qkd_physics_v2/multibranch_pilot --schemas common --regimes within zero_shot lopo joint --ablations full --seeds 0 --plan
```

Do not interpret a smoke test as a full simulator consistency audit, attack-level physical identifiability proof or publication-ready empirical result.
