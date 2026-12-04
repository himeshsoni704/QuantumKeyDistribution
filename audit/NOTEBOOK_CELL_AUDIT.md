# QKD Codex notebook original-cell audit

Original source `codex/qkd-full-pipeline-notebook@7e8146af100adc3f0d7f03e124265f8e98973fe4`, 38 cells (0-indexed). Revised notebook was first expanded to 45 cells, then to 80 cells with full original-branch coverage, pinned source-run commands, original experiment analysis, and added verification cells. Original indices are stable in this table.

**Verified**: source and tracked artifact static agreement, not a claim of numerical reproduction. **Corrected**: provenance, mode, claim, or validation issue fixed. **Unverified**: insufficient artifact or executable evidence. **Deprecated**: superseded earlier behavior. **Incorrect**: contradictory claim not yet corrected.

| Original cell | Status | Source | Finding / change |
|---:|---|---|---|
| 0 | Corrected | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 1 | Corrected | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 2 | Corrected | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 3 | Corrected | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 4 | Verified | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 5 | Corrected | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 6 | Corrected | QKD_full_pipeline.ipynb; qkd_pipeline.py; AUDIT_FIXES.md | Provenance and physics/version barriers; explicit replay/full/smoke modes; original data and split integrity checks |
| 7 | Unverified | claude/wonderful-meitner-16r3p0@bb540bc; data/*.csv; standalone@d9dccf8 | Archived data exists, but complete historical model/data reproduction not run |
| 8 | Verified | claude/wonderful-meitner-16r3p0@bb540bc; data/*.csv; standalone@d9dccf8 | Archived data exists, but complete historical model/data reproduction not run |
| 9 | Verified | claude/wonderful-meitner-16r3p0@bb540bc; data/*.csv; standalone@d9dccf8 | Archived data exists, but complete historical model/data reproduction not run |
| 10 | Verified | claude/wonderful-meitner-16r3p0@bb540bc; data/*.csv; standalone@d9dccf8 | Archived data exists, but complete historical model/data reproduction not run |
| 11 | Unverified | claude/wonderful-meitner-16r3p0@bb540bc; data/*.csv; standalone@d9dccf8 | Archived data exists, but complete historical model/data reproduction not run |
| 12 | Corrected | qkd_pipeline.py; qkd_transfer/*; run_transfer_study.py | Historical figures are reported evidence, CLI paths inspected; real workstation source/prediction files not available |
| 13 | Verified | qkd_pipeline.py; qkd_transfer/*; run_transfer_study.py | Historical figures are reported evidence, CLI paths inspected; real workstation source/prediction files not available |
| 14 | Unverified | qkd_pipeline.py; qkd_transfer/*; run_transfer_study.py | Historical figures are reported evidence, CLI paths inspected; real workstation source/prediction files not available |
| 15 | Unverified | qkd_pipeline.py; qkd_transfer/*; run_transfer_study.py | Historical figures are reported evidence, CLI paths inspected; real workstation source/prediction files not available |
| 16 | Corrected | run_jepa_anomaly.py; run_detector_smoke.py; qkd_transfer/masked_gan.py | Historical E91/architecture smoke outputs not independently re-trained or scored |
| 17 | Unverified | run_jepa_anomaly.py; run_detector_smoke.py; qkd_transfer/masked_gan.py | Historical E91/architecture smoke outputs not independently re-trained or scored |
| 18 | Verified | run_jepa_anomaly.py; run_detector_smoke.py; qkd_transfer/masked_gan.py | Historical E91/architecture smoke outputs not independently re-trained or scored |
| 19 | Corrected | run_physics_monitor.py; run_physics_pilot.py | Thresholds vs ranking interpretation source-consistent; historical rows not reproduced |
| 20 | Unverified | run_physics_monitor.py; run_physics_pilot.py | Thresholds vs ranking interpretation source-consistent; historical rows not reproduced |
| 21 | Verified | run_physics_monitor.py; run_physics_pilot.py | Thresholds vs ranking interpretation source-consistent; historical rows not reproduced |
| 22 | Corrected | run_observation_collisions.py; run_bkm07_final.py; run_physics_monitor.py | Collisions and CTRL experiments are exploratory; original workstation scores missing; retrospective calibration not prospective |
| 23 | Unverified | run_observation_collisions.py; run_bkm07_final.py; run_physics_monitor.py | Collisions and CTRL experiments are exploratory; original workstation scores missing; retrospective calibration not prospective |
| 24 | Unverified | run_observation_collisions.py; run_bkm07_final.py; run_physics_monitor.py | Collisions and CTRL experiments are exploratory; original workstation scores missing; retrospective calibration not prospective |
| 25 | Unverified | run_observation_collisions.py; run_bkm07_final.py; run_physics_monitor.py | Collisions and CTRL experiments are exploratory; original workstation scores missing; retrospective calibration not prospective |
| 26 | Unverified | run_observation_collisions.py; run_bkm07_final.py; run_physics_monitor.py | Collisions and CTRL experiments are exploratory; original workstation scores missing; retrospective calibration not prospective |
| 27 | Unverified | run_observation_collisions.py; run_bkm07_final.py; run_physics_monitor.py | Collisions and CTRL experiments are exploratory; original workstation scores missing; retrospective calibration not prospective |
| 28 | Verified | qkd_pipeline.py:simulate_bkm07_batch; run_bkm07_final.py | BKM07 physics and source semantics verified; final primary results transcribed, not confirmed |
| 29 | Corrected | qkd_pipeline.py:simulate_bkm07_batch; run_bkm07_final.py | BKM07 physics and source semantics verified; final primary results transcribed, not confirmed |
| 30 | Corrected | qkd_pipeline.py:simulate_bkm07_batch; run_bkm07_final.py | BKM07 physics and source semantics verified; final primary results transcribed, not confirmed |
| 31 | Unverified | qkd_pipeline.py:simulate_bkm07_batch; run_bkm07_final.py | BKM07 physics and source semantics verified; final primary results transcribed, not confirmed |
| 32 | Corrected | run_ctrl_temporal.py | Temporal controls source exists; workstation result tables not available for independent replay |
| 33 | Unverified | run_ctrl_temporal.py | Temporal controls source exists; workstation result tables not available for independent replay |
| 34 | Corrected | docs/RESEARCH_REPRODUCIBILITY.md; qkd_pipeline.py:selftest | Conclusions qualified and original validation commands identified, but tests not executed |
| 35 | Unverified | docs/RESEARCH_REPRODUCIBILITY.md; qkd_pipeline.py:selftest | Conclusions qualified and original validation commands identified, but tests not executed |
| 36 | Verified | docs/RESEARCH_REPRODUCIBILITY.md; qkd_pipeline.py:selftest | Conclusions qualified and original validation commands identified, but tests not executed |
| 37 | Unverified | docs/RESEARCH_REPRODUCIBILITY.md; qkd_pipeline.py:selftest | Conclusions qualified and original validation commands identified, but tests not executed |

## Verification distinctions

- **Actual recalculation:** 6 committed confusion matrices (BB84/BKM07/E91, seed 0, logistic/AE-LSTM) independently yield recorded accuracy and macro-F1.
- **Artifact availability:** 974 JSON and 1,800 NPZ files in tracked standalone outputs; no tracked `out/data` arrays or `.pt` checkpoints. Notebook historical workstation figures cannot be independently validated from the Git checkout.
- **Physics barrier:** old BKM07 committed results precede the SIFT-bit correction. New scores on corrected physics are a different experiment.
- **No successful Python execution claim:** Git clone unavailable in the runtime; original tests and notebook were not executed. Advanced CLIs have been inspected statically, not run.

## Notebook integrations introduced in audit

1. Explicit `MODE` choice among `replay`, `smoke`, and `full` with clean output roots; original `qkd_pipeline.py all` reused, not rewritten.
2. Session-split and manifest checks that show unavailable status when historical data is absent.
3. Original CSV/JSON result reading at pinned Git revisions; no synthetic curves.
4. Independent arithmetic check of stored confusion matrices; source and tier labeled.
5. Original QBER JSON result reporting with BKM07 pre-correction warning.
6. Evidence banners on transcribed workstation/cloud BKM07, JEPA, GAN, physics and temporal claims.

## Incomplete verification requiring workstation data

Recover saved session arrays/configs and checkpoints, audit parameter/sample independence and data hashes across roots, rerun source tests, run full notebook in locked environment, and independently recompute class scores, AUROC, thresholds and confidence intervals. No primary independent BKM07 confirmation is claimed.

## Full-branch expansion (December 4, 2026)

All 14 remote branch-tip studies are now documented with original code links in the expanded notebook (Parts I–IX), including Claude historical ML/DL, `v2_results` failure, standalone ML/DL, five-stage transfer/follow-up, honest-only JEPA, masked GAN, 17-detector smoke, physics monitor/pilot, observation collisions, frozen BKM07 study, ordered/shuffled temporal controls, and the original Codex full notebook. Original cells 0–37 remain mapped above. New sections are source-backed documentation and optional visualization/integration, not fabricated reruns.

An offline local validator was added at `audit/validate_notebook.py`; its Python compile and metric checks must be run in a local checkout and were **not** executed by the remote GitHub connector. All original workstation result values retain historical/unverified labels.
