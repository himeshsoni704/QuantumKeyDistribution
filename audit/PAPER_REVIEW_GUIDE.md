# QKD research notebook — review, run, and write the paper

The canonical notebook is **QKD_full_pipeline.ipynb**. The same research notebook is also saved as **QKD_Paper_Review.ipynb**, which makes its purpose clearer. The historical Codex original remains untouched on `codex/qkd-full-pipeline-notebook`. The scientific algorithms in this notebook are **original source implementations**, not recreated model classes.

## One-screen setup

```bash
git fetch origin
git switch audit/scientific-verification-20261204
python -m pip install -r requirements-research-cpu.txt
python audit/validate_paper_notebook.py
jupyter lab QKD_full_pipeline.ipynb
```

**Default behavior:** Run All is a **review / replay-only** workflow. It displays original source (including pinned, verbatim non-executable Markdown excerpts), existing Git CSV/JSON results, original code architecture and genuine retrospective plots. Missing workstation files are reported as UNAVAILABLE. It does not generate new data or train models unless the user explicitly opts in. For full raw source, use `show_original(study, path, full=True)`.

**Branches and full code:** Part I contains a 14-branch source inventory and exact SHA-anchored source browser. Each experiment has its own source files, question, data, output artifacts, interpretation and caveats. The old comprehensive source `changed.py`, original main `qkd.py`/`qkd_ml_v3.py`, and all later research scripts can be reviewed directly.

## Notebook sections

| Section | What you read / verify |
|---|---|
| I | Source commit chronology and original code inspector |
| II | BB84, BKM07, E91, channel physics, attacks and implementation limits |
| III | Data-generation code, normalization, features, actual saved splits/leakage checks |
| IV | All 22 genuine legacy CSV tables, ML, DL, calibration, CUSUM and negative findings |
| V | Standalone QBER, Logistic, RF, boosting, MLP, AE, LSTM, Transformer, JEPA and source-result checks |
| VI | The original five-stage transfer workflow, source-vs-target thresholds, BKM07/E91 replication plan |
| VII | Honest-only JEPA, masked GAN and all 17 detector smoke arms |
| VIII | Physics monitor/pilot, observation collisions, frozen BKM07 CTRL models, ordered/shuffled TCN |
| IX | Comparisons, data integrity, manuscript claims and source-backed paper outline |
| X | Original source scripts, exact pinned reproduction commands, tests and audit checklist |

## Reading all original code

Run the *source browser* under Part I. It enumerates real function/class definitions and displays their original source. `show_original("standalone", "qkd_pipeline.py", ["simulate_bb84_decoy", "simulate_bkm07_batch", "run_e91"])` and `show_original("transfer", "qkd_transfer/models.py", ["BinaryModel"])` retrieve actual original code at pinned SHA. The embedded Markdown excerpts make the central algorithms visible in the GitHub notebook preview **without executing Python**; these excerpts are read-only and cannot override the original models.

## Workstation outputs

Git commits preserve the original legacy 22 CSVs and historical standalone JSON/NPZ predictions, but do **not** hold all original full data arrays, trained model checkpoints or later workstation experiments. To let the notebook inspect your original outputs, set environment variables **before starting Jupyter**, using their actual known locations:

```bash
export QKD_DATA_ROOT="/absolute/path/to/out_full_new"
export QKD_TRANSFER_ROOT="/absolute/path/to/out_transfer_final"
export QKD_JEPA_RESULTS="/absolute/path/to/out_e91_jepa_anomaly_..."
export QKD_GAN_RESULTS="/absolute/path/to/out_e91_jepa_gan_..."
export QKD_DETECTOR_RESULTS="/absolute/path/to/out_detector_smoke_..."
export QKD_PHYSICS_RESULTS="/absolute/path/to/out_physics_monitor_..."
export QKD_PILOT_RESULTS="/absolute/path/to/out_staged_physics_pilot_..."
export QKD_COLLISION_RESULTS="/absolute/path/to/out_observation_collisions_..."
export QKD_BKM_FINAL_RESULTS="/absolute/path/to/out_bkm07_final_..."
export QKD_BKM_TEMPORAL_RESULTS="/absolute/path/to/out_ctrl_temporal_..."
export QKD_FOLLOWUP_RESULTS="/absolute/path/to/out_followup_20261121"
```

The ellipses in these paths are **placeholders**: supply exact genuine directories. An archived result should be cited only after verifying its data/config source hash, model version, group IDs, actual predictions, calibration and test split.

## Executing a scientific run

Part X lists original experiment commands and their exact historical commit. To launch one of the **existing original entrypoints** in an isolated Git worktree with fresh output, set `QKD_EXECUTE_STUDIES` before starting Jupyter. For example:

```bash
export QKD_EXECUTE_STUDIES="standalone_smoke"
jupyter lab QKD_full_pipeline.ipynb
```

This deliberately small standalone smoke experiment tests execution, not model quality. Other keys are shown in Part X, including `standalone_full`, `transfer_full`, `followup_focus`, `jepa_anomaly`, `jepa_gan`, `detector_smoke`, `physics_monitor`, `physics_pilot_audit`, `observation_collisions`, `bkm07_final_diagnostic`, and `bkm07_temporal_diagnostic`. Such jobs require **source-compatible original saved data** if they do not generate their own data; they always use **new output folders** and never claim to be the historical saved run.

The historical legacy `changed.py` writes into its current source folder. The notebook will display its original command but intentionally refuses to auto-run it in a Git worktree, to prevent overwriting tracked legacy CSVs. For a new corrected-physics run, use the current source `python qkd_pipeline.py all --out FRESH_ROOT` outside Jupyter. Keep that study separate from old committed BKM07 results.

## What the notebook does NOT certify

The available remote code audit did **not** run GPU training, all notebook cells, or the user's private workstation files. The committed standalone BKM07 scores are **pre-correction** to documented SIFT-bit bookkeeping. Transcribed advanced JEPA/GAN/BKM07 values remain historical and not independently reproduced. Published-claim novelty and physical security are *not* established. Do not interpret a calibrated 5% FAR setting as an achieved population-level guarantee.

To review primary source claims and the original Codex cell-level corrections, see `audit/SCIENTIFIC_AUDIT.md`, `audit/NOTEBOOK_CELL_AUDIT.md`, and `audit/branch_manifest.json`.

**The research paper's strongest defensible hypothesis:** under specified simulated semi-quantum BKM07 conditions, reflected CTRL observations may improve discrimination of some directional interception profiles when key-error evidence is ambiguous, but benefits depend on noise and may cause higher false alarms. Reproducing this on corrected physics and a genuinely untouched primary dataset remains the major scientific task.
