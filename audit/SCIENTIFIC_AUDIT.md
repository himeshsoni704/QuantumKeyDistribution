# Scientific verification of the QKD full-pipeline notebook

Date: 2026-12-04. Audit checkout: `7e8146af100adc3f0d7f03e124265f8e98973fe4`. This is a **bounded repository-based audit**, not a claim of physical validation or complete execution. Remote GitHub source trees and selected stored JSON/CSV results were inspected. The execution environment has no network-resolvable Git clone access and no mounted workstation dataset or model checkpoints. The existing GitHub connector can inspect/edit repository text but cannot execute the repository Python tests. Statements requiring those checks are explicitly **unverified**.

## Evidence priority and chronology

1. Original or revised code at a pinned commit and actual saved predictions/metrics at that revision.
2. Stored structured reports and prior CSV outputs with enough metadata to identify their evaluation.
3. Source README / notebooks describing original methods, only when consistent with code.
4. Workstation results manually transcribed in `QKD_full_pipeline.ipynb`: *historical reported / independently unverified*. Never treat as a fresh reproduction.

**Physics-version barrier:** `AUDIT_FIXES.md` explicitly says BKM07 SIFT-bit bookkeeping was corrected after committed `out/` results were generated. These committed BKM07 scores are *historical pre-correction*. The corrected simulator cannot be assigned those same numbers without a new run. `qber_zsr` is an alias for the corrected operational key QBER rather than an independent measurement.

## Repository inventory

`audit/branch_manifest.json` records 14 remote branch tips, their commit hashes, code/documentation filenames and blob SHAs, plus tracked output counts. The repository's starting notebook contains 38 cells. No unpushed local branches, privately stored workstation outputs, or GitHub Actions runs were accessible. On the notebook branch, tracked `out/` includes 974 JSON and 1,800 NPZ prediction files, but no `out/data/` arrays and no tracked `.pt` / `.pth` model checkpoints. The original models cannot be reloaded from these tracked files alone. The Claude archival branch contains 22 tracked dataset/experiment CSVs; `v2_results` contains no tracked CSV results and an archived run log with an import failure according to the existing reproducibility guide. These counts are Git-tree counts, **not actual independent experimental sample counts**.

## Component-to-source and experiment matrix

| Component | Source revision and path | Status / distinction | Evidence or limitation |
|---|---|---|---|
| Early physics and classical feature extraction | `main@c09d8b5`: `qkd.py`, `qkd_ml_v3.py`, `Quantumkey_Draft.ipynb`, `qkd_ml_v2.1.ipynb`, `changed (1).ipynb` | historical implementations | large notebooks/scripts; original v2 results not assumed comparable |
| Revised physics/simulator | `codex/qkd-full-pipeline-notebook@7e8146a`: `qkd_pipeline.py` lines 159–1715; `changed.py` | implemented, later corrected BKM07 | currently returns quantum observables and count features; not a full cryptographic system |
| Dataset generation and split contract | same: `qkd_pipeline.py` lines 1945–2356 | implemented | seed, run ID, source and config hashes, six named splits; raw photon streams not stored |
| Observable windows | same: `qkd_pipeline.py` lines 1857–1942 | implemented | 50 emitted-round windows in the nominal config; support/numerator arrays, not future-free by default |
| Historical classical ML | `claude/wonderful-meitner-16r3p0@bb540bc`: `changed.py`, `run_quick_test.py`, `data/calibrated_benchmark.csv`, `data/ablation_reseeded_summary.csv` | archived experiment family | reproducing exact historical experiment needs compatible generator revision |
| Standalone ML | `codex/standalone-qkd-dl@d9dccf8`: `qkd_pipeline.py` `run_baselines`, `out/tables/main.csv` | recorded historical results | QBER, logistic, random forest, boosting, summary MLP |
| Standalone neural models | `d9dccf8`, later `7e8146a`: `HonestAE`, `TemporalReadout`, `Detector`, `MODEL_MATRIX` | implemented + recorded outputs | AE/no-AE; mean/LSTM/Transformer; JEPA/hybrid; compare *within the archived run*, not with corrected-data retests |
| Cross-protocol adaptation | `codex/bkm07-e91-confirmation@78ab8f8`: `run_transfer_study.py`, `qkd_transfer/*`, `run_full.sh`, `tools/qkd_followup.py` | implemented; confirmation outcome not verified | transfer, zero-shot, few-shot, pooled, LOPO, calibrations; missing workstation primary predictions |
| Honest-only JEPA and GAN | `codex/qkd-jepa-anomaly@61b44e7`; `codex/qkd-jepa-gan@956f1ab`: `run_jepa_anomaly.py` and `qkd_transfer/masked_gan.py` | implemented; reported workstation metrics not independently checked | anomaly prediction/Isolation Forest, masked-GAN comparisons |
| Detector architecture screen | `codex/qkd-detector-smoke@3c8714e`: `run_detector_smoke.py` | smoke / feasibility | must not be represented as full training or independent replication |
| Physics monitor | `codex/qkd-physics-monitor@f74b2c6`: `run_physics_monitor.py`, `qkd_transfer/physics_monitor.py` | analysis and calibration study | threshold effects versus score-ranking effects |
| Physics pilot | `codex/qkd-physics-pilot@b2b1db3`: `run_physics_pilot.py` | pilot / controls | AC-GAN replay; coverage and physical scale checks, not proof of detector reliability |
| Observation collisions | `codex/qkd-observation-collisions@6c01705`: `run_observation_collisions.py` | exploratory analysis | matched identical key error/support pairs, overlapping matched pairs affect independence |
| BKM07 final | `codex/bkm07-final-study@88a86df`: `run_bkm07_final.py` | implemented; historical workstation outcomes transcribed | primary untouched dataset absent; confirm label/source and strength bounds before independent claim |
| BKM07 temporal controls | `codex/bkm07-temporal-controls@d8c1632`: `run_ctrl_temporal.py` | implemented; historical outputs transcribed | baseline/either basis/5-window peak/ordered and shuffled convolutional controls |
| Original completed standalone outputs | `codex/standalone-qkd-dl@d9dccf8`: `out/results/{protocol}/{model}/seed*.json`, `out/tables/*` | structured results available | 5 model seeds share held-out simulated datasets |

## Direct source findings (verified by reading code)

- `qkd_pipeline.py:159–200`: `channel_model` uses attenuation `10**(-alpha*d/10)`, a gain approximation `Y0 + 1 - exp(-eta*mu)`, detector misalignment, and a background yield. This is an analytical channel model; it does not implement QKD post-processing or composable finite-key security.
- `qkd_pipeline.py:398–560`: BB84 samples Poisson photon numbers, bases and bits; click events include a background model, optional afterpulsing/dead slots, and attack-related changes to signal gain or errors. The implementation name `pns_matched` must not be paraphrased as a physical security proof.
- `qkd_pipeline.py:586–736`: BKM07 has SIFT, CTRL Z and CTRL X branches; default non-`two_way` mode is a simplified survival model. Explicit two-way detector/channel effects are optional `--hardware-effects`. `bit_B` stores Bob's retained measured bit; `sent_bit` can flip during re-preparation and must not overwrite `bit_B`.
- `qkd_pipeline.py:739–836`: E91 samples a Werner-density-matrix Born distribution, using sampled setting pairs and state perturbations; optional `optical_efficiency`/`dark_count` parameters model independent detection effects. By default efficiency is 1 and dark count is zero. Loss manipulation in this function maps to extra depolarisation, not photon loss.
- `qkd_pipeline.py:1857–1942`: native E91 correlations are stored with **signed** numerators; CHSH support is the smallest of the four correlation counts and must never be described as a binomial error support. For BKM07 the `qber_zsr` and `qber_key` numerators/denominators are the same.
- `qkd_pipeline.py:1945–2049`: attacked sessions draw nonzero `attack_strength` log-uniformly, with BKM07 symmetric and asymmetric attacks differing in forward/backward interception probabilities. Attack onset is defined as mechanism enabled at round zero, not a recorded first-hit time. Stress can shift drift/visibility/strength/distance, and `--hardware-effects` activates optional detector models.
- `qkd_pipeline.py:2052–2078, 2209–2356`: splitting groups takes place at session level, with fit/val/cal_A/cal_B/test and separate stress groups. The observed raw rounds are not archived: per-window numerator/denominator and metadata are archived. The generator generates extra `cal_A`/`cal_B` scenarios, so deriving total dataset sizes only from `runs_per_class` is incorrect.
- `qkd_pipeline.py:3464–3585`: evaluation saves independent test/stress NPZ arrays with labels, calibrated class probabilities, group IDs, anomaly score and validity mask. Model-specific AUROC is *binary honest-versus-any-attack ranking*, while multiclass macro-F1 is calculated separately.
- `qkd_pipeline.py:3145–3158`: `MODEL_MATRIX` includes summary MLP, no-AE controls, AE mean, LSTM, Transformer, JEPA and hybrid variants. A configured architecture or a named branch does not itself prove that a full fit completed.

## Primary scientific limitations / potential publication blockers

1. **Simulator version mismatch: confirmed.** Old BKM07 tables cannot validate the corrected simulator. Regenerate fresh data/results without overwriting the old evidence.
2. **Missing raw inputs/checkpoints for independent replay: confirmed for tracked Git outputs.** No `out/data` or `.pt` checkpoints were found at inspected starting branch. Saved prediction NPZ can still enable independent metric recomputation; archived JSON can validate arithmetic from confusion matrices.
3. **Repeated tuning/inspection of historical test sets: explicitly acknowledged by original notebook.** Unseen-profile findings need a genuinely untouched primary dataset with a frozen analysis specification.
4. **Early detection wording: unsupported.** The intervention label is enabled at round zero; the model aggregates later windows. Prefix-delay reported from saved sequences does not establish pre-event prediction.
5. **Security claim: unsupported.** No reconciliation, privacy amplification, authentication or composable finite-key security is implemented by this ML pipeline.
6. **Physical generalisation: unverified.** Synthetic honest noise, detector setting choices and attacks may differ from deployed optical links; hardware trials or independently calibrated sources are absent.
7. **False-alarm confidence limits: critical.** 0/30 honest alarms does not prove FAR <=5%; the notebook itself reports a one-sided exact upper bound around 9.5%. A statistically sufficient independent honest test population is needed.
8. **Cross-branch comparisons are not paired by default.** Differences in physics revision, preprocessing, session sizes, class definitions, split, thresholds and hardware mode prevent naive cross-table rankings.
9. **Simulation shortcuts and target leakage:** model input excludes `eval_meta` by design, and session-level splits guard window overlap, but generator-specific labels/parameters remain a distributional shortcut risk. Raw session hash collision/independence across *different saved roots* cannot be confirmed with the committed archive alone.
10. **E91 physical idealization:** default E91 loss/dark counts are ideal. Emitted-bit and CHSH monitors do not equate to device-independent security claims.

## Independently recomputed committed metrics

From six original `out/results/.../seed0.json` confusion matrices (same blob revisions recorded in the separate notebook verification cell), accuracy was recomputed as diagonal sum / total and macro-F1 as the unweighted mean of per-class `2 TP / (row + column)` using a zero score for unsupported classes. All matched the stored metrics to 1e-10.

| Protocol | Model | N | Stored and recomputed accuracy | Stored and recomputed macro-F1 |
|---|---|---:|---:|---:|
| BB84 | AE-LSTM | 150 | 0.326667 | 0.257882 |
| BKM07 | AE-LSTM | 90 | 0.744444 | 0.727686 |
| E91 | AE-LSTM | 120 | 0.408333 | 0.401280 |
| BB84 | Logistic | 150 | 0.400000 | 0.403401 |
| BKM07 | Logistic | 90 | 0.833333 | 0.828924 |
| E91 | Logistic | 120 | 0.433333 | 0.434435 |

These are **arithmetic validations of historical stored confusion matrices**, *not independently reproduced predictions*. They do not validate simulator physics or independently recalculated AUROC. Historical BKM07 values remain subject to the simulator-version barrier.

## Required commands and execution limits

```bash
git switch audit/scientific-verification-20261204
python -m pip install -r requirements-research-cpu.txt
python qkd_pipeline.py selftest
python -m unittest discover -s tests -v
python -m unittest test_research_extension -v
python -m jupyter nbconvert --to notebook --execute QKD_full_pipeline.ipynb --output QKD_full_pipeline_verified_execution.ipynb
```

To independently reproduce the historical results, restore a code-compatible original `out_full_new/` dataset with its `data/` subfolders, source hash, config, splits and arrays. **Do not** bypass load-time source-hash validation just to make legacy results load on a corrected physics version. For *new* results, use a fresh output root with `python qkd_pipeline.py all --out out_audit_full_20261204`, and report those new outputs as a different experiment.

**Validation performed in this audit:** remote tree enumeration; Python runner signature/code-level review; notebook cell-level static review; direct JSON/CSV artifact examination; confusion-matrix recomputation for six stored records. **Validation not performed:** Python imports, full pytest/unittest run, GPU training, executable notebook run, full NPZ replay, Git clone, hidden workstation results, physical apparatus tests. No passing test claim is made for any of these.

## Readiness verdict

**Not publication-ready as an independently confirmed QKD attack-detection claim.** Strongest defensible current contribution: a *simulation-based, exploratory benchmark of observable-count monitoring, calibration failures, and the limits of BKM07 reflected CTRL measurements under different interception profiles*, including negative transfer and temporal results. The exact claim depends on simulator revision and an untouched primary confirmation. Use a dated, frozen primary evaluation and publish matching source/config hashes, datasets, predictions and confidence intervals before making confirmatory or security-related claims.
