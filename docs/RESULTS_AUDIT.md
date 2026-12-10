# QKD results audit — 9 December 2026

## Evidence and limits

Audited base commit: `d9dccf8dc21a266202360bde714585786a00b8b6`.
The uploaded export has SHA256 `80961b427c8d948435964866259622019374ebbc39ed6e00c1afbb720ad2c50c`.
Exported Python files that also exist in the checkout match its source bytes.
The archive reader recovered **1,297 individual binary metrics JSON records**.
These are evaluations, not independent datasets. It also recovered the complete
480-row `out_transfer_final/full_features/results.csv` and the historical
`out` and `out_full_new` main tables. Overlapping representations of the same
result are not pooled as independent evidence.

The exporter reached its **536,870,912-byte selected-result cap**. It omitted
19,688 transfer files due to this cap, including primary/representation/support
summary tables. Checkpoint contents and original feature arrays are absent.
Therefore, this audit cannot verify checkpoint deserialization, reconstruct
historical ROC curves, or declare the whole workstation run complete.

The inventory reports 2,245 transfer checkpoints and 330 completion-marker
candidates; these are file counts, not success verification. There are also
180 confirmation checkpoints, 820 follow-up checkpoints and 2,260 full-new
checkpoints. Zero scan errors means files were scanned successfully, not that
training or scientific validation succeeded.

## Recovered historical tables

Exact tables are preserved under `physics_audit/`:

- `out_main_summary.csv`: 189 model/protocol summary rows.
- `out_full_new_main_summary.csv`: 201 rows; do not pool with the older generation.
- `available_full_features_results.csv`: all 480 recovered stage results.
- `binary_full_feature_leaderboard.csv`: within-protocol mean/SD/count by schema,
  model and representation, without mixing independent dataset identities.

The older main tables use multiclass F1 alongside binary attack-score metrics.
Portable transfer uses binary honest/attack F1. They answer different questions;
F1 values must not be compared as if the tasks were identical.

## Within-protocol binary results available in the full-feature stage

Below are the best mean macro-F1 configurations in the **available full/specific
stage**, not a claim about missing primary/support stages. Five training seeds
reuse the test dataset. Values rounded here; exact values are in the CSVs.

| Target | Configuration | Macro-F1 | AUROC | Attack recall | Honest false alarms |
|---|---|---:|---:|---:|---:|
| BB84 | Full logistic (F1 tie with full boosting and specific logistic) | .352614 | .645000 | 20.00% | 3.33% |
| BKM07 | Specific MLP | .893013 | .957778 | 86.67% | 3.33% |
| E91 | Specific MLP | .550444 | .728148 | 40.22% | 0.00% |

BKM07's strong result is a property of these attack/noise distributions, not a
proof that this protocol is inherently easier to protect. E91's zero observed
false alerts is based on a finite test set and does not establish zero risk.
BB84's low recall persists with rich measurements. Existing saved-review tables
report low PNS, blocking and loss-manipulation recall; simply adding a larger
network is not an evidence-based correction.

A model-seed standard deviation of zero (seen for deterministic logistic and
boosting configurations) does not mean there is no dataset uncertainty.

## Frozen-source threshold versus target-honest threshold

The following exact source table is present in the archive:
`out_followup_20261121/saved_review/threshold_direction_summary.csv`.
These averages cover models/seeds and do not constitute one deployment model.
Only the threshold changes; the score ranking, and therefore AUROC, stays fixed.

| Source → target | AUROC | Original FAR | Target-honest FAR | Original recall | Target-honest recall |
|---|---:|---:|---:|---:|---:|
| BB84 → BKM07 | .834278 | 97.17% | 5.17% | 99.50% | 61.92% |
| BB84 → E91 | .710056 | 37.33% | 4.67% | 63.11% | 34.17% |
| BKM07 → BB84 | .590861 | 0.00% | 2.33% | 10.04% | 17.62% |
| BKM07 → E91 | .711537 | .83% | 3.17% | 31.72% | 36.44% |
| E91 → BB84 | .565632 | 0.00% | .17% | 11.21% | 17.04% |
| E91 → BKM07 | .831389 | 10.33% | 5.00% | 69.17% | 60.58% |

Plain-language interpretation: BB84 → BKM07 scores still rank many attacks above
honest sessions, but the source alarm boundary is misplaced in the target.
Recalibration greatly reduces false alerts. Into BB84, score separation itself
is weak; moving the boundary cannot create information that is absent.
Target-honest calibration is adaptation, **not strict zero-shot**.

## Independent-data confirmation summaries

Values below are mean differences in F1, transferred minus scratch. They are not
absolute accuracy, nor matched-FAR recall improvements.

| Model | Nov 21 gain ± SD across 3 datasets | Positive datasets | Nov 24 gain ± SD across 3 datasets | Positive datasets |
|---|---:|---:|---:|---:|
| AE-LSTM | .01061755 ± .00532976 | 3/3 | .02633032 ± .02905806 | 3/3 |
| JEPA-LSTM | .01284193 ± .00358149 | 3/3 | .03516561 ± .02861639 | 3/3 |
| MLP | .00349261 ± .00644716 | 2/3 | .01003468 ± .00105460 | 3/3 |

These support investigating transfer, especially the selected BKM07 → E91
contrast. They do not establish a universal advantage, a new architecture's
superiority, or control of false alarms. Report paired intervals and absolute
recall/FAR beside every gain. Training-seed replications are nested within the
independent dataset replications; they must not inflate the independent sample
size. A CI crossing zero does not prove equality, but does not establish a
positive difference at that interval's coverage either.

## Verified failure and implementation concerns

| Finding | Evidence/function | Importance | Action |
|---|---|---|---|
| Failed follow-up namespace lacked `batch_size` | Exported failed `status.json`; `tools/qkd_followup.py` now constructs it in its args helper | Execution failure, not a negative scientific result | Keep failed record; current existing regression tests pass |
| Common representation contains QBER, delta, absolute delta only | `qkd_transfer/features.py:features` | High information restriction | Preserve reference; add separately versioned richer representation |
| Original engineered ML features and portable DL features differ | `qkd_pipeline.py:collect_*`, `FEATURE_GROUPS`, `window_features` | High fairness risk if datasets/inputs differ | Match sessions before attributing gains to architecture |
| Original portable LSTM advances hidden state through invalid windows | `qkd_transfer/models.py:Network.embedding` | Medium modeling concern, not demonstrated split leakage | New recurrent code skips hidden-state updates on invalid windows; old code preserved |
| Run/session splitting exists | `qkd_transfer/data.py:validate` | Positive control, not proof independent seeds contain new datasets | Validate IDs, hashes and duplicates; bootstrap complete runs |
| Few-shot budget excludes extra target validation/calibration sessions | `qkd_transfer/experiments.py:make_fit` | High claim interpretation issue | Record all supervised/reference resource counts |
| Historical output reuse alone does not verify checkpoint/model behavior | Hash-only archive | Audit limit | Verify trusted checkpoints locally before comparisons |
| Exact-K completed-run windows have variable physical duration | `simulate_observations`, `window_features` | High online-monitoring limitation | Separate fixed-emission diagnostic version; no streaming claim |
| No proof of complete historical run | Partial export, markers only | Evidence gap | Run archive audit on a full local export or regenerate reports from saved predictions, not datasets |

No new model has yet demonstrated better research performance. New code tests
and synthetic smoke fits establish execution correctness only.

## Graphs from the recovered full-feature binary stage

The horizontal axis is the metric value; rows are model/representation
combinations. Recall rewards detecting attacks, while smaller honest FAR means
fewer false alerts. Error bars show training-seed SD on a shared dataset, not
confidence intervals across independent channels. Similar bars do not establish
statistical equivalence or superiority. These plots show full inputs only;
specific-schema winners are listed separately above.

![BB84 saved full-feature binary results](physics_audit/figures/bb84_historical.png)

BB84 recall remains low across architectures; stronger temporal capacity alone
has not resolved the difficult attack families in these saved results.

![BKM07 saved full-feature binary results](physics_audit/figures/bkm07_historical.png)

Many BKM07 models perform strongly, so the evidence does not establish a unique
advantage from AE/JEPA complexity. False-alarm differences matter alongside F1.

![E91 saved full-feature binary results](physics_audit/figures/e91_historical.png)

E91 has more modest recall even when false alarms are low. The physical
visibility/depolarization ambiguity provides one concrete limitation to test.
Historical ROC coordinates were not available in this export; AUC values alone
are insufficient to reconstruct a curve. New evaluations save actual ROC/PR
coordinates and `qkd_physics.plots roc` renders those coordinates.
