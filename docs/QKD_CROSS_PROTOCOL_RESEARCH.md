# Physics-informed QKD monitoring: research audit and implementation

**Status, 9 December 2026:** historical evidence audited where available; new
modular code and lightweight tests implemented; full new research matrix has
not run. No new detector superiority or publication novelty is claimed.

## 1. Research question

Which observable changes distinguish attacks from legitimate channel noise,
and can a detector use those changes across BB84, BKM07 and E91 at a practical
false-alarm rate? Separate three questions: information available in the
measurements, information preserved in the features, and information learned
by the classifier. A failure at the first stage cannot be fixed at the third.

## 2. Repository map and execution path

| File | Actual role |
|---|---|
| `changed.py` | Large historical notebook-style ML/DL study, original engineered features, CNN/recurrent/Transformer and cross-protocol/DANN code |
| `qkd_ml_v3.py` | Older classical workflow including RF, boosting and Isolation Forest |
| `qkd_pipeline.py` | Standalone simulator, sufficient-statistic extraction, AE/JEPA, temporal detectors, classical and transfer experiments |
| `qkd_transfer/data.py` | Loads existing arrays/schema/run IDs/splits; validates grouping and records duplicates |
| `qkd_transfer/features.py` | Portable common/support/specific/full inputs, preprocessing and summaries |
| `qkd_transfer/models.py` | Portable logistic/RF/boosting/MLP/LSTM/AE-LSTM/JEPA-LSTM |
| `qkd_transfer/experiments.py` | Source fits, locked calibration, few-shot, joint/LOPO and caching |
| `qkd_transfer/evaluation.py` | Binary metrics, honest threshold and run-level bootstrap |
| `tools/review_transfer_outputs.py` | Saved prediction diagnostics |
| `tools/qkd_followup.py` | Historical review and independent-data confirmation |
| `qkd_physics/` | New versioned benchmark, diagnostics, attribution and ablations |

`physics_audit/historical_classes.csv` inventories classes and source locations;
presence in source does not establish that a particular model completed a run.
No old implementation was rewritten. The exported source matches the audited
checkout. Available Git history is shallow; the exporter separately records
recent historical commits. Earlier source versions and unavailable checkpoints
were not exhaustively reconstructed.

## 3. Data generation and feature differences

`simulate_observations` samples operating conditions and attack intensity,
invokes a protocol simulator/extractor, then `window_features` constructs
numerator/denominator arrays. Metadata are separate. `generate` saves feature
arrays and run records; `split_groups` separates sessions. Honest noise and
attack intensity distributions should be checked by source/config version,
not inferred from a filename.

BB84 uses Poisson pulses and decoys; BKM07 uses CTRL/SIFT and forward/return
carrier transformations; E91 samples joint Born probabilities from density
matrices. These are synthetic observations, not hardware data. The original
engineered ML feature collectors include aggregate spectral/correlation,
decoy/channel-relative and baseline-derived quantities not identical to the
portable common schema. Therefore “same simulator” does not imply “same input
information.” Exact recovered datasets and simulations must be compared before
making an ML-versus-DL architecture claim.

The standalone window schema includes key/basis error rates, detections,
acceptance, signal/weak/vacuum gains, counts, nine E91 setting correlations and
CHSH. Unsupported quantities have zero denominator/mask. The portable common
schema retains only key-QBER and its signed/absolute adjacent difference.
Specific removes key-QBER and the duplicate BKM07 return field; full removes
the duplicate but retains all other supplied fields. “Specific” is a masked
union, not evidence that every protocol measures every feature.

Training seeds change model randomness on an existing dataset. They do not
create independent simulation datasets. Dataset seed and array hash remain
separate identifiers. An exact duplicate observed vector may happen naturally
in low-count data; it is a warning to investigate, not automatic proof of leak.

## 4. Historical results and what they mean

See [RESULTS_AUDIT.md](RESULTS_AUDIT.md) for numerical results, recovered exact
CSV tables, uncertainty caveats and missing evidence. The strongest recovered
full/specific binary within-protocol mean F1 configurations are logistic/tied
baselines for BB84, specific MLP for BKM07 and specific MLP for E91. This does
not rank unexported primary/support configurations.

The practical difference is substantial: BKM07's best recovered configuration
catches about 87 of 100 attacked sessions while falsely alerting on about 3 of
100 honest sessions in the saved tests. E91 catches about 40 of 100 attacks;
BB84 about 20 of 100. These are empirical rates under specified simulation
mixtures, not guarantees for real attacks. E91's observed zero false alarms
has finite-sample uncertainty.

The six directional threshold comparisons distinguish a misplaced boundary
from weak information. BB84 → BKM07 has useful score ranking but a disastrously
permissive source boundary. Into BB84, AUROC around .57–.59 indicates weak
ranking; moving the boundary alone cannot fix that. Few-shot confirmation gives
positive average AE/JEPA F1 changes, with variation across independent datasets.
A larger F1 is not automatically better security if it costs more false alerts.

## 5. Reading the metrics

An attack alert on an attacked session is a true positive (TP); an alert on an
honest session is a false positive (FP). Missed attacks are FN; correctly quiet
honest sessions are TN. Recall=TP/(TP+FN); false-alarm rate=FP/(FP+TN);
precision=TP/(TP+FP). Accuracy=(TP+TN)/all sessions. F1 is the harmonic mean
2*precision*recall/(precision+recall). Binary macro-F1 averages the honest and
attack class F1 values. It should not be confused with attack recall.

ROC plots attack recall vertically against honest false alarms horizontally
while moving the alarm threshold. AUROC measures ranking across those
thresholds; .5 is chance ranking under the usual independent sampling
interpretation, and 1 is perfect ranking. It does not tell us recall at a low
false-alarm operating point. PR curves show precision against recall and depend
on attack prevalence. Average precision is the recorded PR summary, which need
not equal trapezoidal PR area. Brier score averages (score-label)^2; ECE compares
mean score with observed attack fraction in bins. Uncalibrated anomaly scores
must not be interpreted as attack probabilities just because they lie in [0,1].

A “1% cutoff” means a boundary selected from independent honest calibration
sessions with a target 1% false-alert probability under exchangeable honest
conditions. It is not a physical QBER security threshold and not a guarantee
under drift. The code uses order rank ceil((n+1)(1-alpha)) and strict `>`.
With too few honest sessions it returns a boundary that raises no alerts;
this insufficiency is recorded. At least 99 honest calibration samples are
needed for a nontrivial .01 rank, and substantially more are needed for tight
performance uncertainty. Test FAR and its interval must still be reported.

## 6. Physical findings and limitations

[PHYSICS_OBSERVABILITY.md](PHYSICS_OBSERVABILITY.md) derives the actual attack
maps, noise equations, detection laws and indistinguishable cases.
The confirmed examples are forward-BKM07 blindness of return-key QBER and
E91 isotropic-depolarization equivalence to honest lower visibility.
BB84 PNS-matched is an important negative control. Detection performance does
not replace privacy amplification or a finite-key security proof.

Additional concerns include optional BKM07 optics, independent E91 losses,
coincidence filtering, phenomenological rather than measured drift, and
exact-K/offline windows. The new fixed-emission diagnostic is separately
versioned and explicitly resets detector memory at segment boundaries.

## 7. New architecture and experiment design

[ARCHITECTURE_DESIGN.md](ARCHITECTURE_DESIGN.md) describes every registry entry,
branch, pooling choice, loss and compatibility condition. Classical baselines
and temporal models use the same run splits and observable schemas. Honest
prediction/reconstruction training excludes attacks. Strict zero-shot does not
fit target preprocessing, encoder parameters, validation selection or cutoff.
Joint training knows all protocols; LOPO excludes the held-out protocol from
all fitting stages. Few-shot experiments record extra validation/calibration
costs instead of presenting training-label counts as total annotation cost.

The physically motivated multibranch model is a hypothesis. A shared TCN,
known-protocol private TCN, local multiscale branch and frozen honest predictor
provide candidate information to a gate. There is no claim that the gate learns
semantic understanding or that removing protocol identity always helps.
A private-only model is not allowed to infer through a random unseen expert.

## 8. Experiments implemented versus executed

| Experiment | Code status | Execution evidence |
|---|---|---|
| Archive audit | Implemented | Uploaded archive read; missing-file limits reported |
| All registry models tiny fit/score | Implemented | 35 entries passed CPU smoke |
| Three-model within/zero/few/LOPO/joint smoke | Implemented | 66 jobs, no failures on synthetic infrastructure fixture |
| BB84/BKM07/E91 physical controls | Implemented | Unit tests and small fixed-emission pilot executed |
| Analytical finite-count observability | Implemented | Exact binomial calculations executed |
| Fixed identity-encoder pooling toy | Implemented | Executed; not QKD performance evidence |
| Full historical-data new-model matrix | Implemented for compatible cells | **Not run: arrays/workstation GPU unavailable here** |
| Frozen learned-encoder pooling | Implemented | Lightweight fixture validation; no research result yet |
| Branch/loss/DANN-weight ablations | Configuration generator/serial runner | Research runs pending |
| Permutation/TreeSHAP | Implemented posthoc diagnostics | Research-data runs pending |
| Run-level paired transfer gains | Implemented | Fixture test; research gains pending |
| Exact original InceptionTime ensemble, LoRA | Not implemented | No results |
| Noise-invariance/contrastive/localization/physical likelihood losses | Not implemented | No results |
| Complete controlled duration/noise classifier matrix and hardware latency | Not completed | No results |

The matrix has compatibility exclusions, not a silent universal mapping of
protocol-specific quantities. Original ML-feature recovery into exactly the
same current dataset is not yet complete because the archive lacks original
arrays/records needed to reconstruct all engineered features.

## 9. Literature and novelty

[LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) records verified papers and scope.
Temporal QKD diagnostics, honest-only receiver anomaly detection, DANN,
multiscale processing and pooling methods all have precedents. Therefore none
is itself a defensible new contribution here. The promising contribution is
an explanation of protocol-dependent observability, calibration shift and
label-efficient transfer that survives independent data and false-alarm tests.
That contribution remains a research hypothesis until the benchmark runs.

## 10. Deployment assessment

One known-protocol joint model is technically possible but must be compared
with separate protocol models. Private branches require knowing the protocol.
An unseen protocol uses a trained shared branch only where measurements have
compatible meanings. Honest-only recalibration requires a trusted independent
reference period and is distinct from zero-shot inference.

The new causal encoders do not make completed-session pooling automatically
streaming. Prefix evaluation, sequential false-alert control, time units and
detection delay must be added before claiming online latency. TimesNet FFT and
patch classification are explicitly offline. No runtime or VRAM performance
on the user's RTX4090 has been measured.

## 11. Next execution and scientific decision

[EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md) gives setup, tests, pilot, serial
execution, resumption and analysis commands. Do not delete old outputs. A new
configuration/code version needs a new output directory. The uploaded old
failed run remains an evidence record rather than being erased.

Primary decision: compare recall at the same intended 1% and 5% calibration
levels and report actual test FAR with intervals. Pair comparisons on identical
sessions, retain independent dataset replications, and inspect per-attack
results. Select architecture and hyperparameters on validation only. Reserve
fresh independent datasets for confirming a selected improvement. With a large
model/loss matrix, uncorrected selection of the largest test score would create
a winner's curse; exploratory rankings are not confirmatory superiority tests.

**Conclusion:** available results establish important limits and motivate
focused physics/representation tests. They do not yet establish a publishable
universal detector. The new implementation makes those hypotheses testable
while preserving the historical evidence; substantial scientific execution
and some requested extensions remain outstanding.

Finalized 10 December 2026: see `physics_audit/validation/release_status.json`
for the final test/smoke status. The additional `common_physics_v1` schema
supports strict transfer using common finite-count precision features. The
expanded default plan is 30,440 fits, not 30,440 completed experiments.
