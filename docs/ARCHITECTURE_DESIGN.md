# Architecture design and experimental contracts

## Baseline pipeline

```mermaid
flowchart TD
  A[Independent simulated sessions] --> B[Disclosed observations and count supports]
  B --> C{Representation}
  C --> D[Unchanged common / specific / full]
  C --> E[Versioned physics_v1]
  D --> F[Training-only preprocessing]
  E --> F
  F --> G[Classical summaries or temporal model]
  G --> H[Validation selects stopping epoch]
  H --> I[Independent honest calibration]
  I --> J[Frozen test predictions and per-attack metrics]
```

A sequence is one session, not 50 independent training samples. A mask says
whether a measurement exists; zero errors with positive support differs from
no disclosed comparisons. No simulator labels or hidden channel parameters
enter feature vectors. Original three schemas call `qkd_transfer.features`
unchanged. `physics_v1` adds log support, first differences, absolute changes
and observable consistency residuals. Its decoy residual is disabled unless
public intensities are explicitly recorded in the dataset config. Never infer
unknown historical source settings from a current default. E91 residuals use
the ideal Werner relation; they are diagnostics, not valid constraints on all
real channels or evidence that deviations necessarily mean Eve.

## Registry and what the names mean

| Registry entry | Actual computation | Main limitation |
|---|---|---|
| logistic | Logistic regression on masked mean/std/min/max/availability | Discards temporal order |
| rf / decision_tree | Trees on the same summaries | May exploit simulation shortcuts |
| boosting / xgboost | HistGradientBoosting or explicit XGBoost | Different implementations are named separately |
| svm | RBF SVC with probability estimation | Can be expensive as session count grows |
| isolation_forest | Honest-only isolation forest | Anomaly score is not attack probability |
| minirocket / multirocket | aeon implementations on channels × time, including masks | Optional dependency and compilation overhead |
| mlp | Window MLP, temporal pooling, binary head | No explicit inter-window sequence model |
| cnn | Three causal convolution blocks without residual skip | Compact implementation |
| resnet | Three causal residual convolution blocks | Compact 1D ResNet, not a paper reproduction |
| inception | Parallel kernels 3/7/15 and projection | Inception-style block, **not** the full InceptionTime ensemble |
| lstm / gru | Recurrent encoder, skipping hidden-state updates on absent windows | Serial recurrence overhead |
| tcn | Causal residual dilations 1/2/4 | Finite receptive field |
| multiscale_tcn | Parallel causal kernels 3/7/15 | Tests local scale diversity |
| transformer | Two causal Transformer layers, sinusoidal positions | Small masked-sequence implementation |
| timesnet | FFT-derived top periods, folding, parallel 2D kernels, weighted merge | Compact TimesNet-style variant; offline FFT |
| patchtst | Shared channel-independent patch Transformer, pooled classification head | Classification adaptation; not original forecasting benchmark |
| legacy_mlp / legacy_lstm / ae_lstm / jepa_lstm | Existing portable BinaryModel implementations | Original architecture retained; new runner calibration differs |
| ae / denoising_ae | Honest-only window reconstruction, optionally corrupted input | Can reconstruct attacks too well |
| predictive_gru / predictive_tcn | Honest-only next-window prediction | Ordinary drift can also create residuals |
| shared | Shared temporal encoder/head | Protocol identity may remain encoded |
| private | Separate temporal encoders selected by known protocol | Invalid for unseen-protocol inference; explicitly excluded |
| shared_private | Concatenated shared/private representations with learned fusion | More parameters; needs ablation |
| fixed_moe | Equal-weight shared and known-protocol expert | Not learned routing |
| learned_moe | Data-dependent gate over shared/known-private embeddings | Gate may exploit protocol/noise shortcuts |
| dann | Shared encoder with gradient-reversed protocol discriminator | Only meaningful with multiple training protocols |
| physics_multibranch | Shared/private/local/residual branches and learned fusion | Physical features and honest prediction, not a security proof |

`timesnet` and `patchtst` names refer to the explicitly documented compact
implementations above, not numerical reproductions of published results.
The complete InceptionTime ensemble, original-paper hyperparameter reproductions,
LoRA and a separate predictive-autoencoder architecture remain unimplemented.
They must not be reported as tested methods.

## Multibranch model

```mermaid
flowchart TD
  X[Measurements with availability masks] --> S[Shared causal TCN]
  X --> P[Known-protocol private causal TCN]
  X --> L[Local multiscale TCN]
  X --> H[Honest-only next-window GRU]
  H --> R[Prediction residuals]
  S --> G[Learned branch weights]
  P --> G
  L --> G
  R --> G
  G --> C[Binary attack head]
```

The honest predictor is trained only on honest source training sessions and
selected with honest source validation sessions. It is frozen for subsequent
classification, so the classifier cannot redefine normality using attacks.
At time t the predictor uses observations up to t-1. Session classification is
still offline: pooling consumes the complete session. Separate prefix threshold
calibration is necessary before making any latency/streaming claim.

The private branches really are temporal convolutional encoders. In an unseen
protocol, shared/private or MoE models use the trained shared branch as the
fallback. They do not inject a random untrained target expert. Private-only
models have no defensible such fallback and are marked incompatible with
strict zero-shot/LOPO. In few-shot full adaptation a target private branch can
be trained; head-only adaptation never silently activates an untrained branch.

## Pooling

For valid temporal embeddings h_t, mean pooling averages them. Two unusual
windows among fifty contribute only 2/50 of a uniform shift to this average.
Max pooling preserves peaks but is sensitive to noisy spikes. Top-k averages
the largest values per embedding coordinate; it does not necessarily select
one identical set of physical windows for every coordinate. Log-sum-exp is a
smooth maximum. Attention learns normalized weights; gated pooling uses
normalized sigmoid weights. The change head adds the largest valid adjacent
embedding change to the mean. It is a change-sensitive feature, not a fitted
statistical change-point test.

Two experiments are intentionally separate:

1. `ablations.py` retrains each pooling architecture: measures total model effect.
2. `frozen_pooling.py` holds the same source encoder fixed, trains only readout
   parameters, recalibrates on independent source honest sessions, and verifies
   byte-equal frozen tensors: isolates pooling/readout capacity.

The Gaussian toy pooling experiment is an illustration only. Physical claims
must use controlled QKD duration/noise experiments.

## Losses and safeguards

Binary cross entropy is `-[y log p + (1-y) log(1-p)]`. Class weights balance
honest/attack totals. Focal loss multiplies this by `(1-p_t)^2` to emphasize
hard examples. Cost-sensitive loss multiplies honest examples by a configured
cost: it does not guarantee a false-alarm target.

DANN minimizes attack loss and protocol-discriminator cross entropy while
reversing the protocol gradient into the shared encoder with weight lambda.
This reduces protocol predictability only if optimization succeeds; discarding
protocol information can also discard useful attack information. Source-only
single-protocol fits have no useful adversarial contrast. LOPO/joint fits use
training protocols only, not held-out target observations.

Optional shared/private cosine-squared penalty discourages aligned embeddings.
It is an architectural regularizer, not a physical law. The next-window loss
is mean squared residual over valid observations on honest training data.
No attack example is forced to satisfy honest-channel equations. A universal
`QBER=0` or `CHSH=2sqrt(2)` training penalty would be physically wrong for noisy
channels. Such penalties are deliberately absent.

`ablations.py` generates branch removals, pooling, BCE/focal/cost, orthogonality
and domain-weight variations. Validation may choose among preregistered
candidates; final test results must not be used to revise them. Contrastive,
noise-invariance, temporal-localization and quantitatively calibrated physical
likelihood losses are not yet integrated. They require matched independent
controls and reliable labels for actual attack onset.

## Transfer protocol

Strict zero-shot reuses the source preprocessor, input mapping, encoder, head
and threshold without any target fit/calibration. LOPO uses only the two source
protocols for every fitted component. Joint sees all three protocols and is
not evidence of unseen-protocol generalization.

Fractions 1/5/10/20/50/100% select a nested random permutation **within each
original attack class**. A minimum of one observation is used for nonzero
fractions, and exact counts/groups are logged. All methods at the same budget
get the same examples. Additional target validation and honest calibration
counts are reported separately. Zero percent is the source model, never an
empty fine-tuning dataset. New head-only adaptation updates the existing binary
head; full adaptation updates the model; adapter mode fine-tunes the existing
input mapping and head. This is not LoRA and not a newly invented activation.
Legacy head-only keeps its original reset-head semantics.

Protocol-specific/full/rich schemas are preserved for within and known-protocol
joint experiments. They are explicitly incompatible with strict shared-feature
zero-shot/LOPO in this version. A common vector dimension is not enough to make
CHSH, decoy gain and CTRL error interchangeable. The plan lists exclusions rather
than silently pretending a full Cartesian matrix is scientifically valid.

Implementation accounting: `shared` uses the same backbone as `tcn`; single-
source DANN has no domain contrast, and `inception`/`multiscale_tcn` currently
share the same parallel-kernel block. These are named experimental roles or
aliases, not independent new architectures. The common network container also
allocates diagnostic modules not exercised by every model. Reports include
allocated parameters and names that received gradients; do not infer effective
model capacity from allocated parameter count alone.

### Transferable finite-count representation

`common_physics_v1` is an additional six-feature representation: common QBER
features plus log comparison support, a finite-count uncertainty estimate and
a precision-scaled adjacent change. With e errors among n disclosed bits, the
Jeffreys-binomial posterior mean is (e+1/2)/(n+1) and variance is
q_tilde(1-q_tilde)/(n+2). Adjacent changes divide the difference of posterior
means by sqrt(var_t+var_(t-1)). This scaling assumes independent windows as a
reference calculation; it is not a calibrated significance test under drift.
Missing comparisons stay masked, and zero observed errors still have nonzero
uncertainty. This common measurement definition permits strict transfer without
pretending that decoy gain and CHSH are the same observable. It adds support
information, not direct knowledge of Eve or a new physical measurement.
