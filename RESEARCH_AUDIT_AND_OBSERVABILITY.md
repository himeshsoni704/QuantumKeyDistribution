# Physics-informed detection in BB84, BKM07 and E91

**Evidence and mathematical audit — 9 December 2026 (version 0.2)**

## Scope and provenance

This report documents the available historical evidence and provides *testable hypotheses* for the newly implemented diagnostic extension. It is **not** an assertion that the full new experiment matrix, a live simulator-physics audit, or corrected simulations have been executed. The original experiments run separately; the extension is additive. A reproducibility review of new real results must be performed from `out_full_new`, `out_qkd_exhaustive_full` and their checksum-protected manifests on the workstation.

Reviewed material:

- Current branch: `research/exhaustive-protocol-matrix-20261209`, specifically `qkd_transfer/{data,features,models,experiments,analysis,evaluation}.py`, `qkd_cross_protocol/{matrix,models,runner}.py`, current README and the completed-result figures the researcher supplied.
- Historical reports: `QKD_ML_Pipeline_and_Results.pdf`, `QKD_Combined_ML_DL_Report.pdf`, `QKD_Comprehensive_ML_DL_Report.pdf`. Scores below are reported historical figures rather than rerun verification.
- The existing full-stage launcher has 40 named stages. At the last user-reported check 8 were complete, stage 9 was running. Future status must be read from the workstation logs.

**Not yet independently verified:** complete Git ancestry and all branches/checkpoints, original per-pulse event traces, complete class ID mapping, matched-noise re-simulations, the physical correctness of every attack implementation, and the simulator change history. These require the actual workstation data/generator execution and versioned audit. No physical security claim should rely on the metrics alone.

## Current results actually supplied

Reported best within-protocol five-initialization-seed results in the first eight complete stages:

| Protocol | Model/split | Macro-F1 | AUROC | Attack recall | Honest FAR |
|---|---|---:|---:|---:|---:|
| BB84 | Shared / specific | 0.3727 | 0.6356 | 0.2167 | 0.0000 |
| BKM07 | Shared-Private / specific | 0.9132 | 0.9603 | 0.9000 | 0.0400 |
| E91 | MoE / full | 0.5520 | 0.7424 | 0.4044 | 0.0000 |

Test-selected best values are descriptive; their confidence intervals and independent simulation-seed replication have not yet been verified. The E91 MoE/specific has a higher reported AUROC of 0.7450, but not the highest macro-F1. These metrics are for **binary attacked versus honest**, not for classifying attack families.

Historical classical ranking (different simulator cohorts/protocols, not a matched controlled comparison): BB84 RBF SVM AUROC 0.7848, BKM07 logistic regression AUROC 0.8804, E91 logistic regression AUROC 0.8065. Historical neural common-schema comparison: BB84 JEPA-LSTM macro-F1 0.349; BKM07 MLP 0.797; E91 AE-LSTM 0.509. Do not subtract those historical AUCs from the new ones and call it an architecture effect.

### Historical BB84 feature-ablation evidence

In the prior new-feature study, BB84 full features scored AUROC 0.6309 / attack recall 22.03%, versus QBER-only AUROC 0.6141 / recall 21.83%. For full features, per-attack recall was approximately: intercept-resend 66.31%; PNS 6.05%; blocking 8.59%; loss manipulation 7.16%. These had comparable but not identical FARs and are not proof of impossibility. They are evidence that aggregate weakness is **attack-family-specific**. The proposed extension measures per-feature separation and per-attack detection independently.

## Physics: what is expected, and what is actually observable?

The core inference problem is to distinguish distributions of accessible measurements `X` under H0 (honest channel) and H1 (attack) with nuisance variables θ (distance, optics, visibility and detector noise):

`P_H(X) = ∫ P(X | honest, θ) p_H(θ) dθ`

`P_A(X) = ∫ P(X | attack, θ, strength, timing) p_A(θ,...) dθ d...`

These can overlap even if a simulator provides a perfect *oracle* distinction from the attack flag. A deployed detector never observes the flag, hidden Eve actions or generated physical nuisance values unless a specific sensor records them. The extension uses only observed feature numerators, denominators, availability masks and time windows.

For equal class priors, the optimal achievable classification error is `(1 - TV(P_H,P_A))/2`, where `TV` is total variation distance. Every test with false-alarm rate `α` has attack-detection rate at most `α + TV(P_H,P_A)`. Pinsker's inequality `TV(P_H,P_A) ≤ sqrt(KL(P_A||P_H)/2)` supplies a conservative mathematical link between low conditional information and poor detection. If the two observed distributions are identical, `TV=0` and no classifier can beat random guessing under balanced priors, irrespective of depth. Estimating this accurately from finite, high-dimensional data is nontrivial; empirical AUROCs do not establish exact TV/KL bounds.

### BB84: errors and decoys

A phase-randomized coherent source has photon distribution `P(N=n | μ) = exp(-μ) μ^n / n!`. Ordinary transmittance over a link of length L is approximately `η_f=10^(-α L/10)`, multiplied by coupling and detector efficiency as appropriate. The observed gain for intensity μ can be written `Q_μ = Σ_n P_μ(n)Y_n` where `Y_n` is the click probability conditional on emitting n photons. The observed intensity-conditioned error yield is `E_μ Q_μ = Σ_n P_μ(n)Y_n e_n`.

- **Intercept-resend:** an ideal full random-basis intercept-resend attack adds a sifted QBER of about 25% in a noise-free, conventional BB84 setting; weak fractional attacks contribute approximately `f/4` before nonlinear noise interactions. Misalignment/drift can increase QBER in similar ways, so QBER is not a unique indicator of intent.
- **PNS:** Eve can preferentially exploit multiphoton events with little or no added bit error. A model using only QBER can be powerless. Legitimately measured signal/decoy/vacuum gains can constrain intensity-dependent yields, but *only if those intensities were actually emitted and counted in the current simulator/experiment*. Photon-number truth (`n` sampled by the simulator) is not a deployable Bob-side observable.
- **Blocking and loss manipulation:** a decrease in detection can mimic longer fibre distance, connector loss or reduced efficiency. Without an independently obtained link baseline or intensity-resolved statistics, detecting cause may be impossible; a different architecture cannot restore absent instrumentation.

**Controlled tests:** verify the BB84 arrays' `feature_schema.json` and generating code first. Compare measured signal/decoy yields, ratios, confidence intervals and count-support; do not synthesize imaginary decoy columns. Match honest/attack channel nuisance conditions; vary PNS intensity and loss compensation. Compare a split-conformal score based on binomial and Poisson predictive likelihoods to MLP, RBF-SVM, boosted trees and multiscale TCN at fixed 1% and 5% target FAR.

### BKM07: SIFT/CTRL and the two-way link

A two-way optical link should distinguish forward and return transmission probabilities. In a simplified independent-loss model, `η_roundtrip ≈ η_forward × η_return × η_detector`, but Bob's intermediate measurement/re-preparation, detectors, dark counts, and basis selection require explicit bookkeeping. A nominal `η_oneway**2` may be an approximation, not a validated device model.

SIFT rounds allow error comparisons; CTRL reflections provide disturbance witnesses in complementary preparations. A forward-only attack and a return-only attack can affect these counters asymmetrically. A combined model can leverage `qber_key`, `qber_zs`, `qber_xc`, `qber_zc`, `ret_monitor` *where physically observable and present*. However, correlated misalignment, dark counts and nonstationary loss can mimic attack signatures. The original study has already noted the need to audit application of Bob efficiency and missing dark-count contributions. The strong current BKM07 result is *simulator-condition-specific*, not evidence that BKM07 is intrinsically less secure than BB84/E91.

**Controlled tests:** independently vary forward vs return attenuation, Bob efficiency, background/dark yield and misalignment. Verify conditional round-trip probability against a simplified closed-form model. Test symmetric/asymmetric intercept-resend under matched conditions, then stress a classifier trained on one noise population against an independently sampled nuisance distribution.

### E91: entanglement correlations and honest visibility

Under a Werner-state assumption `ρ(V)=V|Ψ−⟩⟨Ψ−|+(1−V) I₄/4`, compatible key-setting measurements give `QBER=(1−V)/2`, and optimally chosen Bell settings give `|S|=2√2 V` in the idealized model. A depolarization channel can reduce the effective visibility to `V_eff`. If a malicious depolarization channel and an ordinary visibility decrease produce the **same full detected state and measurement distribution**, their detection problem is exactly nonidentifiable from those measurements.

If all that survives into the model is QBER and CHSH, a CNN/Transformer cannot infer which physical cause produced that effective visibility. If legitimate independent visibility monitoring or additional setting-resolved statistics are accessible, they may improve conditional detection. Bell-value uncertainties depend on setting-specific sample counts; loss, efficiency, coincidence filtering and selection assumptions influence actual security interpretation. Do not fabricate CHSH from a single QBER value unless the simulator has verified the required measurement settings.

**Controlled tests:** first verify that all four setting-pair correlations, their denominators and coincidence time series are present. Compute confidence intervals for Bell S from observed counts. Compare nominal visibility-decrease-only honest examples against matched attacked samples with the same effective visibility. If they are observationally equivalent, document an identifiability limit rather than advertising a detector improvement.

## Why temporal models could fail

In the inspected `qkd_cross_protocol/models.py`, shared temporal information comes from a causal multiscale CNN with dilations 1,2,4. Outputs are *mean-pooled*. The so-called protocol-private branches consist of a per-window MLP followed by pooling, not independent private TCNs. A disturbance present in 2/50 windows may be diluted by mean pooling, but this has not yet been experimentally established.

The new frozen-encoder test trains a fresh readout for each of mean, max, top-2, log-sum-exp, gated, attention and max-adjacent-change pooling. Fair comparison means **same frozen source encoder**, same train/val/cal/test groups, same head training budget, threshold chosen only on honest calibration, and no test-tuned pooling choice. Window validity masks must be respected. The new multibranch model separately learns a local temporal TCN and true protocol-private TCNs; the honest predictor is pretrained on honest source samples, then frozen by default, to prevent attack-trained prediction from masquerading as normality modelling.

## Defensible analysis protocol

1. Freeze the original 40-stage dataset, code hashes and results. Repeat any discrepancy on its original branch and results folders, never modify the source mid-run.
2. Confirm class IDs and available measurements. Preserve an explicit `missing_measurement` tag instead of zero-filling a measurement never collected.
3. Diagnose by actual attack class, channel condition and strength. Without metadata, report *numeric class ID* and state that attack-strength stratification is unavailable.
4. Fit all scalers on train; tune architecture hyperparameters on validation; compute thresholds on source `cal_B` honest observations; reserve held-out test for final evaluation. Strict zero-shot uses no target observations in preprocessing/calibration/training.
5. Report AUROC/AUPRC **and** binary macro-F1, attack recall and honest FAR at fixed nominal 1%/5% FAR. The conformal threshold may be infinite when calibration support is insufficient. Do not silently relax it.
6. Use matched run-level bootstrap and fixed-model seeds; use **independent simulated data-generation seeds** to estimate broader variability, when they become available. Use Holm-adjusted tests for preregistered primary comparisons. Do not treat five training seeds on the same test sessions as independent datasets.
7. Rerun top new model and original baseline at a matched noise/data regime and identical evaluation protocol. Historical ML AUCs from different cohorts are context, not numerical superiority evidence.
8. Compare time-series baselines (InceptionTime, MiniRocket/MultiRocket, causal TCN, GRU) with equivalent receptive field and resource budgets. Report parameter counts, training seconds, memory and latency when measured.
9. Only claim an improvement when the paired interval and prespecified operating-point contrasts support it, without compromising nuisance robustness.

## Literature comparison (not matched benchmarks)

| Work | Evidence type | Important relevance / comparability limit |
|---|---|---|
| Ma, Qi, Zhao & Lo, *Practical Decoy State for Quantum Key Distribution* (PRA 2005), DOI 10.1103/PhysRevA.72.012326 | QKD theory | Signal/decoy observations constrain multiphoton security; not an ML attack-detection benchmark. |
| Liu et al., *Deep anomaly detection for active attacks on the receiver in QKD* (Optics Express 2025), DOI 10.1364/OE.575434 | Receiver operational-state anomaly detection | Shows relevance of honest-only normal behaviour, but uses different observed signals and attacks than synthetic PNS. |
| Ismail Fawaz et al., *InceptionTime: Finding AlexNet for Time Series Classification* (DMKD 2020), DOI 10.1007/s10618-020-00710-y | Generic time-series classification | Strong 1D CNN architecture family, no direct QKD sensitivity claim. |
| Tan et al., *MultiRocket: Multiple pooling operators...* (DMKD 2022), DOI 10.1007/s10618-022-00844-1 | Generic time-series classifier | Efficient comparator for modest-length window sequences, no demonstrated benefit on this QKD dataset. |

## Release status

- Implemented: split-aware original-data feature diagnostics, validation-only SHAP/permutation importance, classical controls, 7 frozen-encoder pooling heads, honest-only predictive anomaly baselines, a multibranch architecture and controlled bench driver with paired per-attack test metrics and new few-shot budgets.
- Implemented: strict main-matrix no-overlap guard; staged GPU queue; exact checkpoint/resume at source-fit and few-shot-adaptation completion boundaries; output checksums and manifests.
- Not implemented: physically corrected per-pulse simulators and new controlled dataset generator, complete published architecture registry (MiniRocket/MultiRocket, exact TimesNet/PatchTST etc), conditional physical estimators, systematic data-seed replication, fully automated significance corrections, actual workstation training and recorded new test numbers. These cannot be claimed as completed from local synthetic testing.
