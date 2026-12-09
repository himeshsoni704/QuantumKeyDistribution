# Identifiability Before Architecture: Diagnosing Weak Eavesdropping Signatures Across Three Quantum Key Distribution Protocols

**Research manuscript working draft — 9 December 2026**

**Status:** Methodology and historical/current descriptive results only. The new extension's held-out experiments have **not** run on the research workstation; the tables for new models are intentionally absent. This draft should not be submitted until the new simulation, benchmark and security audit are complete.

## Abstract (draft)

Detecting an eavesdropper from quantum key distribution (QKD) measurement statistics is challenging because legitimate loss, misalignment, visibility changes and detector noise can imitate attack-induced disturbances. We investigate simulated BB84, semiquantum BKM07 and entanglement-based E91, emphasizing whether measurement distributions are distinguishable before increasing neural-network capacity. Initial completed within-protocol experiments report five-initialization-seed binary macro-F1 values of 0.3727 (BB84), 0.9132 (BKM07) and 0.5520 (E91) for the best observed configurations; these are descriptive test-selected results, not prospective architecture comparisons. We develop a controlled study comprising attack-wise measurement ablations, feature-based and count-likelihood controls, honest-only temporal prediction, frozen-encoder pooling comparisons and a multibranch causal temporal network with protocol-private encoders. Analytic examples show that a change in Werner-state visibility can be observationally equivalent to depolarisation from the standpoint of QBER and ideal CHSH statistics. Upcoming experiments will measure attack recall at prespecified false-alarm rates, evaluate cross-protocol zero/few-shot adaptation and test whether improved measurements rather than model complexity account for recovered weak-attack sensitivity.

## Research questions

1. For each implemented attack, do the accessible count and temporal distributions differ detectably from an honest channel with comparable nuisance conditions?
2. Which original physically engineered features are absent from the newer temporal sequence representations, and which changes are genuine information gains?
3. Does frozen-encoder pooling reduce detectability of sparse attacks because of mean aggregation?
4. Does honest-only predictive modelling expose attacks not separable by supervised classifier outputs?
5. Which improvements persist under independent simulator seeds, nuisance shifts and fixed false-alarm budgets?
6. Can the method transfer across BB84/BKM07/E91 when only **shared observable** features are available to an unseen protocol?

## Physics and observation model

Let `X_t` be measured sufficient statistics and availability indicators in window `t`, `C` a channel-nuisance condition, and `A` a hidden attack intervention. The operational detector estimates `P(A≠0 | X_1,...,X_T)`, not `P(A | C, exact photon history, Eve's internal action)`. An oracle with hidden `C` and simulated labels must be explicitly distinguished from the instrumentable model.

For two class distributions over accessible observations, the optimal equal-prior Bayes risk is `R* = ½(1 - TV(P_H,P_A))`. If `P_H = P_A`, no decision rule can distinguish them. This does *not* imply that attacks with the same mean QBER are indistinguishable if other legitimately observed statistics or temporal changes differ.

**BB84.** With phase-randomized Poisson pulses, `Q_μ = ∑_n exp(-μ) μ^n/n! Y_n`. An ideal partial random-basis intercept-resend of fraction `f` adds approximately `f/4` sifted QBER before other noise, but a PNS strategy may preserve QBER. Intensity-resolved gains, when truly measured, are the relevant proposed additional observables. A simple QBER-only detector cannot attribute loss to Eve without nuisance identification.

**BKM07.** CTRL and SIFT comparisons may provide separate disturbance evidence for forward and return legs. Reliable modelling requires distinguishing forward and backward attenuation, Bob re-preparation and dark/background events; unverified simplifications should remain historical until corrected and separately versioned.

**E91.** For `ρ(V) = V|Ψ−⟩⟨Ψ−|+(1−V)I/4`, `Q=(1−V)/2`, `|S|=2√2V` with ideal settings. If an attacker and an honest component induce the same final visible `V`, the two explanations are indistinguishable from those statistics alone; multi-setting correlation and coincidence measurements may add information only when actually collected.

## Existing model audit

The original matrix includes classical logistic, random-forest and boosting controls; neural MLP, LSTM, AE-LSTM and JEPA-LSTM; and temporal Shared, DANN, Shared-Private and MoE variants. In the inspected current shared architecture, the temporal backbone is a dilated causal CNN (scales 1/2/4); pooling is a window mean; the original private route applies a window-wise MLP followed by mean pooling, rather than a separate private TCN. The new extension is designed to test these limitations without modifying the baseline checkpoints.

## Dataset and splits

The active earlier full run reports 3,500 BB84, 2,100 BKM07, and 2,800 E91 simulated sessions (8,400 total). Its source-specific splits are in the original immutable manifests and were reported in the experiment log. The extension reads the original `num`, `den`, `runs.csv`, and `splits.json`, preserving the original dataset fingerprints and window-validity masks. It does not create missing measurement counters or independently replicated datasets.

## Model and losses

A shared multiscale temporal encoder `h_s`, local TCN `h_l`, source-honest next-window predictor `\hat X_{t+1}=g(X_{≤t})`, and protocol-private temporal encoder `h_p` produce a gated representation. For a known training protocol, a gate combines shared and private logits; for a protocol unseen during source training, predictions default to the shared route, avoiding a random target-specific expert.

Default training first optimizes a masked honest-only prediction objective:

`L_forecast = Σ_{honest windows/features} m_{t+1,j}(\hat X_{t+1,j}-X_{t+1,j})² / Σ m_{t+1,j}`

The forecaster is then frozen, and the detector is trained with balanced BCE (other available ablations: standard BCE, focal). This separation avoids representing a classifier-trained predictor as an honest-only normality model. For optional `joint` training, the predictor may receive supervised gradients and must be labelled as such. Adaptation supports head-only, low-rank adapter and full, with target examples drawn from training by original attack family and with source-only calibration for strict no-target-calibration transfer.

## Evaluation protocol

- Hold source training and validation distinct from source honest calibration (`cal_B`), test and stress groups; validate group-ID integrity and source-code/data hash manifests.
- For zero-shot, use source data and source calibration only. For few-shot, use precisely 1,5,10,20,50,100% of each original target class's **training** sessions; never touch target test for model choice.
- Use both score-ranking AUROC/AUPRC and calibrated operating-point macro-F1, attack recall and honest false alarms at nominal 1% and 5% source-honest FAR.
- Report each original attack class separately, including its class-to-name provenance. Never equate a binary detector with successful multiclass attack identification.
- Use paired bootstrap with independent session groups and predetermined comparisons, correction for multiplicity, and independent dataset-generation seeds when available. Five parameter-initialization seeds on one fixed split do not measure population uncertainty.
- Audit compute costs, training wall time, memory, cache and detection latency, and report negative transfer including target FAR inflation.

## Results currently verified from the supplied run log

**Historical/current observational snapshot, not a new model claim:**

| Protocol | Best observed individual architecture / schema | Mean test macro-F1 | AUROC | Attack recall | Honest false-alarm rate |
|---|---|---:|---:|---:|---:|
| BB84 | Shared / specific | 0.3727 | 0.6356 | 0.2167 | 0.0000 |
| BKM07 | Shared-Private / specific | 0.9132 | 0.9603 | 0.9000 | 0.0400 |
| E91 | MoE / full | 0.5520 | 0.7424 | 0.4044 | 0.0000 |

Earlier feature studies report BB84 full-feature per-family recalls of 66.31% intercept-resend, 6.05% PNS, 8.59% blocking and 7.16% loss manipulation. The exact cohort, model mix and false-alarm settings differ from the latest benchmark. Those findings motivate family-stratified diagnostics but do not directly measure the new model.

**Pending:** source-versus-new fair matched results; physics-ablation tables; new pooling tests; source-honest residual anomaly tests; transfer results; independent-seed and noise-sweep results. Do not populate these with predictions or extrapolations.

## Potential novelty and strict boundary

A defensible contribution would be an *identifiability-aware study* that links empirical detectability limits, measured feature sufficiency, sparse-event pooling and cross-protocol adaptation. Building another TCN or combining physics features with a neural net is not itself sufficient novelty. The strongest eventual evidence would be a controlled improvement at matched false-alarm rates that survives independent channel/noise shifts, paired uncertainty and comparisons with simple statistical tests.

A security qualification is mandatory: an attack-detection classifier is neither a QKD security proof nor a replacement for authenticated classical communication, privacy amplification, reconciliation, or finite-key security analysis.

## References for scientific context

- Ma, Qi, Zhao, Lo, *Practical Decoy State for Quantum Key Distribution*, Physical Review A 72, 012326 (2005). https://doi.org/10.1103/PhysRevA.72.012326
- Liu et al., *Deep anomaly detection for active attacks on the receiver in QKD*, Optics Express (2025). https://doi.org/10.1364/OE.575434
- Ismail Fawaz et al., *InceptionTime: Finding AlexNet for Time Series Classification* (2020). https://doi.org/10.1007/s10618-020-00710-y
- Tan et al., *MultiRocket: multiple pooling operators and transformations for fast and effective time series classification* (2022). https://doi.org/10.1007/s10618-022-00844-1
