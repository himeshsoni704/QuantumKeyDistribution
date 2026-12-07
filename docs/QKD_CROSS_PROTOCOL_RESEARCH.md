# Cross-Protocol QKD Attack Monitoring: Research Audit, Literature, Engineering Design
**Date:** 2026-12-07 · **Original base:** `codex/standalone-qkd-dl@d9dccf8` · **Audit ZIP:** `qkd_results_audit_20261207_181014.zip` (researcher-supplied workstation capture) · **Scope:** Synthetic BB84 / BKM07 / E91 monitoring; *not a QKD cryptographic security proof*.

> This document is a **completed source/result audit and pre-experiment research review**. It includes original numerical results from `docs/RESULTS_AUDIT.md`; proposed architectures are implemented separately and receive **no fabricated performance numbers**. Existing models and historical outputs are preserved unchanged.

## 1. Project overview and scientifically testable objective

Can a practical lightweight detector monitor supported temporal error/count statistics across BB84, BKM07 and E91 without catastrophically high honest false alarms when it changes protocol? The task is **binary honest versus simulated attack**; the original protocols have different native observables, attack classes and physical assumptions. Secondary questions: Can five per-class target examples help? Does protocol-aware routing improve deployed behavior? Can an online prefix score be computed without future windows?

## 2. Repository pipeline and exact data flow

```mermaid
flowchart LR
    A[Original protocol-specific simulator] --> B[Observed event and channel counts]
    B --> C[Original window_features num / den]
    C --> D[Saved data/protocol arrays and run metadata]
    D --> E[Session-level train val cal_A cal_B test / stress]
    E --> F[Source-fitted feature schema + normalizer]
    F --> G[QBER Logistic RF Boosting MLP LSTM AE JEPA]
    G --> H[Source cal_A temperature / cal_B honest threshold]
    H --> I[Original saved per-session predictions]
    I --> J[AUROC AP recall FAR F1 Brier ECE bootstrap]
```

Primary source files: [qkd_pipeline.py](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_pipeline.py), [data.py](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/data.py), [features.py](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/features.py), [models.py](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/models.py), [experiments.py](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/experiments.py), [evaluation.py](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/evaluation.py).

The study datasets are **synthetic**. Original `num` and `den` are arrays with run × window × feature shape, not independent windows. Observations are generated under protocol-dependent channel, detector and attack assumptions; they are *not physically interchangeable fibre channels*. Some attack labels may correlate with generator settings. Historical SIFT bookkeeping was corrected only after the committed BKM07 study.

## 3. Dataset, channels and attack descriptions

| Protocol | Original attack labels | Evidence and modelling notes |
|---|---|---|
| BB84 | honest, intercept-resend, PNS, blocking, loss manipulation | weak coherent pulses, basis sifting, decoy/key disagreement; simplified loss/detector and attacker models |
| BKM07 | honest, symmetric and asymmetric interception profiles | Bob measure-resend (SIFT) or reflection (CTRL); two-way noise model optional; historical bit fix |
| E91 | honest, intercept-resend, ancilla, extra depolarisation | Werner-state correlation and CHSH; E91 default optical loss/dark counts idealized |

Session-group partitions: train, val, cal_A, cal_B, test, optional stress. The original grouping check rejects one run ID crossing splits. The archive does not contain every source `arrays.npz` so a new physical-data audit cannot be claimed complete. Class/test composition in the **historical primary test**: BB84 150 sessions (30 honest / 120 attacked), BKM07 90 (30 / 60), E91 120 (30 / 90). Thus average precision has high attack-prevalence baselines. Original five fit seeds share the same test examples.

## 4. Existing experiment setup and 5. Full numerical results

See **[RESULTS_AUDIT.md](RESULTS_AUDIT.md)** for all six main model AUROC/SD, average precision, macro-F1, attack recall and FAR per protocol, all six zero-shot directions, LOPO, joint, small budgets, source-honest calibration and 3-dataset BKM07→E91 confirmation, plus a verified file-count and artifact manifest.

Original `run_full.sh` stages:

| Stage | Schema | Regimes | Results recovered |
|---|---|---|---|
| primary | common + standard | within, zero-shot, few-shot, LOPO, joint | 1,350 historical evaluation rows |
| qber | qber + raw | within, zero-shot, LOPO, joint | 75 |
| representations | common + raw/standard/honest; latent/combined | within, zero-shot, LOPO, honest-reference | 1,470 |
| full_features | full/specific + standard | within, joint | 480 |
| support | common_support + standard | within, zero-shot, LOPO | 300 |

**Independent audit:** 297 archived `full_features` predictions were re-evaluated with the original metric implementation; all eight checked metrics matched their stored JSON. Most primary checkpoint bytes were absent from the ZIP, although the later follow-up exported 3,675 evaluation rows from a complete saved-output review. See exact evidence restrictions in RESULTS_AUDIT.

## 6. Per-protocol leaderboard and 7. Zero-shot matrix

Five-seed original **primary** within AUROC leaders: **BB84 MLP .594 ± .003**, **BKM07 Boosting .869 ± .000**, **E91 RF .749 ± .010**. At their original thresholds BB84 MLP missed 82.5% of attacks, BKM07 Boosting detected 71.7% at 3.3% FAR, and E91 RF detected 35.1% at 7.3% FAR. A 5% *calibration setting* is not a guaranteed population FAR.

| Frozen source → target | Best AUROC ranker | AUROC | Recall | FAR |
|---|---|---:|---:|---:|
| BB84 → BKM07 | MLP | .866 | 1.000 | **1.000** |
| BB84 → E91 | MLP | .716 | .642 | .367 |
| BKM07 → BB84 | Boosting | .665 | .108 | .000 |
| BKM07 → E91 | Logistic | .716 | .333 | .000 |
| E91 → BB84 | AE-LSTM | .585 | .115 | .000 |
| E91 → BKM07 | MLP | .851 | .697 | .053 |

**Finding:** best ranker ≠ best alarm. Frozen threshold transfer often fails catastrophically; target-honest threshold adaptation has substantial practical effect but is a different evaluation regime.

## 8. Few-shot, 9. LOPO and 10. joint

Source head-only versus matched target scratch on the historical grid showed **negative mean macro-F1 gains in 67.4% of 144 exploratory source/target/model/budget/method group means**. This is a correlated descriptive fraction, not a multiple-testing-corrected finding. The later BKM07→E91 three-new-dataset confirmation reports JEPA +.0352 F1, AE-LSTM +.0263 and MLP +.0100 (all 3/3 positive dataset means), with substantial dataset uncertainty for AE and JEPA. Full target val/calibration exposure is additional to the nominal 5-per-class training budget.

LOPO best AUROC: held-out BB84 MLP .586; BKM07 MLP .849 **with FAR .353**; E91 RF .724. Joint best AUROC: BB84 MLP .550; BKM07 Boosting .865; E91 RF .738. A pooled universal head/threshold did **not** solve all three.

## 11. Existing architectures and baselines

- **QBER:** mean of available window error rates, not pooled weighted counts.
- **Logistic / RF / boosting:** original session summary features, fit with training-only preprocessing, then source calibration.
- **MLP:** small per-window linear/ReLU mapping and masked temporal mean.
- **LSTM:** same window mapping with unidirectional recurrent readout.
- **AE-LSTM:** honest masked reconstruction of windows, frozen shared encoder, downstream LSTM head.
- **JEPA-LSTM:** honest teacher/student masked latent prediction with causal GRU predictor, EMA teacher and variance term, frozen encoder at classifier fit; **JEPA-inspired**, not a full image/video JEPA implementation.
- **Pooled CTRL / key-and-count:** later original BKM07 physics-monitor studies, separate models with their historical thresholds; not silently modified or pooled with old transfer rows.
- **LoRA:** absent from the old original Python source. **LOPO is not LoRA**. New LoRA is optional research, not a historical baseline.

## 12. Literature review: closest QKD and quantum monitoring work

These sources are independently identified, with their domain/setting noted so that a synthetic BB84 paper is not mislabeled as cross-protocol hardware evidence.

| Year, authors, paper and source | Problem/system | Model/measurements and main finding | Cross-protocol transfer and limitation | Relevance |
|---|---|---|---|---|
| 2007 Boyer, Kenigsberg & Mor, [Quantum Key Distribution with Classical Bob](https://doi.org/10.1103/PhysRevLett.99.140501), *PRL* | BKM07 theoretical protocol | Bob SIFT/CTRL; eavesdropping robustness in ideal theoretical model | No ML/transfer detector; not the simplified repository simulator | Correct protocol semantics |
| 2009 Boyer et al., [Semiquantum key distribution](https://doi.org/10.1103/PhysRevA.79.032341), *Physical Review A* | SQKD security proofs | theoretical robustness under its assumptions | No model deployment or cross-protocol ML | Avoid conflating CTRL errors with security certificate |
| 2023 Ding et al., [Machine-learning-based detection for quantum hacking attacks on CV-QKD systems](https://doi.org/10.1103/PhysRevA.107.062422), *Physical Review A* | quantum hacking in CV-QKD | density clustering plus SVM-style supervised classification of monitored CV observables | CV-QKD physical features are **not** BB84/BKM07/E91 common observables; no demonstrated three-protocol transfer | Closely related QKD ML monitoring |
| 2023 Duranoglu Tunc, Wang, Bassoli & Fitzek, [Machine Learning Based Attack Detection for Quantum Key Distribution](https://fis.tu-dresden.de/portal/en/publications/machine-learning-based-attack-detection-for-quantum-key-distribution%2855b5e24c-aaa2-4850-9891-95a2e66326d0%29.html), *IEEE WF-IoT* | simulated QKD IoT attack presence | learning-based binary absence/presence monitoring | No verified BB84/BKM07/E91 transfer study from the available abstract | Earlier application of ML, so ML itself is not novel |
| 2025 Liu, Huang, Su, Peng & Huang, [Deep anomaly detection for active attacks on the receiver in QKD](https://doi.org/10.1364/OE.575434), *Optics Express* | receiver side-channel active attacks | honest/one-class deep anomaly detection to accommodate unknown active attacks | Different physical attack surface; no proof its model transfers to BKM07/E91 | Strong one-class benchmark motivation |
| 2026 Fiorini, Garroppo & Pagano, [Threshold-based eavesdropper detection for partial intercept-resend in noisy BB84](https://doi.org/10.1016/j.comnet.2026.112058), *Computer Networks* | partial interception under honest noise | physical/statistical QBER interception-density thresholds | BB84-specific; no shared three-protocol DL | Powerful non-neural physical baseline |
| 2026 Isha, Singh, Kumar, Pal, Hambarde & Shukla, [Beyond the QBER Threshold](https://arxiv.org/abs/2608.04047), preprint | multi-attack BB84 detection | 63 temporal/physics features, RF/XGBoost/SVM, simulated noisy channels, SHAP; reported XGBoost macro-F1 .8803 | BB84 only; fixed simulation and no independently verified cross-protocol transfer | Closest *temporal feature ML* novelty competition |
| 2026 Lejeune & Damanet, [Deep-learning-based continuous attacks on QKD protocols](https://arxiv.org/abs/2408.12571), preprint revised 2025 | learned eavesdropper behavior in BB84 | adaptive learned attacker, not merely defender | different adversary objective; no matching deployment comparison | Need adversarial rather than stationary attack shift |
| 2026 authors as listed in [No Convergence in Learned Eavesdropping-Detection Dynamics](https://arxiv.org/abs/2611.16372), preprint | adaptive learner detector vs adaptive evader in BB84 | dynamic co-adaptation can remain unstable | independent BB84 research; not peer-reviewed confirmation of these three protocols | Highlights adversarial robustness limitation |

**Novelty boundary:** source searches did **not establish** a directly comparable, experimentally verified shared-private/T­CN detector across all three exact BB84+BKM07+E91 implementations under strict zero-shot/few-shot/LOPO with controlled FAR. This is a *research hypothesis*, not proof of an empty literature gap. Mere use of deep learning, SHAP, temporal QBER, AE, GAN or JEPA is already represented in existing work.

## 13. Non-quantum security / domain adaptation literature

| Study | Actual contribution and dataset | Relevance and caveat |
|---|---|---|
| Ganin et al. (2016), [Domain-Adversarial Training of Neural Networks](https://jmlr.csail.mit.edu/papers/v17/15-239.html), *JMLR 17(59)* | gradient reversal learns domain-invariant features using source labels and unlabeled target domain | An **unlabeled target** adaptation method is not strict source-only zero shot; domain invariance can erase real protocol-dependent attack signals |
| Bousmalis et al. (2016), [Domain Separation Networks](https://proceedings.neurips.cc/paper/2016/hash/45fbc6d3e05ebd93369ce542e8f2322d-Abstract.html), *NeurIPS* | shared-private representations for domain adaptation, with reconstruction | motivates shared/private features but not a novel architecture itself |
| Bai, Kolter & Koltun (2018), [An Empirical Evaluation of Generic Convolutional and Recurrent Networks](https://arxiv.org/abs/1803.01271), arXiv technical report | TCN versus recurrent sequence modeling on generic tasks | efficient bounded receptive fields; QKD window count and causal availability still need validation |
| Khosla et al. (2020), [Supervised Contrastive Learning](https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html), *NeurIPS* | similarity-based supervised embeddings | attack-positive pairs may differ physically; naive positive-pair matching across protocols can be scientifically wrong |
| Sagawa et al. (2020), [Distributionally Robust Neural Networks for Group Shifts](https://mlanthology.org/iclr/2020/sagawa2020iclr-distributionally/), *ICLR* | improves worst-group accuracy under explicit group definition/regularization | group FAR per protocol and nuisance condition are more useful than pooled accuracy |
| Hu et al. (2022), [LoRA](https://arxiv.org/abs/2106.09685), *ICLR* | train low-rank updates to frozen large networks | worthwhile as an ablation, but small QKD networks may have no meaningful parameter advantage |
| [Network intrusion detection based on the temporal convolutional model](https://doi.org/10.1016/j.cose.2023.103465), *Computers & Security*, 2023 | temporal convolutions for network IDS | task shares drift and temporal signatures but packet semantics are not quantum error statistics |
| [Cross-Dataset Temporal and Semantic Generalization of Intrusion Detection Models](https://www.mdpi.com/1999-5903/18/4/194), *Future Internet*, 2026 | cross-dataset drift and fixed-model transfer in network intrusion | leakage, calibration and domain shift lessons; no direct quantum physics validity |

The non-QKD work argues for shared-private encoders, controlled DANN and lightweight causal TCN as *candidate experiments*, not guaranteed improvements. Avoid importing packet-level supervision, attack ontology or network topology features that the original QKD simulator does not produce.

## 14. Optical/fibre communications and physical-layer monitoring

| Source | Actual monitoring domain | Transferable issue | Fundamental QKD difference |
|---|---|---|---|
| Musumeci et al. (2019), [An Overview on Application of Machine Learning Techniques in Optical Networks](https://doi.org/10.1109/COMST.2018.2880039), *IEEE Communications Surveys & Tutorials* | optical network health, QoT and fault management | noisy performance traces, distribution shift and equipment monitoring | classical optical QoT does not prove quantum secret-key security |
| Musumeci et al. (2019), [A Tutorial on Machine Learning for Failure Management in Optical Networks](https://doi.org/10.1109/JLT.2019.2922586), *JLT* | soft/hard failure monitoring, fault localization | finite evidence, intermittent faults, online monitoring | alert thresholds and trusted detectors differ |
| [ML Techniques for Optical Performance Monitoring and Modulation Format Identification](https://doi.org/10.1109/COMST.2020.3018494), *IEEE ComST*, 2020 | classical optical performance and signal format classification | optical-power drift, spectral distortion, phase/polarization instability | classical launch power is not necessarily a public key-error observation |
| [A review of machine learning-based failure management in optical networks](https://doi.org/10.1007/s11432-022-3557-9), *Science China Information Sciences*, 2022 | optical failure detection/prediction across monitoring sources | domain-specific noise vs attack-like disturbance | E91 entanglement monitoring not identical to fibre BB84/BKM07 |
| Fiorini et al. (2026), [Noisy BB84 physical thresholds](https://doi.org/10.1016/j.comnet.2026.112058) | partial intercept-resend on noisy fibre BB84 | grounded physics-aware threshold baselines | cannot replace multi-protocol measured data |

**Essential separation:** BB84 and BKM07 can travel in fibre; E91 is an entanglement-based protocol and needs setting-resolved correlations and coincidence/detection modeling. It is wrong to assign an identical fibre attenuation/noise input vector to all three without a physically supported measurement definition.

## 15. Research gap and 16. Four priorities

**P1 — Protocol-aware calibrated temporal monitoring:** Can a *portable, compact, causal* encoder with honest-only target thresholds outperform existing shared MLP/Logistic/AE/JEPA and a fixed pooled source threshold at matched achieved false alarms? **Priority 1**: deployable, modest complexity, falsifiable and a necessary comparator even if results are negative.

**P2 — Shared-private measurement decomposition:** Does retaining a known-protocol private branch for BKM07 CTRL and E91 correlations improve within/joint sensitivity without degrading the shared common-feature transfer detector? Test explicit private on/off and unseen-target shared-only fallback. Adaptation of Domain Separation Networks, **not novel solely by architecture**.

**P3 — Honest-only domain-adversarial invariant learning:** Train protocol discriminator *only where >1 source protocol actually exists*, default on honest sessions; ablate gradient strength and no-adversary. A model might become less discriminative if real attack physics is protocol-specific.

**P4 — Protocol-aware MoE and low-rank adaptation:** Compare explicit trained routing vs learned routing, shared-only and expert-only, with few-shot full/head-only/LoRA. Routing that knows the deployed protocol is useful engineering but not domain invariance.

## 17. Design diagrams and 18. Implementation

See **[ARCHITECTURE_DESIGN.md](ARCHITECTURE_DESIGN.md)** for the signal path, source-only/target-honest boundary and architecture/loss controls. New implementations belong in a separate `qkd_cross_protocol/` directory and must use the original `qkd_transfer.data.load_runs`, `features.features`, and `qkd_transfer.evaluation.metrics` without modifying historical models or outputs.

## 19. Ablation and 20. Baseline comparison status

**Historical baselines:** real and evaluated, above. **New architecture numerical ablation results:** **not yet available** without source-compatible original `arrays.npz` and a completed clean run. Do not copy smoke fixture losses into this table. Primary comparison should be per-protocol AUROC **and** achieved FAR/recall with paired run-group uncertainty; include model size, training time, inference cost and all failures.

## 21. Engineering deployment assessment

- Protocol ID known? In real infrastructure, yes; use it for a trained private branch or per-protocol calibration, but retain a **strict shared-only fallback** when the protocol is not trained.
- Genuine streaming? Only if the feature collector emits valid chronological prefixes. Original data store 50 windows over an entire session; **measured wall-clock latency and early-onset performance are not yet proven**.
- Unseen protocols? The common schema may transfer; native full features and private expert do not generalize automatically. Do not initialize a random expert and claim zero-shot.
- Zero/5/20/100 labeled target sessions? Source-only, target-honest threshold and few-shot supervised adaptation are **separate** regimes. Training budget is per original class; original validation/calibration may consume more labels.
- Honest drift/unseen attacks? Confidence in a fixed 5% FAR **does not survive distribution shift automatically**; evaluate changes of nonadversarial noise and attack types separately; allow abstention for insufficient support.
- Latency/size? Must be measured on CPU/GPU using trained checkpoints. Prefer lightweight causal TCN and strong Logistic/Boosting/RF fallbacks until validated.
- Physics and security? Detection is a *monitoring adjunct*, never a replacement for authentication, information reconciliation, privacy amplification or composable finite-key proof.

## 22. Limitations and 23. Future confirmation

Version mismatch for old BKM07, incomplete original raw arrays in the audit ZIP, related fit seeds, possible generator feature shortcuts, different attack ontologies, absent hardware measurements, weak calibration sizes (30 honest per test protocol), and potential test-set model selection all limit publication claims. Next: source-compatible stored-data reproduction, a fresh corrected-physics independent dataset, frozen primary error/CTRL comparisons, paired resampling, realistic channel drifts and sufficiently large honest evaluation populations.

## 24. References

Primary URLs and publication venues are included in the literature tables above; citations to original simulator and experimental code are in Sections 2 and RESULTS_AUDIT. Where only arXiv evidence was found, the venue is explicitly labeled *preprint*. These sources establish precedent for the component techniques and motivate the scientific question; they do not establish publication novelty or validate this repository's synthetic experimental outcomes.
