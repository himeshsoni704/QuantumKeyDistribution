# Focused literature and novelty assessment

Verified on 9 December 2026 using primary paper pages and author/institutional
records. This is a focused review, not an exhaustive systematic review.
“Not established here” means the inspected material does not establish the
claim; it does not assert that nobody has studied it. No reported accuracy
from another dataset is compared numerically as if it were our benchmark.

| Paper / link | Domain and verified method | Connection and limitation |
|---|---|---|
| Ma, Qi, Zhao & Lo (2005), *Practical Decoy State for QKD*, PRA 72, 012326, [DOI](https://doi.org/10.1103/PhysRevA.72.012326) | Signal/weak/vacuum decoy theory and finite statistical considerations | Basis for gain/yield equations. Does not validate our phenomenological drift or an ML detector. |
| Boyer, Kenigsberg & Mor (2007), *QKD with Classical Bob*, PRL 99, 140501, [paper](https://arxiv.org/abs/quant-ph/0703107) | Semi-quantum protocol and robustness argument | Basis for CTRL/SIFT mechanics. Robustness does not supply a fixed finite-sample ML detection rate. |
| Maragkopoulos, Mandilara, Nikas & Syvridis (2024), *Real-Time Diagnostics on a QKD Link via QBER Time-Series Analysis*, Entropy 26, 922, [DOI](https://doi.org/10.3390/e26110922) | Supervised diagnosis of link impairments; experimental-data demonstration | Temporal QBER diagnosis already exists. It is not automatically eavesdropping identification or our six-direction protocol-transfer study. |
| Liu, Huang, Su, Peng & Huang (2025), *Deep Anomaly Detection for Active Attacks on the Receiver in QKD*, Optics Express 33, 47137–47150, [preprint](https://arxiv.org/abs/2508.12749), [DOI](https://doi.org/10.1364/OE.575434) | Honest operational-state training; one-class receiver-attack anomaly detection | Strong precedent for honest-only monitoring. Their reported receiver experiment and >99% AUC do not predict performance on our weak-loss/depolarization synthetic attacks. Detailed hardware features must be checked before attempting reproduction. |
| Jin, Jiang, Guo, Hu & Huang (2024), *Attack detection scheme for continuous variable QKD based on a graph neural network*, JOSAB 41, 1355–1363, [DOI](https://doi.org/10.1364/JOSAB.524779) | Graph construction and GNN attack detection in CV-QKD | Representation design matters. CV quadrature measurements are not the discrete-variable counts/correlations here. Abstract-level verification; not a reproduced experiment. |
| Decker et al. (2025), *QKD as a quantum machine learning task*, npj Quantum Information 11, 140, [DOI](https://doi.org/10.1038/s41534-025-01088-9) | Learns individual attacks on ideal BB84 circuits | Attack optimization is different from monitoring and cross-protocol transfer. Does not justify calling an ordinary encoder quantum or semantic. |
| Fiorini, Garroppo & Pagano (2026), *Threshold-based eavesdropper detection for partial intercept-resend attack in noisy BB84*, Computer Networks 277, 112058, [DOI](https://doi.org/10.1016/j.comnet.2026.112058) | Noise-aware partial-IR/QBER threshold analysis | Directly relevant to finite-sample detection. Bibliographic/abstract verification; full publisher text was inaccessible in this review. Do not claim its precise test settings or reproduce unsupported metrics. |
| Furdek, Natalino, Lipp, Hock, Di Giglio & Schiano (2020), *Machine Learning for Optical Network Security Monitoring: A Practical Perspective*, JLT 38, 2860–2871, [DOI](https://doi.org/10.1109/JLT.2020.2987032) | Experimental optical attack monitoring, supervised/semi-/unsupervised modules, window-based alarm handling | Transferable engineering ideas: telemetry, false alarms, windowed decisions. Classical optical power monitoring is not a QKD security proof. |
| Ganin et al. (2016), *Domain-Adversarial Training of Neural Networks*, JMLR 17(59), [paper](https://jmlr.org/papers/v17/15-239.html) | Source labels plus unlabeled target observations; gradient reversal | Methodological precedent. Using target data is domain adaptation, not strict source-only zero-shot. Our LOPO variant aligns source protocols only. |
| Dempster, Schmidt & Webb (2021), *MiniRocket*, [paper](https://arxiv.org/abs/2012.08791) | Fast convolutional feature transform and linear classifier | Important efficient sequence baseline; no QKD or protocol-security guarantee. |
| Tan, Dempster, Bergmeir & Webb (2022), *MultiRocket*, [paper](https://arxiv.org/abs/2102.00457) | Raw/differenced time series and multiple pooling operators | Strong reason not to claim multi-pooling itself as novel. |
| Ismail Fawaz et al. (2020), *InceptionTime*, Data Mining and Knowledge Discovery, [DOI](https://doi.org/10.1007/s10618-020-00710-y) | Ensemble of inception-based temporal CNNs | Our compact inception block is not this full ensemble; exact reproduction remains separate work. |
| Wu et al. (2023), *TimesNet*, [paper](https://arxiv.org/abs/2210.02186) | Period-dependent 1D-to-2D transformations and inception processing | Useful periodicity hypothesis. Short, nonperiodic attack bursts may not benefit. Compact implementation is not paper-level reproduction. |
| Nie, Nguyen, Sinthong & Kalagnanam (2023), *A Time Series is Worth 64 Words* / PatchTST, [paper](https://arxiv.org/abs/2211.14730) | Channel-independent patch Transformer for forecasting and representation transfer | Patching is established. QKD classification adaptation needs its own evidence; forecasting results are not our detection baseline. |

## Research directions justified by the present evidence

1. **Observability before capacity.** Compare known-noise analytical references,
   learned honest references and oracle diagnostic controls. Explain failures
   using matched attack/noise distributions. Contribution would be validated
   protocol/attack-specific identifiability results, not merely a new network.
2. **Short-duration disturbance at controlled false alarms.** Hold an encoder
   fixed while comparing pooling and honest prediction residuals. A gain must
   survive ordinary honest bursts, held-out conditions and independent data
   replications. Local attention alone is not novel.
3. **Calibration versus representation transfer.** Compare frozen thresholds,
   independent target-honest thresholds and labelled adaptation on identical
   predictions/test groups. Demonstrate which improvement arises from boundary
   relocation and which from better ranking. Historical results motivate this.
4. **Protocol-aware shared/private monitoring.** Test whether retaining genuine
   protocol observables helps joint deployment while a common branch transfers.
   Negative transfer and private-only failure on unseen protocols are part of
   the result. MoE, DANN and adapters are established methods, not novelty claims.

The likely paper contribution is an experimentally supported account of what
can transfer, at what label/reference cost and at what false-alarm rate, with
explicit non-identifiable cases. Neither novelty nor a practical universal
winner is established yet. A broader full-text review of cross-domain intrusion
and physical-layer monitoring is still needed before claiming priority.
