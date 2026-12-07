# Engineering design: cross-protocol QKD attack monitoring

**Design decision (2026-12-07):** implement and ablate a **lightweight causal multi-scale temporal encoder** with optional shared-private and MoE protocol-aware heads and an optional honest-class domain-adversarial loss. Do not introduce an enormous Transformer or a "quantum neural" architecture merely for novelty. All new source belongs in `qkd_cross_protocol/` and may use **only original simulated datasets** via the repository's `qkd_transfer.data.load_runs` and `qkd_transfer.features.features`.

## Evidence driving the choice

The original primary study (five fit seeds on shared sessions) gives BB84 top MLP AUROC .594, BKM07 Boosting .869, E91 RF .749. Joint MLP drops BB84 to .550 AUROC, and BKM07 LOPO MLP has 35.3% FAR despite .849 AUROC. Source-frozen BB84→BKM07 MLP has .866 AUROC but 100% honest false alarms. The historical target-honest calibration audit strongly reduces those false alarms; no threshold tuning fixes BB84's near-chance cross-protocol ranking.

The `full_features` within stage shows BKM07's physical native observables can be valuable: MLP on the `specific` features has AUROC .958, recall .867 and FAR .033. Such inputs do **not** exist in every QKD protocol, so requiring the same full feature tensor for a strict unseen-protocol detector is unphysical.

One promising compromise: portable shared features for transfer, optional protocol-specific models **only where valid/trained**, plus protocol-aware honest calibration. This is an engineering hypothesis, **not a novel technique or a demonstrated improvement**.

## Architecture alternatives and what to test

| Candidate | Train/serve behavior | Expected benefit (hypothesis) | Risk/decision criterion |
|---|---|---|---|
| Shared multi-scale TCN | portable `common` or `common_support` features → causal kernels of width 2/3/5, residual channels and masked pooling → one attack logit | online prefixes, bursts/drift and low latency without recurrent state | compare matched LSTM, QBER, Logistic, RF and Boosting; check memory and FAR |
| Domain-adversarial temporal | shared TCN embedding + gradient-reversal protocol discriminator, **honest-only by default** | reduce nuisance protocol classification | can suppress useful attack signal; set adversarial weight 0 as control; cannot force protocol *physics* to be identical |
| Shared-private | shared TCN + private protocol-conditioned feature branch, with learned fusion | preserve native information for within/joint while retaining a portable shared output | untrained target private branch **must not be invoked** in LOPO; explicitly report shared-only fallback |
| Protocol-aware MoE | shared general expert plus trained protocol-specific experts; explicit or learned routing | separate distinct detection mechanisms without N separate end-to-end networks | learned router may simply identify protocol (legitimate known-protocol routing but not evidence of invariance); test shared-only and protocol-specific-only |
| LoRA/adapters (optional) | freeze shared trained head/encoder and train a small low-rank update with target budget | reduce few-shot trainable parameters and checkpoint size | tiny original networks may not benefit; compare head-only and full fine-tuning with identical label budgets |

Causal temporal convolutions are plausible because the original arrays store chronological windows, but **50 windows of a completed session are not necessarily 50 streaming measurements available at a common wall-clock latency**. Keep the experiment scope simulator-specific.

## Proposed data and inference graph

```mermaid
flowchart TD
    A[Original BB84 BKM07 E91 sufficient-statistic arrays] --> B[Original source feature extractor]
    B --> C[Portable key error change and optional support]
    C --> D[Source-fitted normalizer]
    D --> E[Causal multiscale temporal encoder]
    E --> F[Shared attack representation]
    F --> G[Shared binary attack logit]
    F --> H[Optional honest domain adversary]
    F --> I[Optional trained protocol-specific expert or adapter]
    I --> J[Documented fusion or routing]
    G --> K[Original cal_A temperature scaling]
    J --> K
    K --> L[Original cal_B honest threshold]
    L --> M[Attack alarm plus support and provenance]
```

**Strict zero-shot and LOPO:** `B,C,D,E,F,G,K,L` only, all fitted using source protocol(s); target labels and honest calibration are prohibited in strict zero-shot. If a protocol-specific private expert was never trained for target, no random new expert is used. Feature masks and support are preserved. **Target-honest adaptation** is separately labeled and uses only disjoint target honest `cal_B` for a new alarm threshold; it is not zero-shot.

**Within/joint:** use known protocol ID to select a trained private branch and a compatible target-protocol calibration. An operational system knows its running QKD protocol; using the label for routing is not inherently cheating. Do not claim the trained embedding is protocol-invariant merely because a gate is installed.

## Losses to implement/ablate

Let `h` be a session embedding of original supported windows and `y in {0,1}` the original binary label.

- Main detector: weighted `BCEWithLogits(h, y)` with class balance computed **only on training sessions**.
- Optional domain adversary: `CE(D(GRL_lambda(h)), protocol_id)` on selected **honest training sessions** from *at least two available source protocols*. The gradient is reversed only with respect to the shared encoder; lambda=0 is the baseline control. If a single protocol trains, disable adversarial loss; do not feed target protocol observations in strict zero-shot.
- Shared-private: add an orthogonality penalty only as a *separately ablated optional hypothesis*. Start with coefficient zero; learned private features can improve within-domain fits without being domain-invariant.
- MoE: report router action proportions by protocol and class; compare explicit routing, learned routing, shared-only and private-only. Do not confuse routing that exploits known protocol ID with generalization to an unseen protocol.
- LoRA: low-rank additive update on a frozen linear layer, compare parameter count, adaptation labels, calibration exposure and performance versus matched head-only/full fine-tuning. Do not call the old LOPO study "LoRA".

**No added prediction/reconstruction/self-supervised loss by default.** The original AE and JEPA implementations are already comparators; adding another unvalidated loss increases the confounding search space.

## Validation matrix, immutable split contract

1. Within each of BB84/BKM07/E91 on *source data* and matched test/calibration groups.
2. Six strict zero-shot directions with original source-fitted normalizer and threshold; do not recompute on target.
3. Three LOPO targets; held-out protocol must not enter fit, early stopping, normalization or calibration.
4. Joint all-three and shared-only vs learned/explicit MoE vs private ablations, with target-specific honest calibration reported separately.
5. 0 / 5 / 20 / 100 / all **per original simulator class** few-shot budgets; match source, target and original scratch sets; record total training, validation, temperature and threshold labels.
6. Default ablations: shared only, single-scale, multi-scale, with/without support, GRL 0 / >0, private off/on, MoE explicit/learned, LoRA vs full head update.
7. At most three independent **fresh simulator dataset seeds** for pilot replication; five model optimization seeds on one old dataset are not independent environmental replications. Do not change physical generator revision under a result label.
8. Paired bootstrap **resamples complete test sessions**, with no re-tuning; nested hyperparameter selection/confirmatory split for model selection; correct multiple preselected hypotheses if claiming significance.
9. Report AUROC, average precision, achieved FAR, attack recall, F1, Brier, ECE, Brier by protocol, group support, inference CPU and CUDA latency, model count, train seconds, peak memory, and prefix versus number of available original windows.

**Stop/go:** do not launch large training until unit tests, shape/optimizer/serialized checkpoint checks and small *clearly labeled smoke* pass. Original `out_transfer_final/`, `out_full_20261113/` and `out_full_new/` must stay unchanged. Output is a new sibling directory with manifest snapshots/checksums.

## Streaming deployment decision

Proposed runtime `original observed windows → causal shared encoder → protocol-aware trained head (when available) → temperature + honest threshold → alarm and uncertainty/support metadata`. The prefix evaluator must use no future windows. Per-protocol thresholds can be calibrated with honest runs only where exchangeability is plausible. Under drift, an alarm threshold has no automatic 5% FAR guarantee. Require an optional *abstain / insufficient-support* decision rather than treating all invalid-window sequences as honest.

The operational benchmark is not "largest AUROC". Among models with adequately supported achieved FAR near 5%, choose the one with highest missed-attack reduction at acceptable CPU latency and a documented update path. A protocol-specific Logistic/Boosting or RF model remains a strong fallback if no shared method demonstrably wins.

## Closest architectural precedents (not claimed inventions)

- Ganin et al., **Domain-Adversarial Training of Neural Networks**, JMLR 2016. https://jmlr.csail.mit.edu/papers/v17/15-239.html
- Bousmalis et al., **Domain Separation Networks**, NeurIPS 2016. https://proceedings.neurips.cc/paper/2016/hash/45fbc6d3e05ebd93369ce542e8f2322d-Abstract.html
- Bai, Kolter & Koltun, **An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling**, 2018, arXiv:1803.01271. https://arxiv.org/abs/1803.01271
- Hu et al., **LoRA**, ICLR 2022. https://arxiv.org/abs/2106.09685
- Original QKD simulator and transfer runner are separately pinned in `docs/RESULTS_AUDIT.md`.

**Novelty status:** shared-private, DANN, TCN, MoE and LoRA are all established tools. Potential novelty is *controlled, protocol-aware, support-aware QKD transfer and its failure boundaries*, conditional on independent evidence; implementing four architectures alone is not a research contribution.
