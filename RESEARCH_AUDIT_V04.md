# Protocol-specific, physics-informed QKD monitoring: verified v0.4 research audit

**Revision:** 9 December 2026. **Status:** independently seeded new **synthetic** measurement pilot completed locally; historical workstation 40-stage matrix cannot be inspected or resumed from this environment. No claim of experimental attack-detection superiority is made. Version v0.4 is a *new, additive, partially corrected measurement simulator*, not a validation of the full original QKD optical protocol implementations or finite-key security.

## 1. Scope and study populations

- Existing historical 8,400-session dataset and `out_full_new`: unchanged and not available inside this runtime. Historical results from user-provided reports cannot be directly compared with v0.4.
- v0.3 controlled BKM07/BB84/E91 physics tests: retained and not silently relabelled as deployment performance.
- **v0.4 primary new synthetic pilot:** 3 independent generation seeds, 120 matched channel-condition pairs/seed/protocol (honest + attacked), **720 sessions/protocol, 2,160 total**, 20 fixed emission-opportunity windows/session and 700 emissions/window. Three distinct attack families per BKM07 and E91, four for BB84. Each matched honest/attacked pair stays in a single train/validation/calibration/test/stress split. New `.npz` stores `numerators`, `denominators`, and `window_start`; separate `PRIVATE_ORACLE_NOT_INPUT/metadata.jsonl` stores hidden attack strength, channel parameters and timing. The simulator has NOT been cross-calibrated with real device counts.
- Independent honest reference: a **second implementation** uses explicitly sampled photon counts and clicks for BB84, individual two-leg bit flips for BKM07, and directly sampled singlet correlators for E91. Five seeds, 120,000 trials each. This is independent **analytical/numerical validation**, not a distinct attack-labelled optical simulator or public experimental validation.

### Simulator fidelity and limitations

**BB84**: Poisson weak coherent pulses, separate public intensity labels, finite detection/error numerator/denominator counts, fibre loss, detector efficiency, background yield, error misalignment and short-window drift. Restricted PNS suppresses one-photon yields while boosting multiphoton forwarding to match signal gain. This attack is deliberately NOT an optimal full PNS security scenario, and no side-channel hardware flaw is modeled. Source-phase randomisation and decoy intensity calibration are assumptions, not experimentally verified. Photons are hidden simulator variables, not ML inputs.

**BKM07**: separate forward/return optical attenuation, Bob SIFT measure/reprepare detection and CTRL reflection, distinct detector factors, simple dark/background clicks, CTRL X/Z test counts, correlated SIFT disclosed joint error outcomes (`00`, `10`, `01`, `11`). For revealed test rounds, use **one multinomial likelihood** rather than three independent binomial likelihoods for forward, return and round-trip errors, because all derive from the same outcomes. Quantum CTRL coherence is represented by a *simplified* error channel: no complete CPTP two-way process, full detector optical model, or finite-key security proof.

**E91**: genuine two-qubit Werner density matrix with explicit CPTP phase-flip/dephasing/depolarising maps, two unequal optical arms, detector efficiencies, per-setting singles, coincidences, accidental/coincidence-sideband counters, a small Bob-side analyser rotation, and four Born-rule outcomes per each of four Bell settings plus a key Z/Z setting. Settings and counts are observed; true Werner visibility, attack probability and physical channel parameters are *audit-only*. This is not a full experimental timing/detector or device-independent security simulator, and the simple accidental-coincidence mechanism requires empirical calibration.

**Correction:** During pilot inspection, the first version's intensity/setting schedules were incorrectly sampled with separate binomials. This was fixed to **one multinomial allocation per fixed window** before regenerating the final results. Protocol-specific link-distance ranges were also corrected: BKM07 short round trips, BB84 longer one-way links, and E91 two independent optical arms. All pilot numbers below derive from this corrected regeneration only.

## 2. Mathematically specified measurement likelihoods (code implemented and unit-tested)

All heads are trained as **honest-reference auxiliary forecasting tasks**. Model inputs are observed rates/masks (and publicly known settings), and time `t` physical predictions are conditioned on observed windows `<=t-1`; the current time point is excluded from input to its own forecast. Attack labels are training targets but never inference measurements.

### BB84 — coherent-pulse binomial gain and error likelihood

For public intensity `mu ∈ {0,0.12,0.5}`, with predicted *honest* total transmission `η`, background yield `Y0`, and misalignment `e_d`:

`Q_mu = 1-(1-Y0) exp(-η μ)`; `e_mu ≈ [0.5 Y0 + e_d(1-exp(-η μ))]/Q_mu`.

Observed emissions `N_mu`, detections `D_mu`, and errors `E_mu` follow the **assumed** conditional model:

`D_mu ~ Binomial(N_mu,Q_mu)` and `E_mu | D_mu ~ Binomial(D_mu,e_mu)`.

`L_BB84 = -Σ_mu [D_mu log Q_mu +(N_mu-D_mu)log(1-Q_mu)+E_mu log e_mu+(D_mu-E_mu)log(1-e_mu)]`.

The NLL is normalized by observed emission opportunities, numerically stabilized with probability clipping, and optimized from *honest training sessions only*. Its simple error model is a GYS/decoy-inspired approximation, not an exact optical detector model. No oracle `η,Y0,e_d` is supplied to the network.

### BKM07 — joint correlated test-outcome likelihood

With independently forecast honest *classical bit-flip* probabilities `p_f, p_r`, the **joint** probability vector for disclosed paired SIFT test errors `(f,r)` is

`[(1-p_f)(1-p_r), p_f(1-p_r), (1-p_f)p_r, p_f p_r]`.

For observed joint counts `n_00,n_10,n_01,n_11`, `L_BKM = -Σ_i n_i log p_i`.

The aggregate round-trip error `q_round=p_f+p_r-2p_fp_r` is derived from this same joint distribution. It is **not** treated as an independent measured sample. It remains a simplified BSC identity; CTRL quantum-state disturbance and potentially correlated physical noise require more sophisticated likelihoods and calibration.

### E91 — physically admissible density matrix and joint Born likelihood

For each time window, the conditional honest state head produces complex `A` and `rho = A A† / Tr(A A†)`. This enforces Hermiticity, positive semidefiniteness, and unit trace by construction. For setting-pair `xy` and outcomes `ab`,

`p_ab|xy=Tr[rho (M_a^x ⊗ M_b^y)]`.

With measured setting-specific outcome counts `n_ab|xy`, `L_E91=-Σ_xyab n_ab|xy log p_ab|xy`, normalized by observed coincidence support. Per-setting singles/candidate accidentals are recorded but **not yet included** in this outcome-likelihood head; do not interpret the current loss as a joint loss-and-detector likelihood. A Werner-state `QBER-CHSH` residual is an optional *diagnostic*, not a rule that labels a low CHSH value malicious.

For Werner-state visibility `V`, `rho_W(V) = V|Psi−><Psi−|+(1-V)I/4`. Isotropic depolarisation with strength `p` yields `rho_W((1-p)V)`; an honestly lower visibility `V'=(1-p)V` yields exactly the same density matrix. Thus no accessible POVM or deep architecture can identify the *cause* if no auxiliary information exists. Under equal priors the optimal Bayes error is `R*=(1-TV(P_honest,P_attack))/2`.

### Joint neural training

The classifier uses a shared GRU encoder. The honest reference learns the above physical distributions using its *same shared encoder* and a causal one-step shift: `L = BCE(y,logit)+λ L_honest_physics`. This coupling was specifically gradient-tested. The output probability should be calibrated on an independent honest calibration split; no finite-key security guarantee is implied.

## 3. Independent numerical physics checks — 5 seeds, honest only

| Protocol | Observable | Mean absolute deviation from theoretical expectation |
|---|---|---:|
| BB84 | Detection probability (signal) | 0.000378 |
| BB84 | Signal QBER | 0.002200 |
| BKM07 | Forward test error | 0.000340 |
| BKM07 | Return test error | 0.000392 |
| BKM07 | Round-trip XOR error | 0.000278 |
| E91 | Signed CHSH | 0.007850 |
| E91 | Key-basis QBER | 0.000368 |

These are expected-scale finite-shot deviations and **numerical sanity checks**, not model attack-detection results. Full independent attacks, raw optical pulse timing and experimental validation remain uncompleted.

## 4. Corrected synthetic pilot: feature and architecture comparisons

Three generator seeds (0,1,2), each 120 matched honest/attack pairs/protocol. At each seed the **test split has only 11 honest and 11 attack sessions**. No reliable 1%/5% FAR certification can be made from these sample sizes. In particular, nominal 1% and 5% calibration often have the same quantile given only nine honest `cal_B` sessions per seed. Test AUROC measures ranking; reported thresholds are honest-calibrated but highly variable. Model selection must use validation in a larger run, not the maxima below.

| Protocol | Matched baseline family | QBER-focused AUROC | Full measured-counter AUROC | Difference |
|---|---|---:|---:|---:|
| BB84 | Random forest | 0.551 | 0.672 | +0.121 |
| BKM07 | SVM | 0.893 | 0.882 | −0.011 |
| E91 | Random forest | 0.590 | 0.882 | +0.292 |

These are uncorrected descriptive mean point differences with **no confidence intervals**, derived from three dataset seeds. They do not demonstrate statistically significant gains and **cannot be compared directly to legacy 8,400-session data**.

Single-seed, five-epoch GRU auxiliary-loss pilot: BB84 0.628 AUROC with or without the loss; BKM07 0.917 no-loss versus 0.934 with loss; E91 0.463 with/without loss. These are tiny, exploratory comparisons with no evidence of superiority. The E91 GRU performs *worse* than the classical random forest on this pilot, and this negative observation is preserved.

Validation-set exploratory SHAP (seed 0, a small shallow RF): top attributed channels were `mean_rate:err_signal` in BB84, `max_rate:ctrl_x_err` in BKM07 and `mean_rate:out_a1b0_pp` in E91. Correlated measurement counts make SHAP attribution unstable; no causal explanation is claimed.

## 5. Verified literature and relevance

| Work / publication status | Architecture, observable model or contribution | What transfers and what does not | Link |
|---|---|---|---|
| Ma, Qi, Zhao & Lo, **Practical Decoy State for Quantum Key Distribution** (Physical Review A 72, 012326; 2005) | Intensity-conditioned gains, error yields and finite statistics | Supports BB84 signal/decoy count modeling, not a ready-made PNS classifier | https://doi.org/10.1103/PhysRevA.72.012326 |
| Boyer, Kenigsberg & Mor, **Quantum Key Distribution with Classical Bob** (Physical Review Letters 99, 140501; 2007) | SIFT/CTRL semiquantum structure and robustness arguments | Supports different operation-conditioned monitoring; does not validate a simple independent-bit-flip simulator | https://doi.org/10.1103/PhysRevLett.99.140501 |
| Ekert, **Quantum Cryptography Based on Bell's Theorem** (Physical Review Letters 67, 661; 1991) | Entanglement correlations in QKD | Supports distinct E91 statistics; low CHSH does not identify attacker | https://doi.org/10.1103/PhysRevLett.67.661 |
| Ding et al., **Machine-learning-based detection for quantum hacking attacks on continuous-variable QKD systems** (Physical Review A 107, 062422; 2023) | DBSCAN filtering + multiclass SVM on attack-related features | Demonstrates practical feature-first defense strategy; **CVQKD not directly comparable** with DV BB84/BKM07/E91 | https://doi.org/10.1103/PhysRevA.107.062422 |
| **Adaptive quantum state tomography with neural networks** (npj Quantum Information; 2021, peer reviewed) | Physical quantum-state inference with likelihoods and POVMs | Supports density-matrix likelihood structure, not QKD attack accuracy | https://www.nature.com/articles/s41534-021-00436-9 |
| **Efficient quantum state tomography with convolutional neural networks** (npj Quantum Information; 2022, peer reviewed) | CNN quantum probability modeling vs maximum-likelihood estimation | Supports measuring Born probabilities instead of raw feature classification; not an E91 defense benchmark | https://www.nature.com/articles/s41534-022-00621-4 |
| **A device-independent quantum key distribution system for distant users** (Nature 607, 687–691; 2022) | Experimental Bell correlation and QBER with uncertainty | Demonstrates why per-setting correlation counts and uncertainty matter. Device-independent protocol is not identical to this E91 toy simulation | https://www.nature.com/articles/s41586-022-04891-y |
| Ismail Fawaz et al., **InceptionTime** (Data Mining & Knowledge Discovery; 2020) | Multi-scale 1D convolution time-series classifier | Generic strong comparator only when 50-window structure contains temporal signal | https://doi.org/10.1007/s10618-020-00710-y |
| Dempster et al., **MiniRocket** (KDD; 2021) | Efficient convolutional time-series features | Cheap credible sequence baseline; not a physics model | https://doi.org/10.1145/3447548.3467231 |
| Tan et al., **MultiRocket** (Data Mining and Knowledge Discovery; 2022) | Multiple pooling operators and transforms | Appropriate pooling comparator; no guaranteed advantage for QKD | https://doi.org/10.1007/s10618-022-00844-1 |
| **TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis** (ICLR; 2023) | Period/multi-scale encoding for time-series tasks | May be overpowered for 20–50 short windows; no original official benchmark run here | https://mlanthology.org/iclr/2023/wu2023iclr-timesnet/ |
| Nie et al., **A Time Series Is Worth 64 Words: Long-Term Forecasting with Transformers** (ICLR; 2023) | PatchTST; patching, channel-independence | Forecasting inductive bias not automatically beneficial for attack detection; no original official benchmark run here | https://mlanthology.org/iclr/2023/nie2023iclr-time/ |
| **Training strategies for deep learning gravitational-wave searches** (Physical Review D 105, 043002; 2022) | Low-SNR classification versus matched-filter baselines | Important methodological analogy for false-alarm-constrained detection; not transferable performance | https://doi.org/10.1103/PhysRevD.105.043002 |

### External experimental datasets: identified, not locally validated

1. **Replication data for fast quantum key distribution** (Zenodo 14947231, DOI `10.34810/data190`): experimental photon counts, with 0.1-second measurement windows. Potential direct count distribution checks, not an attack-labelled E91/BKM07 benchmark. https://zenodo.org/records/14947231
2. **QKD Network Characterisation and Coexistence** (Zenodo 21792844, released 2026): experimental CSV QBER, SKR, attenuation and network conditions. Local internet download was unavailable; an MD5-checked adapter is supplied (`qkd_research.public_validation_v4`). This cohort cannot validate E91 Bell correlations or classify Eve, because it does not provide those outcome counts. https://zenodo.org/records/21792844
3. **Experimental QKD certified by Bell's theorem** (Nature 607, 682–686, 2022): experimental context, not a verified downloadable attack-labelled training dataset. https://www.nature.com/articles/s41586-022-04941-5

## 6. Current evidence and blockers

**Verified locally**: versioned synthetic count generator, 2,160 generated pilot sessions, pair-independent splits, private oracle segregation, count/denominator validation, independent analytic event-sampling validation, classical ML benchmark and exploratory SHAP on validation splits, six small single-seed GRU physics/no-physics comparisons, differentiability and gradient routing tests.

**Not verified/completed**: fetching and benchmarking public experimental data (network unavailable in this runtime); external quantum simulator cross-check with Qiskit/QuTiP; full physically complete BKM07 CTR/SIFT quantum channel, all detector hardware behavior, all original attacks with realistic optical imperfections; 60,000-session 5-seed corrected production generator; 40-stage workstation GPU completion; complete loss/architecture/few-shot/LOPO factorial matrix; confidence intervals under independent channel draws; PR-ready comparison showing superiority; publication security claims.

The dataset generator supports the proposed **60,000-session** target with `--pairs 2000 --windows 50 --seeds 0 1 2 3 4`; this command has **not been executed** here. It should run separately on the workstation after its original benchmark completes.

**Priority next execution**: validate the new optical and measurement assumptions against hardware data and independent quantum simulator; generate 5 large seeds; train matched classical and canonical MiniRocket/MultiRocket/InceptionTime/TimesNet/PatchTST models; evaluate selective risk at fixed independently calibrated FAR with enough honest calibration sessions; then test physical auxiliary loss with controlled gradient ablation, SHAP, per-attack noise stratification and paired bootstrap across independent data seeds.

## 7. Execution

From the branch `research/physics-informed-qkd-v04` after fetching it in a **separate worktree** and activating the existing Python environment:

```bash
python -m pytest -q tests/test_physics_v4.py
python -m qkd_research.dataset_v4 --out out_physics_v4/pilot --pairs 120 --windows 20 --opportunities 700 --seeds 0 1 2
python -m qkd_research.reference_validation_v4 --out out_physics_v4/independent --seeds 0 1 2 3 4
python -m qkd_research.pilot_v4 --data out_physics_v4/pilot --out out_physics_v4/classic --skip-neural --skip-importance --skip-shap
python -m qkd_research.shap_v4 --data out_physics_v4/pilot --out out_physics_v4/shap --seed 0
# On a separate GPU queue ONLY after the original 40-stage matrix ends:
python -m qkd_research.dataset_v4 --out out_physics_v4/full --pairs 2000 --windows 50 --opportunities 2000 --seeds 0 1 2 3 4
```

No part of this report should be interpreted as an ML-based substitute for established QKD protocol abort and finite-key security bounds.
