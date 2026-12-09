# Protocol-specific QKD attack detection — implementation, theory and controlled results (v0.3)

**Research status:** 9 December 2026. This is an independent additive research extension. No results below from the *new experiments* are measurements from the user's still-running `out_qkd_exhaustive_full` workstation matrix, nor from the original `out_full_new` data. The independent physics controls use intentionally simplified, explicitly versioned toy generators. They establish methodology and falsifiable examples, **not security guarantees or novel experimental superiority**. The original 40-stage matrix must remain unchanged.

## 1. Main finding

**Three protocols need three different measurement models.** In some cases the two hypotheses have *exactly the same observation distribution*. In that case every classifier, including an arbitrarily large Transformer, has optimal AUROC 0.5. In other cases QBER or total detection rate is deliberately matched while other measured channels remain discriminative.

### BB84: PNS and photon-count observability

For weak coherent pulses with mean intensity `mu`, total transmission `eta`, and per-pulse background yield `Y0`, an idealised honest click probability is

`Q(mu) = 1 - (1-Y0) exp(-eta*mu)`.

When the detector's misalignment error is `e_d` and background errors are random, the often-used approximate error-gain equation is

`E(mu)*Q(mu) ≈ 0.5 Y0 + e_d [1-exp(-eta*mu)]`.

Intercept-resend of fraction `f` produces approximately `q_attack = q_honest + (f/4)(1-2*q_honest)` under independent symmetric-bit-error assumptions; this can be mimicked by larger misalignment. An ideal PNS strategy can be largely invisible in QBER. Decoy-state monitoring instead compares **measured** intensity-resolved detection yields with photon-number-independent yields, using finite-sample support and a model/calibration of ordinary attenuation. It is invalid to add decoy observations when the saved dataset never measured decoy events.

Implemented: `bb84_decoy_gain_consistency()` only runs when measured signal, decoy and vacuum gains and *public* intensity choices are provided. It makes no secret-channel-parameter oracle assumptions. `pns_gain()` is a distinct, restricted Poisson toy model of Eve blocking n=1 pulses and splitting n>=2 pulses; it is **not** a full, optimal, loss-compensated PNS attack.

### BKM07: forward and return channels (two traversals of one physical link)

For truly independent channel survival events, round-trip transmission satisfies `eta_roundtrip = eta_forward*eta_return`. For two independent *symmetric classical bit-flip channels*, key-error composition is

`q_round = q_forward + q_return - 2*q_forward*q_return`.

Neither equation is a substitute for a verified SIFT/CTRL quantum optical model: Bob's measure/resend changes the process; CTRL and SIFT may have different detector efficiencies and dark-count support; quantum attacks and drift may introduce correlated, basis-dependent noise. Separate forward, return, CTRL and SIFT measured counters should be modeled through distinct branches; collapsed total key QBER hides directional asymmetry. For new data, add documented single-leg detection support, dark-count models and asymmetric-channel nuisance sweeps rather than silently fixing historical results.

Implemented: BKM independent-leg functions and metadata-gated observability checks. The original `qkd_transfer.features.features()` excludes `qber_zsr` from some existing feature schemas; this extension **does not mutate that historical schema**. A future, independently versioned BKM07 physics representation must explicitly recover it *only if provenance confirms it was an available measurement, not simulator-only information*.

### E91: Werner visibility, CHSH and observational equivalence

The honest Werner family is

`rho_W(V) = V |Psi-minus><Psi-minus| + (1-V) I_4/4`,

with the stated optimal-angle basis convention:

`qber_Z = (1-V)/2`, `|S| = 2 sqrt(2) V`.

**Depolarisation ambiguity:** a depolarising channel `D_p` mapping `rho -> (1-p)rho + p I/4` produces

`D_p(rho_W(V)) = rho_W((1-p)V)`.

A legitimate source that already has lower visibility `V_prime = (1-p)V` produces the identical density matrix. No possible POVM, extra Transformer or perfect CHSH estimator can identify the *cause* from this state alone. Non-identifiability is exact; only independent side measurements or assumptions about permissible honest visibility could change the inference.

**Anisotropic evidence:** a local Pauli-Z error on Bob, `rho -> (1-p)rho + p(I⊗Z)rho(I⊗Z)`, preserves the Z/Z key correlation while reducing X-dependent correlators. With A0=Z, A1=X, B0=(Z+X)/sqrt2, B1=(Z-X)/sqrt2,

`E00=E01=-V/sqrt(2); E10=-V(1-2p)/sqrt(2); E11=+V(1-2p)/sqrt(2)`;

`qber_Z=(1-V)/2`, `|S|=2sqrt(2)V(1-p)`. Thus the isotropic Werner residual `R = |S|-2sqrt(2)(1-2qber_Z)` is approximately `-2sqrt(2)Vp` (ignoring finite-shot fluctuations). Other attack channels need their own CPTP derivations; this is **not** a claim that every ancilla attack yields this signature.

### A legitimate physics-informed E91 *loss*

When **measured** `qber_key` and `chsh_S` exist, an honest-channel visibility estimator `V_hat_t` can be trained from **past** windows `x_{<t}`. On honest source training windows only:

`L_E91 = lambda_Q * BCE(q_t, (1-V_hat_t)/2) + lambda_S * Huber((|S_t|-2sqrt(2)V_hat_t)/sigma_S)`.

BCE here means the per-measured-comparison binomial cross-entropy. If actual QBER denominators are available they weight the term; if all four setting-pair correlator counts are available, use the delta-method variance `Var(S_hat) ≈ sum_j(1-E_j^2)/n_j` under independent paired measurements. Without measured per-setting support the CHSH term is explicitly a **robust empirical surrogate**, not a complete binomial likelihood or device-independent security inequality. Calibrate its scale only using source honest train/validation sets.

This loss is **not** applied to attacked samples; forcing Eve to satisfy the honest Werner relation would obscure the anomaly. It must be disabled if a held-out honest-channel validation reveals that the isotropic Werner assumption is invalid (e.g., birefringence/analyzer misalignment creating anisotropy). The classifier also receives an observed Werner-consistency residual plus deviations from the causal honest prediction. The full objective is supervised balanced BCE + optional honest-only physics/forecast loss; coefficient selection must use validation, never the test set.

`qkd_research/protocol_physics.py` implements the named-measurement constraints, `qkd_research/physics_augmented.py` implements the observed-versus-honest forecasting gate, and `qkd_research/expanded_architectures.py` trains it when measured features exist. Under portable QBER-only schemas there is no CHSH, so E91 physics loss is **explicitly not enabled**.

## 2. Controlled new results (not historical QKD benchmark results)

Each result is a mean across independent toy **dataset-generation seeds**. All comparisons use grouped latent nuisance splits and finite-shot measurements, with classifiers seeing only observed rates/correlations, not hidden visibility, attack probability, source labels or distance. Alarm cutoffs come from honest validation, not test labels. These small samples and toy assumptions do **not** establish deployment robustness.

| Controlled scenario | Inputs | Mean test AUROC | Mean recall at nominal 5% FAR | Actual mean FAR | Seeds |
|---|---|---:|---:|---:|---:|
| E91 depolarising attack *exactly state-equivalent* to honest lower V | QBER + four correlations | 0.4934 | 5.53% | 4.60% | 5 |
| E91 detectable phase-flip | QBER only | 0.9391 | 61.30% | 4.33% | 5 |
| E91 detectable phase-flip | QBER + four correlations | 0.9863 | 92.47% | 5.07% | 5 |
| BB84 restricted PNS vs matched benign attenuation | signal gain only | 0.4994 | 5.20% | 5.23% | 5 |
| BB84 restricted PNS vs matched benign attenuation | signal + decoy gains | 0.5876 | 9.10% | 4.20% | 5 |
| BKM07 forward disturbance vs matched benign symmetric errors | total key QBER only | 0.4980 | 5.27% | 5.03% | 5 |
| BKM07 forward disturbance vs matched benign symmetric errors | forward + return errors | 0.8920 | 76.00% | 5.07% | 5 |

The specific BB84 scenario matches **signal** gain by construction; it does not establish perfect security of decoy methods. The BKM07 scenario matches aggregate key QBER by construction and assumes independent BSC noise in two legs.

### Weak-attack neural results (three separate controlled dataset seeds)

In a 16-window E91 paired toy experiment with weak local phase-flip probabilities between 0.003 and 0.035, the source-validated test results were:

| Architecture | AUROC | Recall at nominal 5% FAR |
|---|---:|---:|
| GRU | 0.7290 | 24.22% |
| TCN | 0.7101 | 25.56% |
| TCN + Werner residual gate | 0.7101 | 25.56% |
| TCN + honest-only Werner auxiliary loss | 0.7100 | 25.56% |

Thus the proposed physics loss did **not** improve discrimination in this short, fixed-weight pilot. Results must not be reported as a positive outcome. Under exact state equivalence the learned GRU/TCN also stayed near chance (AUROC about 0.51). More robust gain may need better measured counts, estimator calibration, longer sequences, or different physically justified observables; none is established yet.

### Current original matrix — separately reported by the user

At the latest user-provided checkpoint, the earlier **40-stage** exhaustive matrix had completed eight stages and was processing `pairwise_architectures_common` (stage 9), with saved fits/evaluations growing. This chat cannot directly inspect the current workstation or guarantee that stage 9 is still active. The historical individually reported best macro-F1 was **0.9132 BKM07**, **0.5520 E91**, **0.3727 BB84**, but these best-of-configuration scores are not prospective test-selected winners and cannot be compared directly to the toy study above.

## 3. Implemented research code and model matrix

- `protocol_physics.py`: mathematically constrained BB84 decoy, BKM07 two-leg, and E91 Bell/Werner measurement functions, with strict missing-feature checks, differentiable causal E91 forecasting loss.
- `physics_augmented.py`: E91-specific neural residual head and honest-only physical auxiliary loss; uses raw rates for physics and separate standardized features for the classification backbone.
- `e91_paired_study.py`: exact Werner observability negative control versus physically valid Pauli-Z phase-flip positive control; finite samples; five independent data seeds.
- `controlled_protocols.py`: restricted PNS-vs-matched-attenuation and two-leg asymmetry-vs-matched-key-QBER controls; independently generated observations and five seeds.
- `e91_temporal_study.py`: weak-attack GRU/TCN/physics head comparison, honest-only training, fixed 16-window toy scenario.
- `time_series_registry.py`: MLP, 1D CNN, ResNet, Inception-like CNN, LSTM, GRU, TCN, Transformer, TimesNet-inspired tiny variant, PatchTST-inspired **channel-mixed** tiny variant, AE, denoising AE; official aeon MiniRocket/MultiRocket adapters require optional `aeon` dependency. Tiny models are **not canonical published architecture reproductions**, and no canonical TimesNet/PatchTST benchmark claim is made.
- `expanded_architectures.py`: actual user-data runner for compatible native and portable schemas, within, directed zero-shot, LOPO and joint comparisons; fractional 1/5/10/20/50/100% few-shot budgets for neural models; source-only honest threshold calibration; optional 1000-bootstrap grouped uncertainty; checkpoint and score CSV/NPZ archives, job locks, manifests and disk guards.
- `scripts/queue_protocol_v03.sh`: runs independent CPU controls and local tests first, then waits for the original 40-stage matrix completion before any GPU experiment; uses separate output roots, checks GPU activity and disk space, and records stage completion.
- Original v0.2 scripts remain for real-data SHAP, pooling ablations, anomaly-only TCN/GRU, multibranch experiments and results consolidation.

**Known limitations:** Full simulator physics corrections and regenerated *original-scale*, independently audited datasets are **not completed**. The code does not provide canonical published TimesNet/PatchTST weights, nor physics-conditioned BKM07/BB84 training losses (only measured analytic residuals and source-honest forecasting are available); no new real-dataset model superiority is claimed. The full 40-stage benchmark is not finished as far as the latest user-provided logs establish. Not all full matrix jobs can fit within the previously reported 47 GiB free; the queue stops safely rather than silently deleting historical data.

## 4. Literature: closest relevant approaches and limitations

| Work | Method and findings | What to compare or **not** infer |
|---|---|---|
| Ma et al., *Practical Decoy State for QKD* (Phys. Rev. A 72, 012326, 2005), DOI `10.1103/PhysRevA.72.012326` | Physics-derived photon intensity/yield bounds | Decoy yield evidence is stronger than pure QBER for PNS; security bounds are not identical to a learned attack label. |
| *Decoy state semi-quantum key distribution* (2023), `https://link.springer.com/article/10.1140/epjqt/s40507-023-00175-0` | BKM07-based two-way SQKD and decoy vulnerability/mitigation | BKM07 forward/return monitoring does not automatically solve PNS or all SQKD attacks. |
| *Detecting a PNS Attack in Decoy-State MDI-QKD via Statistical Hypothesis Testing* (2022), `https://pubmed.ncbi.nlm.nih.gov/36141118/` | Statistical hypothesis testing on decoy observations | Use count likelihood and explicit false-alarm control; different MDI protocol and attack model. |
| *Beyond the QBER Threshold* (arXiv 2608.04047, 4 Aug 2026), `https://arxiv.org/abs/2608.04047` | 63 temporal physics features, XGBoost/RF/SVM; reported XGBoost macro-F1 0.8803 across seven attack families | Not directly comparable: different simulated attacks, labels, strengths and false-alarm procedures. |
| *Resisting QKD Attacks Using Quantum Machine Learning* (2026), DOI `10.1049/qtc2.70028` | Hybrid quantum-LSTM and classical sequence baselines; reported 94.7% accuracy on its semi-realistic decoy-state BB84 dataset | Its simplified PNS and detector model cannot benchmark weak-attack identifiability without matched reimplementation. |
| *Deep anomaly detection for active attacks on receiver in QKD* (Optics Express, 2025), `https://pubmed.ncbi.nlm.nih.gov/41414171/` | One-class operational-state anomaly learning for previously unseen receiver-side attacks | Good honest-only comparator, but hardware telemetry may differ from simulator statistical windows. |
| *Impact of dephased entanglement... E91* (PLOS ONE, Nov 2026), `https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0360669` | Analytical E91 correlations for dephasing, mixed states and analyser angles | Motivates anisotropic Bell residuals; not proof a classifier can separate depolarizing Eve from identical honest Werner visibility. |
| *QKD-XGuard: Physics-Informed Conformal Open-Set Monitoring...* (2026 preprint), Research Square PDF | Physics residuals and conformal monitoring on decoy BB84 | Potential novelty overlap; verify independent review/status and compare openly before claiming novel method. |
| InceptionTime (2020), `https://arxiv.org/abs/1909.04939` | Multiscale convolutional time-series classification | Relevant architecture but not QKD physics evidence. |
| MultiRocket (2022), DOI `10.1007/s10618-022-00844-1` | Convolutional random features, first differences and multiple pooling operations | Efficient classical time-series comparator; exact implementation requires `aeon`. |
| PatchTST (ICLR 2023), `https://mlanthology.org/iclr/2023/nie2023iclr-time/` | Channel-independent patch transformer for time-series forecasting | Our tiny channel-mixed classifier is NOT canonical PatchTST; evaluate its utility cautiously on 50-window QKD sequences. |

## 5. Reproducible use on HP Z6 G5 workstation

**Do not switch branches or run a second GPU workload inside the actively running 40-stage matrix directory.** Create separate Git worktree from `research/physics-informed-qkd-v03`; symlink read-only historical inputs/checkpoints; use the new worktree's own output root.

```bash
cd ~/Documents/QuantumKeyDistribution
ORIGINAL="$PWD"
git fetch origin research/physics-informed-qkd-v03
git worktree add ~/Documents/QuantumKeyDistribution-physics-v03 origin/research/physics-informed-qkd-v03
cd ~/Documents/QuantumKeyDistribution-physics-v03
for item in .venv out_full_new out_qkd_exhaustive_full qkd_exhaustive_logs; do
  ln -s "$ORIGINAL/$item" "$PWD/$item"
done
# Test Python/torch/optional packages first:
.venv/bin/python -m pytest -q tests/test_qkd_protocol_physics.py tests/test_qkd_expanded_architectures.py
# CPU controls are safe, and do not need the live GPU:
.venv/bin/python -m qkd_research.controlled_protocols --out out_qkd_physics_v3/toy_controls
.venv/bin/python -m qkd_research.e91_paired_study --out out_qkd_physics_v3/toy_e91
# Preserves GPU sequencing; queues diagnostic and model work after original suite:
nohup bash scripts/queue_protocol_v03.sh full > out_qkd_physics_v3_queue.log 2>&1 < /dev/null &
disown
```

Monitor:

```bash
bash scripts/status_protocol_v03.sh
find out_qkd_physics_v3 -name completion.json | wc -l
tail -F out_qkd_physics_v3_queue.log
```

The worktree **does not** create a link to `out_qkd_physics_v2`, so previous new-model results also remain separate. If any target directory already exists, inspect before making links. `aeon` is optional; if missing, install `aeon==1.6.0` into an isolated compatible environment after checking dependencies, or record the Rocket stages as *unavailable*, not completed. On this sandbox it could not be installed because PyPI network access was unavailable.

## 6. Publication decision points

- Does BB84 decoy yield improvement remain statistically significant against a matched ordinary-attenuation and burst-noise comparator at equal observed FAR? In the simple toy it is modest.
- Does BKM07 asymmetric detection survive realistic round-trip losses, detector dark counts and correlated bidirectional noise? Toy independence is not a substitute for those checks.
- Does an E91 anisotropy/CHSH residual help more than supervised QBER + setting correlations after channel drift, visibility uncertainty and finite shot support? Physics regularization did not improve this first weak toy pilot.
- Which attacks are truly unidentifiable under their defined observation model? Exact Werner-state equivalence is a formal negative control, but full existing simulator signatures still require audit.
- Use independent dataset seeds and grouped/paired bootstrap or permutation tests, multiple-comparison adjustment, accuracy–FAR/recall–FAR curves, and no post-hoc choice of the winning test model.

**Publication claim not yet established:** The work currently provides mathematical hypotheses, versioned code, new controlled negative and positive experiments, and automated workstation-ready evaluation. It does **not** show improvement on the user's new real-data 40-stage matrix or establish superiority over external literature on its datasets.
