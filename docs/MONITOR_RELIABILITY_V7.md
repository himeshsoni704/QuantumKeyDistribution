# V7 · How much target data does a QKD monitor need?

V7 studies simulated session-level monitoring. It uses the existing fixed-emission cohort generator and adds a read-only public measurement view. V2–V6 code and result directories stay unchanged. There is no secret-key security claim, attack optimizer, game certificate or hardware validation.

## Run on Ubuntu

Use the existing physics environment with Python, PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib, pytest and XGBoost. A fresh CPU environment can use the following commands from the repository root.

```bash
python3 -m venv .venv-v7
export QKD_PYTHON="$PWD/.venv-v7/bin/python"
"$QKD_PYTHON" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
"$QKD_PYTHON" -m pip install numpy scipy pandas scikit-learn matplotlib pytest xgboost
```

For the original workstation, set the following variables instead.

```bash
export QKD_PYTHON="$HOME/Documents/QuantumKeyDistribution/.venv-physics/bin/python"
BASE="$HOME/Documents/qkd_monitor_v7"
bash run_v7_suite.sh "$BASE" pilot
bash run_v7_suite.sh "$BASE" replay "$HOME/Documents/qkd_three_v4"
bash run_v7_suite.sh "$BASE" full
```

Each invocation runs V7 tests. Pilot is a two-epoch wiring check with one small synthetic acquisition. Replay uses the five saved V3/V4 cohorts, data_841 through data_845, in place. Full independently generates ten acquisitions and then a separate matched-seed shifted condition. Full includes the smoke check and does not require replay. Full and replay each take considerable compute. No workstation runtime has been measured. Start one suite at a time. The low-level commands are

```bash
bash run_reliability_v7.sh --data "$HOME/Documents/qkd_three_v4"/data_{841..845} --out "$BASE/replay"
"$QKD_PYTHON" -m tools.v7_contrasts "$BASE/replay"
bash run_reliability_v7.sh --generate --out "$BASE/independent"
bash run_reliability_v7.sh --generate --shift --out "$BASE/shift"
```

The shell entry point limits CPU library threads. CPU is the tested default. The lower-level command accepts --device cuda for PyTorch and --config PATH for a separate frozen configuration. Re-run the identical command to resume. A file lock prevents two writers. A completed task is reused only after checksum verification. Interrupted tasks restart from the beginning of that task, including all its fractions. Generation resumes at acquisition boundaries. The manifest checks input bytes, paths, code and package versions. Use a fresh directory if these change. Keep the branch and environment fixed. Each saved source MLP/TCN checkpoint contains model weights, feature scaling and protocol identifiers. Adapted, classical, auxiliary and fusion models are evaluated in memory. Their metrics survive a restart, their fitted weights are not exported.

## What changes relative to the historical benchmark?

The historical training path in qkd_physics/benchmark.py used all labelled target validation sessions in reduced-budget fits. Its transferred run also loaded the source preprocessor. A lift could reflect either preprocessing or the learned weights. V7 fixes both issues in a new evaluation path. No historical score is relabelled. The move from exact key-count sessions to segmented fixed-emission sessions also changes hardware and session construction. A disclosure sweep inside V7 cannot identify every cause of the historical BKM07 gap.

### 1. Measurement audit

The input is one row per simulated session with emitted-window counts. Repeated windows stay together. The loader checks group boundaries, complete splits, metadata, overlap between acquisitions, count consistency and cross-split duplicates. The run manifest contains data hashes and an ordered schema. Each disclosure directory has audit.json with eligible and sampled counts, missing windows and counts per split. Window boundaries reset detector memory. Simulation metadata and undisclosed errors never enter model inputs.

Within each window a Bernoulli public sample is drawn from eligible key comparisons. Samples are nested across the configured 5%, 10%, 20% and 100% levels. The fraction is an inclusion probability. Actual counts fluctuate. The 100% control sacrifices everything. BB84 separates signal Z/X comparisons and retains announced intensity gains. BKM07 uses common sampled SIFT comparisons for forward, return and round-trip errors. Given forward errors A, return errors B and round-trip disagreements R, the joint count is (A+B−R)/2. Sampling the four joint cells preserves those dependencies. Separate CTRL and return-monitor tests remain public. E91 subsamples same/different outcomes of key-setting pairs and recomputes their correlations and pooled error from the same sample. Other test pairs remain public. CHSH uses only supported settings in the current window. Statistical estimates are never clipped to a theoretical Bell bound. No unobserved detector imbalance, double-click or timing signals are filled in.

### 2. Inputs and models

For each available rate, use its difference from the honest training mean divided by the honest training standard deviation with a 0.001 floor. Clip residuals at ±8 and include binary presence plus log support. Missing signals and unseen columns are zero with a zero mask. The common representation contains key comparison error and detection fraction. Detection means click, two-way survival or coincidence according to the protocol. These rates can strongly identify a protocol. Rich inputs add protocol measurements in separate columns. Rich specialists and joint models can use these columns. Strict transfer and leave-one-protocol-out (LOPO) use shared columns only.

The temporal convolutional network (TCN) maps each window into 24 numbers. FiLM learns multiplicative and additive adjustments for represented protocols. Unseen protocol rows start and stay at identity during source training. The three left-padded convolutions have kernel size 3 and dilations 1, 2 and 4, giving 15 windows of history including the current window. Layer normalization acts on features within a window. Mean and maximum over the session feed a single binary head. A window-wise MLP replaces convolutions for the order-independent comparison. Scores are emitted once at the end. No streaming delay or sequential false-alarm guarantee follows.

Other comparisons include pooled QBER with an honest-mean fallback, a standardized one-sided CUSUM session maximum with allowance 0.5, mean squared residual, logistic regression, XGBoost, an honest-only Isolation Forest and three fusion rules. Source validation honest ranks put the forest, TCN and residual scores on comparable scales. Half-half averages the first two. Equal averages three. Learned uses logistic stacking on separate remaining source validation data. These are comparison models, not reproductions of another paper's implementation.

### 3. Protocol and label budgets

Source models are evaluated on their own protocol and the six directed transfers. LOPO trains on two sources and evaluates the excluded third. Joint trains on all three. Binary class and protocol weights are balanced for supervised fits. Test prevalences remain those of the simulator. Label holdout removes a local positive class during training and evaluates only that class versus honest sessions. Similar classes may share mechanisms. This test is weaker than holding out an entire physical family.

The fixed schedule uses 25 epochs, batch size 64, AdamW and learning rate 0.002. The three fit seeds are 0–2. No early stopping uses target validation labels. The target budget applies to the train partition only, with **zero** validation labels and separately reported trusted honest calibration. Fixed nested permutations use acquisition, target and fit seed independently of the labels. The same IDs are saved across sources and methods. A one-class draw is recorded and skipped without redrawing. Report its frequency with conditional gains. A percentage is rounded up to whole sessions. Fractions are 1, 2, 5, 7.5, 10, 15, 20, 30, 50 and 100 percent. Zero target training labels use a separate frozen evaluation.

| Full-update cell | Initial weights | Scaling statistics |
|---|---|---|
| Scratch | Random | Budgeted target honest |
| Weights only | Source | Budgeted target honest |
| Scaling only | Random | Source honest |
| Both | Source | Source honest |

Additional pretrained comparisons update just the classifier, or FiLM and classifier. Source pretraining is additional work. The matched budget is target adaptation. Transfer contrasts are calculated on the same sessions. A transferred network using target scaling sees a changed coordinate system. This interaction is part of the experiment.

### 4. Honest calibration

Frozen source uses source calibration only. LOPO interleaves both source references equally. The target-reference condition adjusts only the threshold using separate honest target sessions. No target test label is used to fit a threshold. Joint and within models use per-protocol references.

For n calibration scores, rank k = ceil((n+1)(1−α)) in increasing order. Alert strictly above the kth value, equivalent to conservative conformal p ≤ α with ties. Rank above n produces insufficient_resolution. Exceeding the available data produces not_available. At 0.1%, 1% and 5% the minimum finite reference sizes are 999, 99 and 19. The guarantee requires exchangeable scores. Shifted sessions and cross-protocol deployment may violate it.

Always pair recall with measured FAR and its per-run binomial interval. The ROC interpolation field is retrospective and undefined below one test false positive of resolution. It never selects a deployment cutoff. Three hundred honest tests per acquisition cannot resolve 0.1% precisely. Brier and ten-bin ECE score probability outputs under the simulated prior. Rank scores have no probability interpretation.

### 5. Loss and operational utility

Use the same classifier and honest next-window prediction head for both feature sets. Both arms include 0.1 times count-weighted binary cross entropy on supported forecast channels. The constrained arm adds 0.1 times a soft consistency penalty. The working assumptions are common efficiency/background and basis symmetry for BB84, comparable CTRL errors and return rates for BKM07, and a shared visibility fit to angular correlations for E91. These are fallible model assumptions. A composite forecast score combines correlated counts. It is not an independent-event likelihood. Both arms use the same training forecast targets, including native observations when inputs are minimal. This isolates the added penalty.

The opportunity TCN adds 0.1 times the mean predicted alert probability weighted by remaining honest raw candidates, with zero weight for positives. This differentiable proxy measures wasted untested opportunities only. At full disclosure there are no candidates and that variant is omitted. No secret bit yield can be inferred from this proxy.

Optional externally validated honest test ledgers belong in the input protocol folder as honest_utility_0.1.csv, etc., with columns group_id, eligible_bits, emissions, protocol_accept. Use the protocol-prefixed IDs returned by load_runs. Each honest test ID must occur exactly once. A protocol rejection has zero incremental cost. Missing ledgers leave bit metrics absent. A ledger has to match the exact measurement budget and account for the monitoring policy. No finite-key formula or composable proof is supplied.

### 6. Reading the outputs

- coverage.csv counts evaluation rows and unavailable cases, including single-class budget draws. Rows sharing data are dependent.
- summary.csv averages training seeds inside an acquisition before forming across-acquisition means, SDs and approximate t intervals. Inspect sample counts. Probability intervals can extend beyond [0,1]. calibration.png plots target-reference MLP false alarms across six directions with pointwise intervals.
- paired_gains.csv separates weight and scaling contrasts. learned_minus_equal.csv compares fusion. physics_equivalence.csv applies two one-sided paired t tests at an illustrative ±0.01 AUROC margin, with Holm adjustment over six main comparisons. The rich-minus-common interaction is exploratory. Prejustify the margin before confirmatory use.
- tools.v7_contrasts produces acquisition-level differences, 2,000 paired acquisition bootstrap intervals for at least five acquisitions, and joint equivalence averaged over protocols. Frozen minus source is the negative of the usual transfer gap. The intervals are pointwise. Preselect primary comparisons before examining the full grid.
- Each task has raw metrics.csv with denominators, thresholds, local label recalls at complete reference sizes and a checksum manifest. The source tasks save session scores and test group IDs as compressed arrays. Split IDs map back to the original runs.csv. See the attack order in the acquisition config for local labels.
- The shifted condition uses the inherited combined shift on test only. It does not isolate each noise mechanism. Compare matched seeds across conditions, never count them as independent acquisitions.

The physics assumptions, classifier architecture, disclosure and calibration are independent experimental choices. A change in performance under one choice does not establish the mechanism behind another. Screening results are exploratory. An honest reference can move the cutoff without improving ranking. Monitor output is a diagnostic aid.
