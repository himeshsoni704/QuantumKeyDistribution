# Do physical constraints improve QKD monitoring?

We ran six independent simulated cohorts. The strongest finding is that additional measurements helped BKM07, while a small recurrent model with a physically constrained output did not consistently beat its simpler controls. No result here establishes key security, device independence, hardware performance or a novel attack signature.

## Reproduce on Linux

From the repository root with the prior count-monitor environment (Python 3.12, CPU torch, numpy, scipy, pandas, scikit-learn, joblib, pytest and the simulator dependencies):

```bash
export QKD_PYTHON=/home/himesh/Documents/QuantumKeyDistribution/.venv-physics/bin/python
bash run_observable_loss.sh "$HOME/loss-six-01"
```

Use a fresh output directory. The launcher runs unit checks and generates six small, new, fixed-emission cohorts sequentially, then saves per-cohort models, held-out scores, calibration results, paired comparisons, coverage and combined tables. It records the Git revision and installed packages. Re-running a single finished dataset needs no generation:

```bash
"$QKD_PYTHON" -m qkd_physics.loss_pilot --data-root "$HOME/loss-six-01/data_734" --out "$HOME/retest734" --epochs 60 --seed 11 --scan
```

To evaluate historical count arrays without generating data:

```bash
bash run_observable_loss.sh "$HOME/observed-01" "$HOME/Documents/QuantumKeyDistribution/out_full_new"
```

If BB84 public intensities are absent, append --intensities MU NU 0 with the actual settings verified for that dataset. Do not substitute defaults from another experiment. The loader requires the count-array layout of qkd_transfer.data, including the two basis error counts, both CTRL measurements, and all nine signed E91 correlation sums with pair counts. It does not load the separate v05 data format. CPU is default. For existing data, append --device cuda to test on CUDA. Incomplete runs need a new output path. The launcher does not resume a partly trained model. Only load trusted local joblib artifacts.

## Design

Data seeds 731–733 formed the initial pilot. After inspecting it, we added a within-session scan and ran 734–736. Both phases used model seed 11. All six have identical core comparisons. Only the last three have scan results. Use the count columns. There are 3,266 sessions per cohort, 19,596 total including train and calibration, 6,240 allocated to testing. Each session contains ten windows of 2,000 emissions, with the simulator reset between windows. Each class has 80 training, 20 validation, two cal_A and 80 test sessions. cal_A is unused here. Each protocol has an extra 300 independent honest cal_B sessions. The intervention durations are sampled from 1, 2, 5 and 10 windows, strength from .01, .02, .05, .1, .2, .4, .6 and 1. Timing, strength and simulator noise settings are excluded from model inputs.

Read cohort.py and diagnostics.fixed_run for the synthetic population. Distance is sampled between 5 and 25 km for BB84 and BKM07. The simulator's error setting ranges from .01 to .05. E91 samples visibility .88–.99 and uses constant arm efficiency .8 in this pilot. Recorded E91 distance metadata has no physical effect. The dataset differs from historical fixed-key runs and the independent v05 generator. Absolute detection numbers cannot be compared across those studies without matching conditions.

### Forecast and loss

The first 40 randomly selected honest training sessions fit the honest channel. The remaining 40 and training attacks fit a class-balanced logistic detector. Validation uses only honest validation sessions. A lagged GRU with 16 hidden units sees previous count innovations, log supports and availability masks. It predicts the next window, starting from a training-only reference. AdamW uses learning rate .005, up to 60 epochs, batch size 32 and patience 10. The three models use the same observations for a given protocol.

* static predicts each channel's constant smoothed honest rate.
* free uses one probability per measurement.
* physics learns a small set of parameters, then applies the following observation laws. It is a constraint on the predicted probabilities, without an arbitrary extra loss weight.

For k successes in n trials, let q=k/n. The excess negative log likelihood is

$$D=k\log(q/p)+(n-k)\log[(1-q)/(1-p)].$$

This is half the binomial deviance. A zero count contributes zero to its own log term. Zero exposure contributes no loss. The objective is half the mean D over supported error or correlation cells plus half the mean D over supported delivery cells. This is a composite objective, since some counts share rounds. A source with many channel types does not acquire proportionally more weight. The neural forecasts differ in their allowed p, not their target labels. A single-QBER GRU is an additional control with its original training settings.

| Protocol | Error or correlation block | Delivery block | Important simplification |
|---|---|---|---|
| BB84 | Z and X mismatch counts share an effective signal error probability | Three gains follow 1 − (1 − background) exp(−efficiency × intensity) | Assumes approximately independent optics and symmetric basis errors. Do not add aggregate clicks or key QBER again. |
| BKM07 | Forward error f, return and monitor error prep ⊕ leg, CTRL Z and X error f ⊕ leg, with a ⊕ b = a+b−2ab | Overall survival | Independent flips and equal effective forward CTRL and SIFT noise approximate this simulator. Dark events and correlated errors can break this. |
| E91 | Each signed sum S and count N imply (N+S)/2 equal outcomes. Fit probability (1−V cos(2(a−b)))/2 for the nine settings. | Coincidence rate | V is effective visibility in a restricted isotropic model. Signed counts cannot recover four outcome probabilities or singles. Key QBER and CHSH reuse those events and are excluded from the loss. |

A positive forecast residual can also reflect an honest device change. The observation laws are our modelling choices. For BKM07 the repeated qber_zsr and qber_key measures are identical in this generator, so only one is used. Same-round forward/return covariance is not modelled. The separate v05 branch uses richer joint counts and detector information. This study does not establish an improvement over v05.

### From a forecast to an alert

Compute signed square-root deviance per cell. Within each block compute the root mean square over available cells in each window. Send its mean, maximum and second moment to logistic regression, six numbers overall. The errors and delivery variants keep only their corresponding three inputs after the same joint forecast. They are readout ablations, not separately refitted forecasters. The private heads use signed channel summaries. The anomaly baseline sums the two block peaks without training on attacks. The follow-up scan compares separate inside/outside binomial rates to a single session rate for contiguous segments of 1, 2 and 5 windows. Two scan maxima add two features. This is an offline comparison using the whole session. It does not measure online detection latency.

Cross-protocol tests freeze the source logistic head and scaler. The target supplies its own honest-only forecast, validation and threshold calibration. No target attack outcomes fit the transferred detector. This is honest-reference adaptation, not strict zero-shot or transfer of the GRU weights. Within-protocol attack-family models classify only known attacked test sessions. Their confusion matrices use true rows and predicted columns. They do not receive a true attack flag at deployment.

Each score has a separate threshold at rank ceil((n+1)(1−alpha)) on sorted honest calibration scores. Alerts require a strict exceedance. Report actual test false alarms. Paired intervals resample complete-session differences in alerts, conditional on trained models and thresholds. No correction for exploratory comparisons or retraining uncertainty. Eighty honest tests per cohort give coarse 1% estimates. Data seeds are independent draws from one simulator, not independent instruments.

## Results

Means across cohorts, conditional on valid support. Recall is the percentage of attacked sessions flagged. FAR is the percentage of honest sessions flagged. AUROC describes ranking across all cutoffs and is unchanged when recalibrating just the threshold.

| Protocol | Model | Cohorts | AUROC | Recall at 5% target | Actual FAR | Recall at 1% target | Actual FAR |
|---|---|---:|---:|---:|---:|---:|---:|
|bb84|qber|6|0.526|10.62%|5.21%|4.09%|2.29%|
|bb84|static|6|0.543|12.65%|6.04%|6.29%|1.04%|
|bb84|free|6|0.545|12.69%|6.25%|7.42%|1.67%|
|bb84|physics|6|0.542|12.60%|6.87%|7.09%|1.46%|
|bb84|physics_errors|6|0.524|10.92%|7.08%|4.77%|2.71%|
|bb84|physics_delivery|6|0.528|10.32%|5.62%|5.73%|1.25%|
|bb84|physics_scan|3|0.563|13.77%|7.08%|8.03%|1.67%|
|bb84|free_scan|3|0.568|14.19%|6.67%|8.28%|1.25%|
|bb84|static_scan|3|0.559|14.28%|4.58%|8.37%|1.25%|
|bkm07|qber|6|0.643|17.92%|3.75%|7.40%|0.42%|
|bkm07|static|6|0.736|42.60%|3.75%|33.44%|0.21%|
|bkm07|free|6|0.714|39.27%|2.92%|29.79%|0.42%|
|bkm07|physics|6|0.713|38.12%|2.71%|30.10%|0.62%|
|bkm07|physics_errors|6|0.722|37.92%|3.12%|30.42%|0.62%|
|bkm07|physics_delivery|6|0.533|8.44%|3.96%|3.54%|0.21%|
|bkm07|physics_scan|3|0.711|36.87%|2.50%|29.58%|0.83%|
|bkm07|free_scan|3|0.713|37.29%|2.08%|30.00%|0.83%|
|bkm07|static_scan|3|0.734|40.21%|2.50%|34.79%|0.42%|
|e91|qber|6|0.659|29.31%|6.04%|23.47%|0.62%|
|e91|static|6|0.693|37.78%|5.42%|31.46%|1.04%|
|e91|free|6|0.692|36.94%|3.75%|30.90%|1.25%|
|e91|physics|6|0.695|36.46%|4.38%|31.60%|0.83%|
|e91|physics_errors|6|0.702|39.31%|4.79%|33.19%|0.83%|
|e91|physics_delivery|6|0.486|4.10%|4.58%|1.32%|1.04%|
|e91|physics_scan|3|0.710|39.17%|3.75%|34.03%|0.83%|
|e91|free_scan|3|0.702|39.17%|4.58%|34.72%|0.42%|
|e91|static_scan|3|0.726|43.06%|4.58%|37.64%|1.67%|

### Transferred physics head with local honest reference

| Source | Target | AUROC | Recall at 5% target | Actual FAR |
|---|---|---:|---:|---:|
|bb84|bkm07|0.578|8.44%|3.75%|
|bb84|e91|0.651|22.50%|4.58%|
|bkm07|bb84|0.506|9.11%|5.42%|
|bkm07|e91|0.698|39.31%|5.42%|
|e91|bb84|0.514|9.79%|6.04%|
|e91|bkm07|0.673|19.37%|4.79%|

### Recall by simulated class at the 5% target

| Protocol | Class ID | Scenario | Pooled QBER | Static | Free GRU | Physics GRU |
|---|---:|---|---:|---:|---:|---:|
|bb84|1|intercept_resend|28.96%|13.96%|15.42%|16.46%|
|bb84|2|pns|5.83%|11.25%|10.00%|10.00%|
|bb84|3|blocking|6.90%|19.37%|17.00%|17.44%|
|bb84|4|loss_manipulation|4.27%|13.65%|15.81%|14.52%|
|bb84|5|pns_matched|6.87%|5.21%|5.42%|4.79%|
|bkm07|1|symmetric_attack|16.67%|44.17%|42.29%|41.04%|
|bkm07|2|asymmetric_attack|19.17%|41.04%|36.25%|35.21%|
|e91|1|intercept_resend|39.79%|49.17%|46.67%|46.25%|
|e91|2|ancilla|23.75%|31.04%|32.29%|31.04%|
|e91|3|extra_depolarisation|24.38%|33.12%|31.87%|32.08%|

The main evidence is the value of the measurements. No consistent gain from constraining the GRU is visible versus a free head. For BKM07, the static model using several measurements already detects over twice as many sessions as key QBER at the same mean test FAR. BKM07 CTRL and forward errors add distinct evidence relative to return disagreement. E91's delivery-only readout is near chance, expected because loss was generated independently of the intervention. BB84 error and delivery readouts favour different scenarios. Pooling them can reduce intercept-resend sensitivity. The scan's three-cohort advantage over its own no-scan control was small and inconsistent. Compare scan arms only to seeds 734–736 in by_dataset.csv.

For diagnosis conditional on known attack, mean macro-F1 changed from .189 to .254 for BB84, .493 to .554 for BKM07, and .342 to .478 for E91 comparing QBER to signed physics residuals. The free head reaches .268, .566 and .484. Performance is insufficient to infer a unique physical cause from a single session. In particular an isotropic visibility reduction is compatible with ordinary channel degradation. No claim about real eavesdropping or key security follows.

### Missing evidence

On 27 of 2,880 BB84 tests no key comparisons were available. All were blocking (15) or loss manipulation (12). For comparability all primary methods abstain on these sessions. No BKM07 or E91 tests were lost. After identifying the exclusions, we applied a separate low-delivery alert to **all** sessions using honest calibration. It flagged all 27 plus 23 of 480 honest BB84 sessions at the 5% target. This exploratory check warrants a separate availability alarm. Do not add these detections to primary recall without independently calibrating a combined rule. A legitimate outage is also a plausible cause.

### Tables and references

* [performance.csv](performance.csv) contains means, standard deviations and number of contributing cohorts. [by_dataset.csv](by_dataset.csv) has separate operating points. Dataset index 0–5 corresponds to acquisition seeds 731–736. [fits.csv](fits.csv) records array hashes and validation results.
* [families.csv](families.csv) covers classification conditional on known attack. [paired_by_dataset.csv](paired_by_dataset.csv) reports paired differences, where positive FAR means more false alarms. [coverage.csv](coverage.csv) includes the separately calibrated low-delivery alert.
* [Ma, Qi, Zhao and Lo (2005)](https://arxiv.org/abs/quant-ph/0503005) motivate signal, weak and vacuum measurements. [Boyer, Kenigsberg and Mor (2007)](https://arxiv.org/abs/quant-ph/0703107) distinguish the capabilities of a classical Bob. [Ekert (1991)](https://doi.org/10.1103/PhysRevLett.67.661) motivates correlation measurements. None of these papers validates the fitted GRU.
* [Real-Time Diagnostics on a QKD Link via QBER Time-Series Analysis (2024)](https://doi.org/10.3390/e26110922) studies link status from key rate and QBER. [Liu et al. (2025 preprint)](https://arxiv.org/abs/2508.12749) use one-class receiver monitoring. Their data and classification tasks differ from these synthetic cohorts.
* [Gupta (2026 preprint)](https://eprint.iacr.org/2026/1282) already investigates physics-aware temporal features in BBM92. [Marcelino, Garcia and Rufino (2026 preprint)](https://arxiv.org/abs/2605.24230) study temporal drift that can evade global averages. These motivate the scan control and limit broad novelty claims. The study here tests a narrower empirical question about transferring summaries of conditional count discrepancies between different protocols.
