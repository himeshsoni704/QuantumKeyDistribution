# Run Evidence V2, Observable Loss V3 and the reliability gate V4

Use this checkout alone. Starting the older launchers too would duplicate work and may contend for the same GPU. The suite reads the historical V2 data and writes into a separate tree. It never resumes a different branch's checkpoints.

## Start once over SSH

On the workstation, in Bash, with the previously installed physics environment and qkdsource remote:

```bash
(
set -e
cd "$HOME/Documents/QuantumKeyDistribution"
BRANCH=research/reliability-gate-v4
NEW="$HOME/Documents/QKD-Three-V4"
git fetch qkdsource "refs/heads/$BRANCH:refs/remotes/qkdsource/$BRANCH"
if [ ! -e "$NEW" ]; then
    git worktree add --detach "$NEW" "qkdsource/$BRANCH"
fi
test "$(git -C "$NEW" rev-parse HEAD)" = "$(git rev-parse "qkdsource/$BRANCH")"
export QKD_PYTHON="$PWD/.venv-physics/bin/python"
test -x "$QKD_PYTHON"
cd "$NEW"
bash run_three.sh start
)
```

Wait for **Supervisor active** and the three worker states before disconnecting. The launcher checks the data layout, split integrity, installed packages through imports, GPU availability, working space and unit tests. When CUDA is unavailable V2 falls back to CPU and records the device. V3 and V4 use CPU, each limited to one compute thread. They generate their cohorts once per seed under a file lock. The same held-out observations are used for the V3 and V4 full comparisons. V2 is a separate historical benchmark.

For a different workstation set QKD_PYTHON to an absolute interpreter path, QKD_DATA_ROOT to the existing V2 acquisition and QKD_SUITE_ROOT to a separate empty output directory. Use the same environment for subsequent commands. Default input is ~/Documents/QuantumKeyDistribution/out_full_new. Default output is ~/Documents/qkd_three_v4. A fresh environment requires a compatible PyTorch build, numpy, pandas, scipy, scikit-learn, joblib, pytest and matplotlib. No optional Rocket, XGBoost or SHAP packages are needed for these fits.

## Progress and recovery

```bash
cd "$HOME/Documents/QKD-Three-V4"
export QKD_PYTHON="$HOME/Documents/QuantumKeyDistribution/.venv-physics/bin/python"
bash run_three.sh status
bash run_three.sh logs
```

Ctrl+C after the separate logs command ends log viewing. The launcher prefers an existing lingering systemd user manager, otherwise it uses nohup and setsid. Normal SSH disconnects should leave work running. No command here changes the workstation's logout policy or restarts it after a reboot. Host cleanup on logout can terminate detached jobs. Keep the machine awake. Check that the supervisor is active when interpreting a stale running status. Use the same checkout and environment after a stoppage:

```bash
bash run_three.sh resume
```

Each worker gets one retry on failure. Completed V2 fits use their original checksums. A V3/V4 stage is published by atomic rename, including SHA-256 file hashes. A partial cohort or fit stage restarts from its beginning. Failed scratch directories have a leading dot and are never read as finished results. The supervisor verifies the plan, avoids duplicate runs in the same output root and runs the paired comparison as soon as V3 and V4 finish. It records failure if any required worker exits unsuccessfully. Keep data and source revisions unchanged. Use only trusted local checkpoints. The final status file should show stage complete with v2, v3, v4 and paired all true.

For a reduced CPU integration test, set a distinct QKD_SUITE_ROOT and use `bash run_three.sh smoke`. This still reads the specified V2 data. Its reduced settings are unsuitable for research conclusions.

## What runs

| Study | Training and evaluation | Where to read results relative to the output root |
|---|---|---|
| Evidence V2 | Existing evidence.json matrix. Five training seeds, four schemas, logistic regression, random forest, MLP, TCN and physics multibranch. Within and joint for all schemas. Portable schemas add zero-shot, leave-one-protocol-out and target adaptation with 1%, 5%, 10%, 20%, 50% and 100% of each class. | v2/benchmark/results.csv, paired_transfer_gains.csv, status.json, plan.json |
| Observable Loss V3 | Reproduces the original six cohorts, 10 windows, training seed 11 and 60 epoch cap. Repeats on the five full cohorts with the temporal scan on all five. | v3/pilot/combined/performance.csv and v3/full/combined/performance.csv |
| Reliability gate V4 | Five full cohorts, 7 source sets × 7 network variants × 5 cohorts = 245 neural fits plus controls. Evaluates three within, six directed, three two-source and three joint target evaluations for each variant and dataset. | v4/combined/performance.csv, scores.csv, paired.csv, fits.csv, weights.csv |
| Direct comparisons | Checks data fingerprints, reference rows, classifier rows, test labels and group order. Differences are gate minus V3 on the nine matched single-source evaluations. | paired/gate_minus_v3.csv and paired/mean_delta.csv |

V2 has 4,690 scheduled fits plus 50 exclusions for incompatible transfers, documented in its plan. Its models and thresholds are unchanged. The suite opts into batched bootstrap computation with the same 1,000 session resamples, tied scores grouped for ranking and the historical implementation as a fallback for repeated group IDs. The separate older launchers retain their default interval calculation. The V2 runner checks code hashes, so always use the new output directory.

Full cohorts use independent data seeds 841 through 845. Each contains 300 train, 75 validation, two unused cal_A and 300 test sessions per class with 1,000 separate honest calibration sessions per protocol. Each session has 50 windows of 2,000 emissions. Across 13 protocol-specific classes that makes 11,801 sessions per cohort and 59,005 total. Model seed 11 is fixed to study dataset variation. Up to 100 epochs with patience 10. Detector memory restarts between windows. E91 uses fixed optical efficiencies in this generator. See [V3 details](observable_loss/README.md) for measurement definitions and limitations.

## What the new model learns

A four-way weighted average combines four small networks. Each network maps four numbers to 12 hidden units and one alert logit. A router maps eight support measurements to 12 hidden units and four weights. The complete model has 452 parameters.

1. Error or correlation residuals compare measured counts against an honest reference fitted on half the valid honest training sessions.
2. Delivery residuals compare observed yields or coincidence rates to the corresponding reference.
3. Consistency tests use a restricted physical model. BB84 compares basis error rates and predicts the weak gain from public intensities, vacuum and signal yields. BKM07 compares return errors with the monitor and checks agreement between CTRL bases. E91 fits one visibility across the nine setting pairs using a count-weighted cosine law. These are descriptive checks. They share events with other channels and have no independent significance interpretation.
4. The temporal scan compares a contiguous segment with the rest of the session, using widths 1, 2, 5, 10 and 25 that fit. Its inputs are the error peak, delivery peak, their maximum and their signed difference. It requires a finished session.

For the first three networks, the features are the mean, maximum and mean square of the per-window root mean square signed-deviance magnitude plus the mean signed residual. The router sees log exposure and the fraction of available windows per block. For the temporal expert it sees log exposure with repeated observations and the fraction of the two eligible blocks. Unavailable experts get zero weight. Sessions without key, error or delivery support are marked as abstentions, excluded consistently from primary metrics and audited in each V3 coverage.csv. Review these alongside all recalls. The support-only control can expose reliance on measurement volume. It does not prove the reason for a prediction.

Each feature is standardized on supported source training rows. The classifier uses weighted binary cross-entropy giving protocols and binary classes equal total weight, AdamW, learning rate 0.004 and batch size 64. Selection uses weighted validation loss on labelled source data. The V3 forecaster selects on honest validation only. The comparison therefore tests complete detectors. The equal-weight and four leave-one-expert-out variants isolate contributions within V4. The support-only variant sets all expert inputs to zero, leaving constant expert outputs and learned routing. A QBER score and a six-feature static logistic regression are additional controls.

**Transfer scope.** V3 and V4 use honest target reference sessions and independent honest target calibration. Neither uses target attack labels to train a transferred detector. This is reference adaptation. Strict source-only transfer and labelled few-shot adaptation are measured by V2 on its own data. V4's two-source tests also use the new protocol's honest reference. A joint V4 detector shares weights but uses different physical observables and thresholds per protocol. Routing can indirectly recognize a protocol from its count patterns. Gate weights alone cannot establish causality.

## How to interpret the tables

At each 1% or 5% intended false-alarm rate, the cutoff is the honest calibration order statistic at rank ceil((n+1)(1−alpha)). Only scores strictly above it generate alerts. Check the actual test FAR, recall, per-family recall, abstentions and AUROC together. Label IDs appear in each acquisition's config.json, with zero reserved for honest. An improvement in recall accompanied by more false alerts is a trade-off. The paired intervals use 1,000 whole-session resamples conditional on fixed thresholds and trained models. The combined tables report variation across acquisitions. They do not quantify all training randomness or correct for multiple comparisons.

The original CPU pilot on acquisition 731 with 10 windows and up to 100 epochs took about 36 seconds for all V4 fits. These are exploratory simulated results at the 5% calibration target.

| Protocol | Gate AUROC | Gate recall | Actual FAR | Equal-weight recall | Equal-weight FAR |
|---|---:|---:|---:|---:|---:|
| BB84 | 0.5572 | 14.14% | 2.50% | 14.65% | 1.25% |
| BKM07 | 0.7188 | 45.63% | 6.25% | 46.88% | 5.00% |
| E91 | 0.6948 | 36.67% | 6.25% | 38.33% | 8.75% |

The pilot provides no consistent evidence that learned weights help. BB84 had four abstentions. The five larger datasets are separate evaluations. No result establishes physical hardware performance or key security.

A 560-session, 50-window CPU check took about 35 seconds for acquisition and stored about 960 KiB. Simple scaling to 59,005 sessions suggests roughly an hour of generation and 100 MiB compressed data at that CPU rate. This excludes all training and the six short cohorts. The 4,690 V2 fits are the main timing uncertainty. Estimate V2 on the workstation from completed jobs by model and regime. The launcher's 5 GiB free-space floor is only a guard. Reserve additional space for checkpoints and logs. This suite cannot guarantee completion before a fixed access deadline.
