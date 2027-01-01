# Plan for experiment E1, fixed before the data exist

Date: 28 December 2026, changed on 1 January 2027 (see the last section). The Git commits date both versions. No session with the seeds below had been simulated at that time. Trial runs use other seeds.

The equivalence margin and the choice of the primary comparison are proposals of the person who wrote the code. The authors may change them, but only before the first real run and in a new commit.

## Question

Does the error formula predict the false-alarm rate of a QBER threshold that is moved to another protocol, on new data?

## Data

- Ten datasets with seeds 2027110101 to 2027110110. The dataset is the unit of replication.
- 50 windows of 2,000 rounds, two-way BKM07 optics, receiver efficiencies and honest settings as in Study 2, no drift.
- Per protocol: 300 training, 75 validation and 1,000 threshold-calibration honest sessions, 200 honest sessions for input scaling, 1,000 honest test sessions. Per attack family: 300 training, 75 validation, 50 scaling and 300 test sessions.
- Matched photon-number splitting occurs in the test split only, on links longer than 14.1 km. It is reported separately and does not count towards recall.

## Primary comparison

- Rule: total QBER of the session against the 1% threshold of the source protocol.
- Outcome: observed minus predicted false-alarm rate, in each of the six transfer directions. The prediction is equation (5) of the paper with the measured source threshold. Nothing is fitted to target data.
- Claim: the formula holds in a direction if the difference is equivalent to zero within 2 points. Test: two one-sided t tests over the ten datasets, Holm correction over the six directions, level 5%.
- The formula fails in a direction if the 95% interval of the difference lies outside the margin. Anything else is undecided. If all ten differences are equal, the test has no scatter to use and the mean alone decides.

`configs/e1_predictions.csv` holds the rates that follow from the formula alone, with predicted thresholds as well. At the 1% target it gives 36.9% for BB84 to BKM07 and 44.5% for E91 to BKM07. These are compared with the results in a second step.

## Secondary comparisons

- Change of the false-alarm rate at the 1% target through the threshold reset and through renormalised inputs, for every detector and direction. One family, Holm correction.
- Recall, AUC, the 5% target and all results on the own protocol are descriptive.
- Detectors: QBER rule, scan monitor, logistic regression, random forest, boosting, MLP, causal network. Random forest and the networks use training seeds 0 to 4. Their results are averaged within a dataset.

## Rules

- All ten datasets are reported. A dataset is left out only if its simulation fails, and the failure is reported.
- Sessions without key comparisons count as alarms.
- The other experiments that read these data (E3, H3, H4, O1, O2, O3, L1, L2, L3) are exploratory. Their Holm corrections hold within each table only.

## What was known before

The formula was written after Study 1 and Study 2 were analysed. During development the monitors of E3, H3, H4 and O2 were tried on dataset 841 of Study 2, and timing and analysis of E1 were tried on one pilot dataset with seed 777 and the full design. On the pilot, the false-alarm rate of the QBER rule lay within 0.8 points of the prediction in all six directions at the 1% target. The first margin of 5 points had been chosen before the pilot. Neither dataset is part of E1.

## Changes of 1 January 2027, before the first full run

The person who runs the study approved both changes. No result of a full run was available when they were made.

- The equivalence margin is 2 points instead of 5. This is stricter. It matches the limit used for E2. The pilot result above was known when the margin was changed. In 20 synthetic repeats, drawn from the formula itself and without any E1 seed, the 95% interval lay within 2 points in 19 of 20 cases for BB84 to BKM07 and for E91 to BKM07.
- The analysis no longer loses the corrected p-values of all directions when one direction has no scatter. This is expected for BKM07 to E91, where the observed and the predicted rate are both practically zero. The simulated data are not affected.
- Only BB84 to BKM07 and E91 to BKM07 test the formula strongly. E91 to BB84 is a weak test. The predicted rate of the other three directions is almost zero.
