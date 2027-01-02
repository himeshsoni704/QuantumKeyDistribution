# Plan for the test on measured data, fixed before the target files were opened

Date: 2 January 2027. The Git commit dates this version. The analysis is `roadmap/h1_public.py` at the same commit.

## Question

Does the error formula predict how often a QBER threshold flags honest readings when it is moved to another QKD system or to another operating range?

## Data

Zenodo record 21792844, "QKD System Performance Dataset", Trinity College Dublin, CC BY 4.0. Each reading is one QBER value of a running commercial system at a set attenuation. No attack was present.

- **Open before this plan:** Clavis XGR sweep, Toshiba LE production sweep, and the README. They were used for an exploratory check on 30 December 2026 and to develop this analysis.
- **Not opened:** Clavis3 sweep, Toshiba research system (three runs), and ten sweeps of the Toshiba MU system with and without classical light and 50 km of fibre. Nobody in this project has seen their values. Only their names and descriptions in the README are known.
- **Not used:** the perturbation files, because their attenuation changes on purpose during the measurement, and the file with 25 samples per point, because it repeats an open system.

## Method

- An operating range is 5 dB of attenuation. At each attenuation the first half of the readings calibrates and the second half tests. An attenuation needs 16 readings, and a range needs 100 calibration and 100 test readings.
- The source threshold is the order-statistic threshold at 1% of the calibration readings of a range in one of the two open files.
- The prediction is the mean binomial tail over the attenuations of the target range. Error rates are the calibration means. The files give no number of compared bits. It is estimated from the scatter of the calibration readings, with one power law in the error rate per range. Test readings are never used for a prediction.
- Missing values and QBER values of 0, or of 0.5 and more, are left out and counted.

## Primary outcome

For every target recording: mean absolute difference between observed and predicted rate, at the 1% target, over the informative cases. A case is informative if the observed or the predicted rate lies between 3 and 97%, or if the two differ by more than 3 points. A run of the research system is one recording.

- **The formula holds on measured data** if the one-sided 95% upper limit of the mean over recordings is below 3 points.
- **Averaging over settings helps** if the upper limit of the paired difference to the same rule with one mean error rate is below 0.
- The largest single error is always reported.

On the two open files the mean error was 0.5 and 1.6 points. The margin was set after this was known.

## Secondary, descriptive

The 5% target, a normal approximation with the target's mean and spread, the rate after a threshold reset, and the cases with the largest errors.

## Limits known in advance

- This is a test of thresholds between systems and operating ranges. It is not a test of detection, because there are no attacks.
- The prediction needs honest calibration readings of the target to get its error rates and bit numbers. It is therefore not a prediction without target data.
- The bit number absorbs any extra scatter of the hardware, so it is an effective number.
- Recordings of one system are not independent. Ten of the fourteen come from one system.
- None of the systems runs BKM07 or E91. The systems use decoy-state BB84 and, according to the README, the coherent one-way protocol.

## Rules

- All recordings are reported. One with too few readings is listed as such.
- The analysis is run once. If a file cannot be read because of column names or units, only the reading code is changed, and the change is recorded below.

## Changes

None before or during the planned run. No reading code was changed.

## Added after the run, 2 January 2027

**Result of the planned run: not passed.** Only 3 of 14 recordings had an informative case. Mean error 17.1 points, upper limit 60.8, largest single error 47.0. The other recordings had too few readings per range or per attenuation.

**Flaw in the plan.** The ten coexistence files are sorted by QBER within each attenuation. The README does not say so. The planned first half is therefore the lowest half of the readings and the second half the highest, so calibration and test readings differ by construction. Time order is lost in these files, so they cannot show drift.

**Exploratory repeat** (`roadmap/h1_explore.py`, written after the run): random halves, 200 times. Variant A changes nothing else. Variant B also treats a recording as one range and accepts 8 readings per attenuation. These results do not replace the planned one. "Counted", the share of calibration readings above the threshold, was added as a competitor after the first exploratory output. The planned one-rate rule is a weak competitor here, because counting is possible wherever the formula can be calibrated.

| 1% target | Recordings | Formula | Counted | Normal | One rate |
|---|---:|---:|---:|---:|---:|
| A | 3 | 1.9 | 2.3 | 8.3 | 16.0 |
| B | 11 | 1.2 | 1.3 | 5.6 | 16.6 |

Mean absolute error in points. In B the upper limit for the formula is 1.5 points and the largest single error 2.6. The formula does not beat counting. The research system has one reading per attenuation and cannot be used.

**Correction to "Not opened".** The header and the first seven rows of the Clavis3 file were displayed during a check of the download. No analysis used them.
