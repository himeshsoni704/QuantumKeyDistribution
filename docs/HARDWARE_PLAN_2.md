# Second plan for measured data: a threshold set before any honest reading

Date: 2 January 2027. The Git commit dates this version. The analysis is `roadmap/h1_advance.py` at the same commit. No QBER value of a target file had been displayed or analysed. Their headers and the columns other than QBER and key rate were read to write the code.

## Question

The use of the error formula is the time before honest readings of a new recording exist. Does a threshold computed from **earlier recordings** and the known attenuation settings give the intended false-alarm rate on a **later recording**?

## Data

Zenodo record 21792844 again.

- **Known recordings (open):** three runs of the Toshiba LE research system, and the full sweep of the Toshiba LE production system.
- **Targets (not opened):** the eight `characterisation_perturbation_*` files of the research system, about 104 readings at each of 9, 12 and 15 dB, and `characterisation_toshiba_production_25samples.csv`.
- In the perturbation files the attenuation jumps on purpose before the readings, with a pause of 20, 5, 2, 1 or 0 s, except in `baseline`. No attack is present.
- The file with 25 samples may share rows with the full sweep. Overlap is counted from attenuation and key rate. If more than 5% of its rows also occur in the full sweep, it is reported as not independent and leaves the primary outcome.

## Method

- Honest law of a system: `Q = (c/2 + e s) / (c + s)` with `s = 10^(-attenuation/10)`. It is equation (1) of the paper for weak pulses. The two constants are fitted to each known recording.
- The number of bits comes from the scatter between readings at neighbouring attenuations of the known recordings.
- The formula averages over the known recordings and over the attenuation settings of the target. The threshold for 5% and for 1% follows. **No QBER reading of the target is used.**
- A case is one attenuation of a perturbation file, or one range of 5 dB of the 25-sample file, with at least 50 readings.

## Outcomes

**Primary.** Undisturbed cases, that is `baseline` and the 25-sample file: absolute difference between the observed rate and the intended 5%. The threshold is good enough to start a link if the one-sided 95% upper limit of the mean is below 5 points. In the development on open files the mean was about 5 to 6 points, so a failure is a real possibility.

**Secondary.**

1. The same with other thresholds that need no target reading: the order-statistic threshold of the production system at the same attenuation (perturbation files), and the formula with one mean error rate.
2. Jumps of the attenuation: a 5% threshold measured on `baseline` at the same attenuation, used on the seven disturbed files. One-sided test per file that allows for the limited number of baseline readings, Holm over seven files.
3. The 1% target. About 104 readings per case cannot resolve it well.
4. The smallest intercept-resend attack that would be seen on measured noise. The attack is **added by calculation** to measured honest readings: a share `f` of attacked signals raises `Q` to `Q + f (1/2 - Q) / 2`. No measured attack data exist here. This part also uses the open files.

## Rules

One run. All cases are reported. Only reading code may change, and the change is recorded below. Sorting of readings by QBER is checked and reported, and no step depends on the order of the target readings.

## Changes

None before or during the run.

## Result, added after the run on 2 January 2027

**Primary outcome: not passed.** A threshold set in advance for 5% flagged 21.0, 28.6 and 15.2% of the honest `baseline` readings at 9, 12 and 15 dB. Mean error 16.6 points, upper limit 27.9. All rows of the 25-sample file occur in the full sweep, so it left the primary outcome by the rule above, and only three cases remain.

**Secondary.** The one-rate rule (17.2 points) and the threshold of the production system (17.5) were no better. A threshold measured on `baseline` kept its rate in all seven files with jumps of the attenuation: 1.6 to 6.1% at a 5% target, no Holm-adjusted p below 1. At the thresholds set in advance, an added intercept-resend attack would be seen in 90% of the readings from a share of about 2 to 3% at 9 to 15 dB. Those thresholds flag too many honest readings, so this is the favourable case.

**Why it failed (looked at afterwards).** The earlier runs predicted the mean error rate well: 2.03, 2.10 and 2.25% against 2.03, 2.20 and 2.21% measured. They did not predict the scatter. Their neighbouring readings imply about 13,500 bits per reading, the `baseline` readings 2,300 to 3,400, so the real scatter is about twice as wide. The files do not state the number of bits or the time per reading. With the scatter taken from `baseline`, the formula gives 7.7% on average over the seven other files (1.0 to 12.5%).
