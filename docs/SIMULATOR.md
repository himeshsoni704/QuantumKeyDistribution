# Simulator

`qkd_pipeline.py` simulates single sessions and samples every round. Study 1 calls it directly. Study 2 calls the same functions through `qkd_physics/diagnostics.py`, with a fixed number of rounds and attacks that start and stop.

## Physical model

**BB84.** Weak coherent pulses with mean photon numbers 0.48, 0.05 and 0, chosen with probabilities 0.70, 0.25 and 0.05. Fibre loss is 0.21 dB/km, receiver efficiency 0.045, background yield 1.7e-6 and misalignment error 0.033 (values of the GYS fibre experiment).

**BKM07.** Alice sends a qubit in Z or X. Bob measures and resends in Z (SIFT) or reflects (CTRL), each with probability 1/2. The key error compares the bit Bob keeps with Alice's measurement of the returned qubit. Resending and the return leg flip it independently, which gives `2e(1-e)`.

**E91.** Pairs in a Werner state of visibility V. Alice measures at 0, 22.5 and 45 degrees and Bob at 22.5, 45 and 67.5 degrees. Key bits come from the two aligned settings, so the key error is `(1-V)/2`.

## Settings of the two studies

| | Study 1 | Study 2 |
|---|---|---|
| Session length | 2,000 key bits (64 in the short sets) | 100,000 rounds |
| Error per step | 0.033 | uniform on 0.01 to 0.05 |
| Visibility | uniform on 0.85 to 0.99 | uniform on 0.88 to 0.99 |
| Distance | BB84 0 to 100 km, BKM07 0 to 15 km | 5 to 25 km |
| Drift | half of the sessions, amplitude up to 0.5 | none |
| Attack strength | log-uniform on 0.01 to 1 | 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6 or 1 |
| Attack duration | whole session | 1, 2, 5, 10, 25 or 50 of 50 windows |
| BKM07 receiver | efficiency on both legs, no dark counts | two-way optics, efficiency 0.2, dark counts |
| E91 receiver | no loss | efficiency 0.8, dark counts 1e-5 |

## Known simplifications

- **BKM07 receiver in Study 1.** The detection efficiency is applied on both legs, also to reflected photons that never reach Bob's detector. At 10 km a round in which Bob reflects gives a detection at Alice with probability 0.00077, instead of 0.0168 with two-way optics and the same efficiency. As fractions of all rounds these are 0.00039 and 0.0084. The key error is not affected, and the Study 1 detectors do not use this count.
- **Matched photon-number splitting.** The attack keeps Bob's click statistics unchanged only beyond about 14.1 km. Below that, it lowers the signal gain. Study 2 draws distances from 5 to 25 km, so both cases occur.
- **E91 fair sampling.** Lost pairs are ignored, so no device-independent statement is possible.
- **Extra depolarisation** in E91 is the same as a loss of visibility. It cannot be separated from honest noise and serves as a control.
- **Attacks** act on individual signals and do not adapt to the monitor. Detector-control, Trojan-horse and coherent attacks are not included.
- **Honest settings** are uniform random draws. They are not measured link data.

An earlier version of the BKM07 generator overwrote Bob's retained key bit. All datasets here were made after the correction of 11 November 2026.

## Checks

`python -m paper.simulator_checks` compares sampled gains, error rates and CHSH values with closed forms and prints the z score of each. `tests/test_paper.py` runs the same comparison with fewer rounds and regenerates five archived sessions.
