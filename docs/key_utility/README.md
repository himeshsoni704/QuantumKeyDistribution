# How much legitimate output does a detector discard?

An alert can be expensive if the protocol would otherwise have generated a usable key. An alert on a block already rejected by the protocol costs no **additional** bits. This study measures that distinction under a hypothetical additional veto. It never changes the native acceptance rule or permits an output after a protocol rejection.

## Two independent analyses

1. Replay of existing V3 and V4 predictions for BB84, BKM07 and E91. Their key comparisons were all treated as public test observations. The saved files have no independent finite-key ledger. The default output reports honest alerts, withheld sessions and flagged test-comparison volume. Blank bit fields mean unavailable. A comparison, click or coincidence is not a secret bit.
2. A new **honest-only numerical control** for ideal single-photon BB84, with independent raw and test blocks. This measures the cost of optional monitors at fixed false-alarm targets. It cannot rank attack detection, certify devices or estimate the optical V4 models' actual secret throughput.

## Reproduce on Linux

Run from the new branch in a separate checkout. Leave V4 and its data unchanged. Use the previous environment with NumPy, SciPy, pandas, scikit-learn and pytest. No GPU or new optical data are required.

```bash
export QKD_PYTHON="$HOME/Documents/QuantumKeyDistribution/.venv-physics/bin/python"
bash run_key_utility.sh "$HOME/Documents/utility-01" "$HOME/Documents/qkd_three_v4" --wait
```

Use a fresh output path. The optional --wait waits for both full V3 and V4 summaries while the existing suite is active. The runner does not launch any previous experiment, and does not depend on V2 finishing. With only the output argument it runs just the new numerical control. The control writes ideal/by_seed.csv, pooled.csv and complete.json. If the suite was interrupted, run only the replay after both studies finish:

```bash
"$QKD_PYTHON" -m qkd_physics.key_utility --suite "$HOME/Documents/qkd_three_v4" --out "$HOME/Documents/replay-01"
```

For a single saved acquisition supply --data-root PATH and --v3 PATH and/or --v4 PATH instead of --suite. The directories need the protocol metadata, scores.csv, complete.json and held-out prediction archives from loss_pilot or gate_study. Results are per_dataset.csv, pooled.csv and complete.json. The actual calibration thresholds and strict greater-than rule are frozen. The replay verifies fingerprints, group IDs, test labels, measurement eligibility, counts, and reproduced false-alarm rates. A missing score on an unsupported session means held for review. The data include many repeated model evaluations on the same sessions. Never add all rows together as if they were independent observations.

### Optional independent length ledger

For a future acquisition with an independently accounted, disjoint key block, append --ledger PATH to the Python replay command. CSV header:

```csv
protocol,arrays_sha256,group,approved_bits,accounting_reference,separate_key_block
```

Provide one row per test session, including holds and rejected sessions. Use the acquisition digest and the protocol-prefixed group string stored by load_runs. approved_bits is the integer gross output approved before the optional monitor, zero for native aborts. accounting_reference identifies the applicable external implementation and analysis. separate_key_block must be yes. No keys, raw bits or reconciliation transcripts are accepted. The program verifies structure and matching only. An attestation cannot establish disjointness or validate an external proof. Never obtain this ledger by relabelling the public V3/V4 comparison counts. Keep the same ledger fixed for all models.

For honest session i, let L_i be approved bits before the optional veto. Lost bits sum L_i over alerts. Held bits sum L_i over abstentions. Retained bits sum L_i over scored sessions without an alert. These three parts must equal total approved output. A false abort is incremental only when the affected L_i is positive. The bit loss fraction divides lost bits by total approved output, and is undefined when that total is zero. The reported false-alarm rate divides honest alerts by scored honest sessions. Per-dataset intervals use exact binomial limits conditional on the fitted detector and frozen threshold.

## Saved V4 pilot replay

The original ten-window cohort 731 had 80 honest tests per protocol. We replayed 534 V3/V4 operating points across all source sets. At the 5% calibration target the learned within-protocol gate produced the following results.

| Protocol | Honest alerts | Actual false-alarm rate | Public comparisons in flagged sessions | Total honest public key comparisons |
|---|---:|---:|---:|---:|
| BB84 | 2 | 2.50% | 95 | 6,151 |
| BKM07 | 5 | 6.25% | 392 | 4,304 |
| E91 | 5 | 6.25% | 14,246 | 227,866 |

See [selected replay rows](replay_731.csv). The two identical alert counts have very different public measurement volumes. Different acquisition mechanisms preclude converting these volumes into a key-rate comparison. The full workstation results remain separate.

## Independent ideal BB84 control

Source: [Tomamichel, Lim, Gisin and Renner, Tight finite-key analysis for quantum cryptography, Nature Communications 3, 634 (2012)](https://doi.org/10.1038/ncomms1631), [Table I and Eq. (2)](https://arxiv.org/pdf/1103.4130). This is a numerical application of the fixed-length expression. Assume preparation quality one, basis-independent detection, memoryless measurements and authenticated public communication. Condition on n raw X-basis bits and k separate public Z-basis bits. The simulation samples only public test counts. It assumes successful reconciliation and verification within the selected leakage budget. It does not implement sifting, error correction, authentication, verification or privacy amplification. No security guarantee follows. The gross budget omits authentication consumption and cannot be converted to bits per second.

With predeclared tolerance Q = 0.04, secrecy parameter 1e−10 and correctness parameter 1e−12, use

$$
\mu=\sqrt{\frac{n+k}{nk}\frac{k+1}{k}\ln\frac{4}{\epsilon_{sec}}},\quad
\ell=\max\left(0,\left\lfloor n[1-h_2(\min(1/2,Q+\mu))]-\lambda_{EC}-\log_2\frac{2}{\epsilon_{sec}^2\epsilon_{cor}}\right\rfloor\right).
$$

Here h₂ is binary entropy in bits. The illustrative fixed reconciliation cap is λ_EC = ceil(1.15 n h₂(Q)). The public error rate exceeding Q forces zero output. The detector cannot affect the length formula. This example's assumptions do not transfer to weak coherent pulses, two-way BKM07 or entanglement-based E91.

Each of five random seeds uses 1,000 training, 1,000 independent calibration and 2,000 held-out honest samples per condition and block design. The error probability is uniform across sessions from 1% to 3.5% for training, calibration and ordinary tests, and 2% to 5% for shifted tests. Ten equal test windows have independent binomial counts conditional on this probability. Monitors use the total error fraction, peak window error, or an Isolation Forest trained on the total, window standard deviation, peak and mean absolute adjacent change. Each uses a frozen rank cutoff ceil((m+1)(1−alpha)) on m honest calibration scores. The same test sessions are shared by monitors. The nominal 1% and 5% rates are calibration targets.

### Example using 20,000 sifted comparisons with 10% for testing

Here k = 2,000 and n = 18,000. The statistical margin is 0.1164864, the leakage cap is 5,016 bits and the planned output per accepted block is 1,611 bits. At a 5% false-alarm target, 68 of 10,000 ordinary honest blocks fail the native test and 3,138 of 10,000 shifted blocks fail. The baseline ordinary gross budget is 9,932 × 1,611 = 16,000,452 bits.

| Condition | Monitor | Honest alerts | Additional aborts | Planned output lost | Planned bits retained |
|---|---|---:|---:|---:|---:|
| Ordinary | Pooled QBER | 420 | 352 | 3.54% | 15,433,380 |
| Ordinary | Peak error | 339 | 296 | 2.98% | 15,523,596 |
| Ordinary | Isolation Forest | 492 | 441 | 4.44% | 15,290,001 |
| Shifted | Pooled QBER | 4,622 | 1,484 | 21.63% | 8,663,958 |
| Shifted | Peak error | 3,148 | 770 | 11.22% | 9,814,212 |
| Shifted | Isolation Forest | 3,548 | 710 | 10.35% | 9,910,872 |

Under shifted conditions the peak monitor raises fewer alarms than the forest, yet discards more planned bits. Different alerts overlap with native rejections. This is why reporting only false alarms can misrank monitors by cost. All three are compared on honest observations only. There is no evidence here about which detector provides the best trade-off with detection recall.

With 2,000 total sifted observations this particular fixed-length bound returned zero at all three disclosure fractions. A zero value means the chosen assumptions and formula yield no positive budget. It is neither an impossibility result nor a measurement of any previous QKD run. See [all 108 aggregated operating points](ideal_pooled.csv) and [run parameters](ideal_parameters.json). Results are exploratory. Generalisation beyond this simulation requires protocol-specific accounting, real channel data and independent validation.
