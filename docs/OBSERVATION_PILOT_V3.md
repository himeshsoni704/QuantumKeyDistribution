# Reduced measurement-observability pilot (9 December 2026)

This additive branch preserves the original matrix and v0.2. An independent local CPU pilot executed 4,500 simulated sessions, 50 windows each, with 1,536 held-out sessions, one seed per protocol, and 108 result rows (36 model/schema configurations x 3 subsets). The labels are honest, deliberately observable synthetic disturbance, and a deliberately observationally identical control. These are **not** validated attack scenarios or experimental hardware data. No original workstation job was started.

| Protocol | QBER disturbance AUROC | Full logistic AUROC | MLP BCE shift AUROC | MLP physics shift AUROC |
|---|---:|---:|---:|---:|
| BB84 | .708 | .947 | .803 | .805 |
| BKM07 | .502 | .999 | .989 | .993 |
| E91 | .513 | .991 | .975 | .977 |

Full logistic null-control AUCs: .442, .504, .444 respectively. Shifted CNN false alarm at source nominal 5%: BB84 .170 to .117, BKM07 .232 to .042, E91 .143 to .071. These are not matched achieved-FAR comparisons. Paired test-session bootstrap (500 resamples) for shifted MLP delta AUROC: BB84 .0023 [-.0017,.0065]; BKM07 .0048 [.0007,.0098]; E91 .0011 [-.0068,.0089]. No multiplicity correction or independent seed replication yet.

Separate count halves allow auxiliary prediction from observed counts only, with BCE + 0.3 honest-only per-opportunity multinomial NLL. Checks passed: BB84 independent Poisson gain sum, BKM07 binary flip enumeration, E91 independent density matrix Born-rule calculation for ideal Werner state, head normalization and finite gradients. These do not verify a complete simulator. The BKM07 joint SIFT comparisons assume disclosed and aligned test bits. E91 arm losses are independent and outcome insensitive. The BB84 pooled signal QBER uses both bases. Noise shifts and disturbance strengths are designed toy settings, not fitted to public experimental data.

The probability heads are committed here. The complete locally executed pilot, generated NPZs, metrics, diagnostics and checkpoints are in the separately delivered archive; they are not committed to this branch. The full corrected attack-labelled simulator, public-data validation, original 40-stage completion, all architectures, transfer benchmarks and independent data seeds remain outstanding. No security proof or operational alarm guarantee is implied.

References: https://doi.org/10.1103/PhysRevA.72.012326 ; https://doi.org/10.1103/PhysRevLett.99.140501 ; https://doi.org/10.1103/PhysRevLett.67.661 ; https://doi.org/10.1038/s41586-022-04941-5 .
