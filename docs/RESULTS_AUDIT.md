# QKD cross-protocol transfer: independent results audit
**Audit:** 2026-12-07 · **Original source:** `codex/standalone-qkd-dl@d9dccf8dc21a266202360bde714585786a00b8b6` · **Input evidence:** original workstation archive `qkd_results_audit_20261207_181014.zip` / `(1).zip` supplied by the researcher. **Status: retrospective descriptive, not new training or physics confirmation.**

## Data provenance and completeness

Source archive `audit/git_state.json` identifies the original workstation at `/home/himesh/Documents/QuantumKeyDistribution`, on `codex/standalone-qkd-dl` with exact SHA `d9dccf8`. The archived source `qkd_transfer/data.py` and `qkd_transfer/experiments.py` have Git blob hashes matching the original GitHub source.

The archive's `audit/collection_summary.json` and `audit/file_inventory.csv` establish:

| Output root | Total original files | Checkpoint files | Candidate completion markers | Files included in ZIP | Critical caveat |
|---|---:|---:|---:|---:|---|
| `out_transfer_final` | 24,756 | **2,245** | **330** | 2,340 | checkpoint *contents* omitted; included subset chiefly `full_features`; other stages audited via later saved review |
| `out_full_new` | 24,288 | 2,260 | 0 | 13,622 | full data arrays and most model contents not included |
| `out_full_20261113` | 2,042 | 0 | 0 | 1,021 | archive exposes BB84 partial data only; **not a completed three-protocol training dataset** |
| `out_followup_20261121` | 23,612 | 820 | 9 | 5,135 | includes `saved_review/all_saved_evaluations.csv` and primary/follow-up confirmation tables |
| `out_bkm07_e91_confirmation_20261124` | 12,013 | 180 | 6 | 1,234 | includes three-dataset confirmation summaries and per-dataset predictions/metadata |
| `out_followup_validation_20261121_failed` | 4 | 0 | 0 | 2 | failed validation is not a scientific negative experiment |

**Checkpoint filenames are not evidence of successful training**. `audit/checkpoint_hashes.csv` inventories 5,505 checkpoint paths/hashes, but model checkpoint bytes were deliberately omitted. The collected ZIP is capped at 512 MiB of included result bytes and excludes many files; there is no evidence that every original checkpoint successfully reloads. Candidate completion files require content verification.

The follow-up `saved_review/coverage.json` lists five stages, **3,675 saved test evaluation rows**, **990 threshold adaptation evaluations** and an empty skipped-file list in that review. Per-stage counts: primary 1,350; qber 75; representations 1,470; full_features 480; support 300. Those rows reuse 5 model fit seeds and shared simulated test sessions; they are **not** 3,675 independent physical replications. The review CSV provides a comprehensive *historical* leaderboard when stage-level raw ZIP files are missing.

**Independent verification performed:** re-evaluated all **297** included `full_features/**/metrics.json` with matching `predictions.npz` using the **original `qkd_transfer.evaluation.metrics`** function, confirming AUROC, average precision, accuracy, macro-F1, recall, honest FAR, Brier and 10-bin ECE to absolute 1e-8 for all 297. No mismatches. This validates saved arithmetic, not original physical correctness.

## Original evaluation contract

Source `qkd_transfer/data.py`: run × window × feature numerator/denominator, session-group disjointness, exact duplicate observation audit, unique group per session, splits train / val / cal_A / cal_B / test and possibly stress. Labels are `honest=0`, attack categories positive; binary `label != 0` includes unknown attack `-1` as attacked rather than honest.

Source `qkd_transfer/features.py`:
- `qber`: mean of valid key-disagreement windows;
- `common`: `qber_key`, adjacent delta and absolute adjacent delta; T consecutive windows;
- `common_support`: common + `log1p` denominator;
- `full`: all original observable rates except corrected BKM07 duplicate `qber_zsr`;
- `specific`: full minus `qber_key`.

**Full and specific are not strict portable zero-shot features**; missing features differ by protocol. `Preprocessor` uses source train / source honest train for `standard` / `honest`; `raw` does not center or scale. Do not relabel full-feature results as one shared information budget.

Training in `qkd_transfer/experiments.py`: 5 seeds 0…4, 100-epoch cap, patience 10, batch size 32; 1,000 group bootstrap resamples. The original `run_full.sh` explicitly organizes primary, qber, representations, full_features, support. `run_transfer_study.py` supports within, strict zero-shot, few-shot, LOPO, joint and honest reference. Temperature scaling uses labeled `cal_A`; threshold uses honest-only `cal_B`. **A nominal 5-per-class few-shot budget does not count validation and calibration labels**. All five fit seeds reuse the same target test sessions, so seed SD is not an independent dataset CI.

**Version barrier:** `AUDIT_FIXES.md` records a BKM07 SIFT-bit bookkeeping correction applied *after* the committed standalone training. Every historical BKM07 number here is therefore pre-correction, even when source/result JSON arithmetic matches. The corrected simulator must be evaluated on new data in a separate output root.

## Primary stage: within-protocol full leaderboard

All rows: common schema, standard normalization, one within-source test population per protocol, five model seeds. Values are **mean ± sample SD across fit seeds for AUROC** and mean of each original recorded operating-point metric. AUROC ranks *binary honest vs attacked*. AUPRC below is average precision, not trapezoidal PR area. For all rows use archived `saved_review/all_saved_evaluations.csv`.

| Target | Rank by AUROC | Model | AUROC mean ± SD | Average precision | Macro-F1 | Attack recall | Honest FAR |
|---|---:|---|---|---:|---:|---:|---:|
| BB84 | 1 | MLP | .594 ± .003 | .877 | .338 | .175 | .000 |
| BB84 | 2 | JEPA-LSTM | .585 ± .006 | .877 | .349 | .190 | .007 |
| BB84 | 3 | AE-LSTM | .582 ± .006 | .879 | .340 | .178 | .000 |
| BB84 | 4 | Logistic | .576 ± .000 | .872 | .346 | .192 | .033 |
| BB84 | 5 | Boosting | .538 ± .000 | .847 | .353 | .217 | .100 |
| BB84 | 6 | RF | .523 ± .015 | .842 | .316 | .172 | .100 |
| BKM07 | 1 | Boosting | .869 ± .000 | .946 | .795 | .717 | .033 |
| BKM07 | 2 | MLP | .866 ± .002 | .945 | .797 | .720 | .033 |
| BKM07 | 3 | Logistic | .857 ± .000 | .941 | .838 | .783 | .033 |
| BKM07 | 4 | RF | .853 ± .004 | .937 | .810 | .740 | .033 |
| BKM07 | 5 | JEPA-LSTM | .850 ± .007 | .937 | .747 | .660 | .067 |
| BKM07 | 6 | AE-LSTM | .847 ± .004 | .937 | .766 | .683 | .053 |
| E91 | 1 | RF | .749 ± .010 | .906 | .494 | .351 | .073 |
| E91 | 2 | AE-LSTM | .712 ± .002 | .894 | .509 | .364 | .053 |
| E91 | 3 | JEPA-LSTM | .709 ± .003 | .891 | .506 | .364 | .067 |
| E91 | 4 | Boosting | .703 ± .000 | .891 | .483 | .322 | .033 |
| E91 | 5 | Logistic | .696 ± .000 | .886 | .458 | .311 | .100 |
| E91 | 6 | MLP | .660 ± .005 | .881 | .507 | .344 | .007 |

**Operational contrast:** BKM07 Logistic has *lower ranking AUROC than Boosting*, yet higher attack recall (.783 vs .717) at equal observed FAR (.033) at their original fitted thresholds. For E91 RF has best ranking, but its observed FAR .073 exceeds the nominal .05 target; E91 Boosting and MLP represent different recall/FAR trade-offs. A fixed 5% target is **not** a guaranteed achieved FAR when honest test n=30.

**QBER-only comparison:** BB84 AUROC .580, recall .175, FAR .033; BKM07 .865, .717, .033; E91 .711, .378, .000. QBER is competitive for several conditions. High raw average precision values partly reflect high attack prevalence (BB84 80%, BKM07 66.7%, E91 75% attacked), not deployment prevalence.

## Strict zero-shot: all six directional best-AUROC models

Original primary common/standard stage; *source threshold is frozen*, no target calibration or labels.

| Source → Target | Best ranker | AUROC | Recall | Honest FAR | Assessment |
|---|---|---:|---:|---:|---|
| BB84 → BKM07 | MLP | .866 | 1.000 | **1.000** | unusable at frozen threshold despite ranking |
| BB84 → E91 | MLP | .716 | .642 | **.367** | severe false alarms |
| BKM07 → BB84 | Boosting | .665 | .108 | .000 | misses most attacks |
| BKM07 → E91 | Logistic | .716 | .333 | .000 | moderate discrimination, conservative decision |
| E91 → BB84 | AE-LSTM | .585 | .115 | .000 | near-chance ranking |
| E91 → BKM07 | MLP | .851 | .697 | .053 | promising ranking, FAR slightly high |

These are **best of six models per direction selected retrospectively on the test archive**. Not an unbiased model-selection protocol. Complete other-model ranks are in the saved review CSV, not inferred from this top-one table.

## Threshold transfer diagnosis (historical 990 paired evaluations)

Original `saved_review/threshold_adaptation.csv`, mean over primary MLP/Logistic/AE/JEPA model-seed comparisons; target *honest-only* `cal_B` threshold adaptation is **not strict zero-shot**.

| Source → Target | Source FAR | Target-honest FAR | Source recall | Adapted recall | AUROC |
|---|---:|---:|---:|---:|---:|
| BB84 → BKM07 | .972 | .052 | .995 | .619 | .834 |
| BB84 → E91 | .373 | .047 | .631 | .342 | .710 |
| BKM07 → BB84 | .000 | .023 | .100 | .176 | .591 |
| BKM07 → E91 | .008 | .032 | .317 | .364 | .712 |
| E91 → BB84 | .000 | .002 | .112 | .170 | .566 |
| E91 → BKM07 | .103 | .050 | .692 | .606 | .831 |

For a fixed score, AUROC cannot change under threshold movement. The archived review correctly leaves it unchanged. Threshold adaptation cannot rescue low BB84 discrimination.

## LOPO (train on two, evaluate on third) best AUROC

| Held-out protocol | Best ranker | AUROC | Recall | FAR |
|---|---|---:|---:|---:|
| BB84 | MLP | .586 | .108 | .000 |
| BKM07 | MLP | .849 | .830 | **.353** |
| E91 | RF | .724 | .351 | .020 |

The BKM07 LOPO ranker has unacceptable false alarms; compare matched-FAR, not AUROC alone. No one tested universal detector is a proven reliable 5%-FAR solution.

## Joint three-protocol binary training, best AUROC

| Target | Best ranker | AUROC | Recall | FAR |
|---|---|---:|---:|---:|
| BB84 | MLP | .550 | .108 | .000 |
| BKM07 | Boosting | .865 | .733 | .067 |
| E91 | RF | .738 | .333 | .047 |

A single pooled model did **not** recover BB84 reliability. Pooled calibration reflects pooled honest conditions and can underprotect individual protocols. A universal inference backend with **protocol-aware adapters and calibration** is more plausible than erasing protocol identity.

## Few-shot adaptation and negative transfer

In the original primary stage label budgets were `5,20,100,-1` **per original simulator class**, in addition to any separate original validation/calibration exposure. `0` means strict zero-shot. Comparison is **head-only or partial source initialization versus matched target scratch** on the same fit seed and target sessions.

- Across **144 source→target × model × budget × adaptation-method group means**, **67.4%** had a **negative macro-F1 transfer gain**. These are correlated, multiple exploratory comparisons, not independent hypothesis tests.
- Best mean BKM07→E91 at 5-per-class in the original historical grid: JEPA-LSTM **head-only +.0924 macro-F1**, AUROC +.0553 vs matched scratch, honest FAR difference −.0200. The five-seed SD of the F1 gain was .102 — high uncertainty.
- BKM07→E91 AE-LSTM head-only at budget 5: +.070 F1 (SD .133), while some partial fine-tuning arms were worse than scratch.
- For BB84, even the strongest selected mean improvements were tiny; at all-available training labels the best source→BB84 group still showed **negative** macro-F1 gain.
- LoRA/PEFT does **not** appear in the original Python source; LOPO is *leave-one-protocol-out* and must not be confused with LoRA.

**Independent BKM07→E91 confirmations:** archived `out_bkm07_e91_confirmation_20261124/replication_summary.csv` includes **3 new simulator data seeds** and reports:
| Model | Head-only minus matched scratch macro-F1 | SD across 3 datasets | Positive datasets |
|---|---:|---:|---:|
| JEPA-LSTM | +.03517 | .02862 | 3/3 |
| AE-LSTM | +.02633 | .02906 | 3/3 |
| MLP | +.01003 | .00105 | 3/3 |

This supports a **small, positive and dataset-dependent** few-shot benefit for the preselected BKM07→E91 comparison. The published `replication_paired_intervals.csv` is a summary over **only 3 independent simulator datasets**, not definitive significance or validation under different real optical hardware. Also preserve earlier `out_followup_20261121` replication (JEPA +.01284, AE +.01062, MLP +.00349): two historical confirmation batches are *different datasets*, not one pooled experiment unless planned in advance.

## Additional schemas, representations and negative results

- Primary stage: common = key QBER plus adjacent temporal changes. Rate calculations can differ from a pooled physical counts statistic.
- `common_support` improves some cross-protocol AUROC slightly, but **BB84→BKM07 MLP remains 100% FAR**. Support can encode protocol/measurement budget as well as error certainty.
- `full_features` within-only: BB84 Logistic full **AUROC .645**, recall .200, FAR .033; BKM07 MLP specific **.958**, recall .867, FAR .033; E91 MLP specific **.728**, recall .402, FAR .000. These are *different feature scopes* and are **not strict zero-shot values**.
- Representation ablations: BB84 AE-LSTM raw/combined reached .597 within AUROC; BKM07 MLP honest/raw .869; E91 RF ~.749 across raw/standard/honest. This is not convincing evidence that AE/JEPA universal representations outperform simple models.
- The original per-attack report shows BB84 PNS, blocking and loss manipulation recall near zero at low observed FAR even for full-feature ML/DL. A more complex detector cannot recover information truly absent from measured observations.

## Missing/unverified and methodological blockers

1. Most `out_transfer_final/primary` original checkpoint **bytes** and per-model prediction files were not included in the ZIP; review aggregate results exist and its saved `coverage.json` lists no skipped evaluations. The 297 accessible `full_features` evaluations were independently rescored, not all 3,675.
2. `out_full_20261113` is incomplete in this archive: BB84 partial data only and not a full three-protocol final output.
3. Several original result files (full primary `summary.csv`, `transfer_gaps.csv`, `negative_transfer.json`, `paired_gains.csv`, `label_efficiency.csv`) were inventoried historically but not included in ZIP. Their aggregations can be reconstructed descriptively from `saved_review/all_saved_evaluations.csv` where relevant; original bootstrap intervals cannot be recovered from seed averages.
4. Baseline and transfer models share test sessions; seed mean±SD is conditional on those sessions. Multiple-comparison correction and independent channel seeds are required for a prespecified confirmatory claim.
5. For strict LOPO and zero-shot, no unseen target adapter may be trained on target labels, and a model cannot quietly consume protocol-specific observables unavailable on the new target.
6. The original E91 default optical loss/detector model is simplified; the BKM07 SIFT bookkeeping revision is not represented by old saved metrics. No cryptographic finite-key proof is implemented.
7. Session-based 50-window representations aggregate a *completed run*; prefix scores are not pre-intervention alarms. Model cost/latency for every transfer fit is not consistently present in the review table; inspect individual `training.json` and actual hardware benchmarks before deployment claims.
8. Exact source compatibility for a future new run must use `qkd_transfer/data.load_runs` and archived config/hashes; do not overwrite historical output roots.

## Reproduction commands (read-only audit)

```bash
git switch research/cross-protocol-robust-20261207
python -m unittest discover -s tests -p test_transfer_study.py -v
# On the original workstation, with real arrays:
python run_transfer_study.py report --data-root out_full_new --out out_transfer_final/primary
python run_transfer_study.py report --data-root out_full_new --out out_transfer_final/full_features
# Never change an archived model's simulator revision, preprocessing or threshold!
```

**Source citations:**
- [Original transfer implementation](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/experiments.py)
- [Evaluation/calibration code](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/qkd_transfer/evaluation.py)
- [Saved-output review methodology](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/tools/qkd_followup.py)
- [Original BKM07 correction notice](https://github.com/himeshsoni704/QuantumKeyDistribution/blob/d9dccf8dc21a266202360bde714585786a00b8b6/AUDIT_FIXES.md)
