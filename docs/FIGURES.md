# Figures and tables

`python -m paper.reproduce` writes all of them. Data files are in `build/data/`. The archived input is in `results/`.

| Item | Script | Data file | Archived input | Experiment stage |
|---|---|---|---|---|
| Fig. 1, design | `paper/fig1_design.tex` | none | none | none |
| Fig. 2, zero-shot transfer | `paper/figures.py` | `fig2_zero_shot` | `study1_runs` | `zero_shot` |
| Fig. 3, honest QBER | `paper/figures.py` | `fig3_honest_qber` | `study1_sessions` | `data` |
| Fig. 4a, error model | `paper/figures.py`, `paper/error_model.py` | `fig4_predicted_vs_observed` | `study1_sessions` | `data` |
| Fig. 4b, short sessions | same | `fig4_short_sessions` | `short_sessions` | `data`, `short` |
| Fig. 4c, Study 2 thresholds | same | `study2_thresholds` | `study2_runs` | `study2` |
| Fig. 5, repairs | `paper/figures.py` | `fig5_repairs` | `study1_runs` | `repairs` |
| Fig. 6, evidence transfer | `paper/figures.py` | `fig6_study2_runs` | `study2_runs` | `study2` |
| Fig. 7, contrasts | `paper/figures.py` | `fig7_contrasts` | `study2_runs` | `study2` |
| Fig. S1, attack families | `paper/figures.py` | `figS_attack_family` | `study2_runs` | `study2` |
| Fig. S2, label budget | `paper/figures.py` | `figS_label_budget` | `label_budget_gains` | `label_budget` |
| Table 1, settings | none, see `docs/SIMULATOR.md` | none | none | none |
| Table 2, `tab_paired` | `paper/tables.py` | `tab_study2_paired` | `study2_runs` | `study2` |
| Table 3, `tab_cal` | `paper/tables.py` | `tab_calibration_size` | closed form | none |
| Table S1, `s_model` | `paper/tables.py` | `fig4_predicted_vs_observed` | `study1_sessions` | `data` |
| Table S2, `s_short` | `paper/tables.py` | `fig4_short_sessions` | `short_sessions` | `short` |
| Table S3, `s_zero` | `paper/tables.py` | `fig2_by_model` | `study1_runs` | `zero_shot` |
| Table S4, `s_deep` | `paper/tables.py` | `tab_deep_transfer` | `study1_runs` | `architectures` |
| Table S5, `s_lopo` | `paper/tables.py` | `tab_lopo` | `study1_runs` | `zero_shot` |
| Table S6, `s_rep` | `paper/tables.py` | `tab_bkm07_e91_replication` | `study1_runs` | `replication` |
| Table S7, `s_stress` | `paper/tables.py` | `tab_stress` | `study1_runs` | `qber`, `repairs` |
| Table S8, `s_study2` | `paper/tables.py` | `tab_study2` | `study2_runs` | `study2` |

## Numbers in the text

| Claim | Script |
|---|---|
| All 111 quoted numbers | `paper/check_values.py` with `results/reported_values.csv` |
| Equations 1 to 5 | `paper/error_model.py` |
| QBER rule scaled over sessions, at most 8.5% false alarms | `paper/exploratory.py`, `session_scaling` |
| Expected gain as an input for BB84 | `paper/exploratory.py`, `expected_gain` |
| Gated fusion gives no gain | `paper/exploratory.py`, `gated_fusion` |
| Recall of a detector that knows the attack | `paper/information_limit.py` |
| Simulator against closed forms | `paper/simulator_checks.py` |
| Protocol can be recovered from detector states | `paper/exploratory.py`, `protocol_identity` |

The bootstrap intervals of the expected-gain analysis depend on the random draws. They differ from the printed ones by up to 0.003.

The archived probes of the Study 1 networks recover the protocol with a balanced accuracy of 0.56 to 0.69, where chance is 0.33. A perfect score appears only in output from an earlier simulator version that the paper excludes.
