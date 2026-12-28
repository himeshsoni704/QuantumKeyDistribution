# Reproducing the results

There are three levels. Each one checks more and costs more.

| Level | Command | Time |
|---|---|---|
| 1. Paper from archived results | `python -m paper.reproduce` | about 2 minutes |
| 2. Code works end to end | `python -m experiments.run STAGE --root smoke --smoke` | 1 to 5 minutes per stage |
| 3. Experiments from the seed | `python -m experiments.run STAGE --root runs` | see below |

Times are from a Linux machine with four CPU cores and no GPU.

## Environment

- Python 3.13 with the pinned packages in `requirements.txt`. These are the versions of the archived Study 2 run. The pins have been tested on Linux x86-64 only.
- A GPU is not needed. The archived label-budget experiment used CUDA. Study 2 ran on CPU.
- Set `OMP_NUM_THREADS=1` when several processes run side by side.
- `xgboost` and `shap` were installed in the original environment. No code path used by the paper needs them.
- Figure 1 is a TikZ drawing. Compiling `paper/fig1_design.tex` needs a LaTeX installation.

## Experiments

`python -m roadmap.run_all` runs all stages below after the follow-up experiments, see [RUN_ALL.md](RUN_ALL.md).

`python -m experiments.run STAGE --root runs --dry-run` prints the exact commands.

| Stage | Seeds | Settings | Paper |
|---|---|---|---|
| `data` | data 20260913 | 2,000 key bits, 50 windows, 8,400 sessions | all of Study 1 |
| `short` | data 2026120103, 2026120104 | 64 key bits, 4,560 sessions | Fig. 4b, Table S2 |
| `zero_shot` | training 0 to 4 | six detectors | Fig. 2, Tables S3, S5 |
| `qber` | training 0 to 4 | QBER rule | Section 3.1, Table S7 |
| `repairs` | training 0 to 4 | nine detector configurations, three procedures | Fig. 5, Table S7 |
| `architectures` | training 0 to 4 | `configs/cross_protocol_paper.json` | Table S4 |
| `replication` | data 2026112101 to 03 and 2026112401 to 03, training 0 to 4 | three detectors, 300 honest test sessions | Table S6 |
| `study2` | data 841 to 845, training 11 | `configs/physics/three_studies.json` | Figs. 4c, 6, 7, S1, Tables 2, S8 |
| `label_budget` | training 0 to 4 | `configs/physics/evidence.json` | Fig. S2, exploratory |

All detectors of Study 1 use AdamW with learning rate 0.001, batch size 32, at most 100 epochs, patience 10 and a target false-alarm rate of 5%. Study 2 uses at most 100 epochs and targets of 1% and 5%.

`zero_shot`, `qber`, `repairs`, `architectures` and `label_budget` need the output of `data`. `replication` needs `data` for the simulator settings. `short` and `study2` stand alone. The first run of `replication` also trains BB84 controls that the paper does not use.

The launcher leaves out regimes that the paper does not report, such as few-shot training in Study 1. The archived runs contained them.

A finished step leaves a file `NAME.done` next to its output folder and is skipped on the next call. An interrupted Study 1 stage continues where it stopped. An interrupted Study 2 step starts again, and its half-written folder is renamed to `NAME.interrupted1`.

### Measured cost

Only these parts were timed for this release, each on one core:

- Study 2, one dataset: about 15 minutes to simulate, 40 seconds for the monitors, 2 minutes for the gated fusion. The five datasets are independent.
- Study 1 data: about 3 seconds per BB84 or BKM07 session, so one to two hours on four cores for all 8,400 sessions. E91 is much faster. Long BB84 and BKM07 sessions need up to 4 GB of memory per worker, so use `--workers 2` on a machine with 16 GB.

Training the Study 1 detectors again at full size was not done for this release, so no time is given.

## Expected agreement

`python -m experiments.compare --root runs` prints the largest differences to the archive.

- **Data.** With the pinned versions the simulated Study 1 arrays should be identical byte for byte. This was confirmed for all of E91 and, through the session features, for 973 BKM07 and 320 BB84 sessions. `experiments.generate_study1` compares their SHA-256 values with `results/archived_hashes.json` and fails if they differ.
- **Study 2.** Dataset 841 was regenerated and evaluated on a different machine for this release. The QBER rule, the fixed-reference monitors and the scan monitor gave the archived recall, false-alarm rate, AUC and threshold exactly. The two learned forecasts shown in the ablation gave the archived recall and false-alarm rate exactly and AUC within 0.0001. Other learned variants in the output differed by up to two sessions in 300.
- **Study 1 detectors.** The archived models were not kept. Neural networks trained on other hardware will differ slightly. A shift by one honest test session changes the false-alarm rate by 3.3 points.

## Tests

```bash
python -m pytest                       # everything
python -m pytest tests/test_paper.py   # paper numbers and simulator only
```

The tests write to temporary folders and leave `results/` unchanged.
