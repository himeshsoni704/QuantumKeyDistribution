# Moving eavesdropping monitors between QKD protocols

Code and result tables for a study of eavesdropping monitors for quantum key distribution (QKD). A monitor is trained or calibrated on one protocol and used on another. The protocols are decoy-state BB84, the semi-quantum protocol BKM07 and E91. The manuscript is in preparation.

Everything here is simulated. The monitors raise alarms on unusual sessions. They do not bound an eavesdropper's information and give no security guarantee.

Release `1.0.0-rc1` on branch `paper/qkd-publication-release`. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for what has been verified and what is open.

## Quick start

Python 3.13 is needed. The archived runs used 3.13 with the pinned versions.

```bash
python3.13 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

python -m paper.reproduce     # figures, tables and quoted numbers, about 2 minutes
python -m pytest              # tests, about 2 minutes on one core
```

`paper.reproduce` starts from the archived result tables in `results/` and writes to `build/`:

```
build/data/          18 CSV files, one per figure panel or table
build/figures/       8 figures as PDF and PNG
build/tables/        10 LaTeX tables
build/exploratory/   exploratory analyses quoted in the discussion and supplement
```

The last step compares 119 numbers quoted in the paper with the rebuilt data. It should print `119 ok`.

## Running the experiments again

```bash
python -m experiments.run data --root runs --smoke      # small trial of any stage
python -m experiments.run study2 --root runs --dry-run  # show the commands
python -m experiments.run study2 --root runs
python -m experiments.compare --root runs               # new results against the archived ones
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) lists the stages, seeds, settings, hardware and expected agreement.

## Running all open experiments

```bash
python -m roadmap.run_all --trial   # tiny run of every part
python -m roadmap.run_all           # everything, can be stopped and continued
```

These are follow-up experiments. Their results are not in the paper. [docs/RUN_ALL.md](docs/RUN_ALL.md) explains the parts, the running time and the file to send back. [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) fixes the main analysis in advance.

## Contents

| Path | Contents |
|---|---|
| `paper/` | Error model, statistics, figures, tables and number check |
| `experiments/` | Data generation, launcher for all experiments, comparison with the archive |
| `roadmap/` | Follow-up experiments of the research roadmap and the program that runs everything |
| `qkd_pipeline.py` | Simulator of the three protocols and their attacks |
| `qkd_transfer/`, `run_transfer_study.py` | Study 1 detectors and transfer regimes |
| `qkd_cross_protocol/` | Further architectures and threshold reset |
| `qkd_physics/` | Study 2 and the label-budget experiment |
| `tools/qkd_followup.py` | Replication from BKM07 to E91 |
| `configs/` | Archived configurations |
| `results/` | Archived results, session features, reference values, hashes |
| `tests/` | Tests of the research code and of the paper's numbers |

- [docs/SIMULATOR.md](docs/SIMULATOR.md): physical model and its simplifications
- [docs/DATA.md](docs/DATA.md): data files, columns and how to generate the full data
- [docs/FIGURES.md](docs/FIGURES.md): which script and data produce each figure and table
- [docs/PROVENANCE.md](docs/PROVENANCE.md): origin of every file, and what was left out

The research code is kept exactly as it was run, so it contains options and defaults that the paper does not use. `experiments/run.py` selects the settings that count.

## Limitations

- Zero-shot transfer of the learned detectors was measured on one dataset per protocol with 30 honest test sessions. Only BKM07 to E91 was repeated on new data.
- Study 1 uses a simplified BKM07 receiver. Zero-shot transfer has not been measured with the corrected optics of Study 2.
- The error model covers the QBER rule. It was formulated after the false-alarm rates were known.
- Trained models and per-session scores of Study 1 were not archived. Their AUC values come from stored result tables.
- Attacks act on individual signals and do not adapt to the monitor. Detector-control, Trojan-horse and coherent attacks are not modelled.

## License

No license has been chosen yet, so the usual copyright rules apply.
