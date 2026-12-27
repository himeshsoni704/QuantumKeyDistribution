# Origin of the code and results

## Code

The branch starts at `main` (`fb3c94a`). The files below come from the project history with unchanged content. `results/frozen_code.sha256` lists their SHA-256 values and `tests/test_paper.py` checks them.

| Files | Commit |
|---|---|
| `qkd_pipeline.py`, `run_transfer_study.py`, `qkd_transfer/`, `qkd_cross_protocol/` | `1a1587a` |
| `tools/qkd_followup.py` | `78ab8f8` |
| `qkd_physics/`, `configs/physics/` | `72d057c` |
| `configs/cross_protocol_full.json`, `configs/cross_protocol_smoke.json` | `9686e24` |

The older tests come from the same commits. `paper/`, `experiments/`, `docs/`, `tests/test_paper.py` and `configs/cross_protocol_paper.json` were written for this release.

Older notebooks, scripts, reports and archives that are on `main` were removed from this branch only. They remain on `main` and in the history.

## Which code produced which archived run

The archived runs recorded hashes of their source files. The project developed between runs, so not every run used exactly the commit above.

| Run | Recorded code | Difference to this release |
|---|---|---|
| Study 1 data | `qkd_pipeline.py` with SHA-256 `b75d199c…` | none |
| Zero-shot detectors, leave-one-protocol-out | `qkd_transfer` as in `b49bf2e` to `9686e24` | later version adds options only |
| Nine configurations and both repairs | `qkd_transfer` as in `1a1587a` | none in the package, see below |
| Further architectures | runner as in `9686e24`, same models | later version adds options only |
| Replication, seeds 20261121xx | `d9dccf8` | later version adds the focused mode |
| Replication, seeds 20261124xx | `78ab8f8` | none |
| Study 2 and label budget | `72d057c` | none |

One hash is unexplained. The manifest of the suite with the nine configurations records a hash for `run_transfer_study.py` that matches no commit examined. The stage inside that suite recorded its own hash of the same file, and that one matches `1a1587a`.

## Left out

These exist in the project history and archives. They are not part of the paper.

- All BKM07 results from before 11 November 2026, because the generator overwrote the key bit, and all September results, which come from an earlier simulator.
- The V7 and V8 monitoring harness and the attacker optimisation that runs on it. Its false-alarm rate was 60.6% at nominal targets of 1% and 5%, because it was calibrated on a single honest session.
- A disclosure study whose metric files are missing.
- Anomaly scores from a latent predictor and a generative adversarial network trained on honest E91 sessions. They did not exceed the QBER rule at its operating point.
- Notebooks, reports, logs, trained models and exploratory output folders.
