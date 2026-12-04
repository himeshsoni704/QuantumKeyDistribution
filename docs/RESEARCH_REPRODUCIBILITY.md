# Research-grade QKD notebook for code review and paper writing

**Current canonical notebook:** [QKD_full_pipeline.ipynb](../QKD_full_pipeline.ipynb) (same content as [QKD_Paper_Review.ipynb](../QKD_Paper_Review.ipynb)). It contains 10 ordered research parts, 110 cells, original-code display and verbatim excerpts, all 22 historical CSVs, real recorded ML/DL and advanced-study analysis, separate historical pinned commands and paper claim boundaries. Start with [the practical paper-review guide](../audit/PAPER_REVIEW_GUIDE.md). Source-generated physics and models are NEVER rewritten in these notebook cells.

**Validate syntax and recorded results:** `python audit/validate_paper_notebook.py`. This check is not full notebook execution or corrected-physics QKD replication. New runs require matching original data/config and explicit opt-in. The original Codex 38-cell notebook remains preserved on branch `codex/qkd-full-pipeline-notebook` and earlier audit checkpoints remain in Git history.

# Reproducing the QKD experiments

**Updated audit notebook (2026-12-04):** Use the expanded `QKD_full_pipeline.ipynb` on branch `audit/scientific-verification-20261204`. It now includes the original branch experiment atlas, all source-backed ML/DL and advanced research sections, historical evidence restrictions, exact pinned revision links, and `audit/validate_notebook.py`. The former `codex/qkd-full-pipeline-notebook` is the 38-cell **original** preserved for comparison; it is not the expanded audit edition. Missing original datasets/checkpoints still block full scientific replay.


Start with [QKD_full_pipeline.ipynb](../QKD_full_pipeline.ipynb). It follows the existing code paths from generation through analysis and explains what each comparison measures. These experiments measure detector behavior under the recorded assumptions of simulated BB84, BKM07 and E91 links.

## Clean execution

    git clone https://github.com/himeshsoni704/QuantumKeyDistribution.git
    cd QuantumKeyDistribution
    git switch audit/scientific-verification-20261204
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-research-cpu.txt
    python audit/validate_notebook.py
    python -m jupyter lab QKD_full_pipeline.ipynb

Select the new environment as the kernel, then restart and run all cells. The notebook defaults to saved-results review. The CPU lock records the verification environment for Linux x86-64 and Python 3.12.14. The original requirements.txt records the earlier project environment. Exact replay of historical GPU training may require the original interpreter, hardware, library versions and saved configurations.

Set **QKD_PROJECT** to the directory containing historical results and **QKD_DATA** to the original simulator output root if they live outside the checkout. Set **OVERRIDES** in the notebook for an exact saved run. The notebook lists which result folders it selects and reads archived standalone and Claude summary CSVs from pinned Git objects. If the clone only fetched one branch, fetch the archival refs with:

    git fetch origin codex/standalone-qkd-dl claude/wonderful-meitner-16r3p0

## Experiment and source map

| Branch at audited revision | Entry point | What it covers |
|---|---|---|
| [main](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/c09d8b5a9a37811ecae8059ee59ed5cbdd9ec644) | qkd.py, qkd_ml_v3.py, Quantumkey_Draft.ipynb, qkd_ml_v2.1.ipynb, Draft 2, final draft and changed (1).ipynb | Early simulations, QBER, classical ML, leakage checks and revised DL experiments. The tracked qkd_run.log, PDF and regularization review files are historical evidence. |
| [Claude experiment archive](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/bb540bcfe786398a48a8c1b2de3dc81eae1182c5) | changed.py, changed.ipynb, run_quick_test.py and RUN_INSTRUCTIONS.md | Legacy profile-based runner. Tracked outputs include QBER-matched comparisons, threshold calibration, ablations, noise and burst tests, detection delay, grouped and temporal DL, minimum detectable strength, SHAP and base-rate precision. |
| [v2_results](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/971018220304b69b5c47697386d8a7bf849a4868) | changed.py, changed.ipynb, run_quick_test.py and audit PDFs | Independent branch history. Its tracked dated log ends at a missing NumPy import. The tip has zero tracked CSV result tables. |
| [Standalone pipeline](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/d9dccf8dc21a266202360bde714585786a00b8b6) | qkd_pipeline.py, run_research.sh and qkd_shift_audit.py | Generation, grouped splits, baselines, AE/JEPA/hybrid detectors, temporal backbones, feature and latent ablations, diagnosis, transfer, joint and compact models. Original summary tables live in out/tables. |
| [BKM07 → E91 confirmation](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/78ab8f8fa56b5263f90f54795b81f23a244e2c63) | run_full.sh, run_transfer_study.py and tools/qkd_followup.py | Five transfer grids, honest-target calibration, paired few-shot comparison and focused independent replication workflow. Completion of independent replication is unverified. |
| [JEPA anomaly](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/61b44e767d1bdc0e37ec647151d5bcccf5d22cd9) | run_jepa_anomaly.py | Honest-only random/block JEPA, prediction errors and Isolation Forest. |
| [JEPA and GAN](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/956f1ab385aa5fcab3947832125ceee2c53ec365) | run_jepa_anomaly.py | Masked raw and frozen-JEPA GAN comparisons. |
| [Detector screen](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/3c8714e1069fd055cfbda9fc7499521600527b8c) | run_detector_smoke.py | 17 configurations under within, frozen transfer and pooled evaluation. |
| [Physics monitor](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/f74b2c6b74b725efa2e98fa90eae6cd0eceed125) | run_physics_monitor.py and qkd_transfer/physics_monitor.py | Native counts and calibration across protocols. |
| [Staged physics pilot](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/b2b1db3de00a2aaa427374c7a7cbd31befa1d459) | run_physics_pilot.py | Provenance, paired evaluation, AC-GAN replay, coverage and verification. |
| [Observation collisions](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/6c017054d2faa6f52d16282ac6cf8621bf79e2e6) | run_observation_collisions.py | Match exact key-error counts and support. Test what native values add beyond measurement supports. |
| [Final BKM07 study](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/88a86dfc65e86f64ccd7e39168039fd93342ee3f) | run_bkm07_final.py | Frozen profile holdout, pooled CTRL comparator and primary sample criterion. |
| [Temporal controls](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/d8c16325480ba7362f323f2bed844f603d15c95f) | run_ctrl_temporal.py | Pooled, either-basis, peak-window and ordered/shuffled convolutional controls. |
| [Previous full notebook](https://github.com/himeshsoni704/QuantumKeyDistribution/tree/85f5f3ede8b55e43b06c4fee6046474ead185484) | QKD_full_pipeline.ipynb | Earlier guided analysis and workstation-derived summaries. |

Static parsing covered distinct Python and notebook files at the 14 audited branch tips. The file named qkd.ipynb contains Python notebook-building source. The legacy qkd_fixed.py raises a Python syntax error. Use the working source entries above for reproduction.

## Data and evaluation

The simulator saves window counts and supports in data/&lt;protocol&gt;/arrays.npz, session IDs and generator seeds in runs.csv, split indices in splits.json, generator configuration in config.json and evaluation-only channel and interception settings in eval_meta.json. Shared names are in data/feature_schema.json. Preserve the output root and metadata together. Use generator revisions, dataset hashes and split membership to verify each comparison.

Honest false-alarm rates use honest sessions as their denominator. Recall uses attacked sessions. Honest-target calibration uses data from the target domain. Frozen zero-shot applies the original threshold. Ranking metrics and alarm metrics measure different properties. Multiple model seeds on the same sessions quantify fitting variability. Separate simulator draws assess independent confirmation.

The archived branches contain summary tables and partial artifacts. The workstation’s original out_full_new, out_transfer_final and later prediction directories require a local copy to reproduce their exact numbers. The notebook labels transcribed results and reads actual predictions and metrics when supplied. The optional smoke workflow checks execution using smaller counts and a distinct seed.

## Validation

    python qkd_pipeline.py selftest
    python -m unittest discover -s tests -v
    python -m unittest test_research_extension -v

See [standalone pipeline](../QKD_PIPELINE_README.md), [research extensions](../RESEARCH_EXTENSION.md), [transfer](../TRANSFER_STUDY.md), [follow-up](../FOLLOWUP_STUDY.md), [anomaly detection](../JEPA_ANOMALY.md), [detector screen](../DETECTOR_SMOKE.md) and [physics monitoring](../PHYSICS_MONITOR.md) for original runner flags and settings.

For exact historical analysis, use the study’s recorded code and input revisions. The transfer analyzer checks them against the fitted study. For saved predictions without compatible checkpoints, use the [existing output review](SAVED_OUTPUT_REVIEW.md).

## Citation and archive status

Cite the exact Git commit and identify the generator revision and saved dataset separately. The audited branch tips have no declared software license. An archival DOI and license choice remain author decisions. This documentation follows the guide’s pattern of runnable analysis, pinned dependencies and traceable data. [Zubair Khalid, *Open Notebooks in Research*](https://www.zubairkhalid.com/blog/research-skills/open-notebooks-research)

## Legacy execution and full experiment runs

For an original legacy rerun, open a separate checkout of the pinned archive and follow its RUN_INSTRUCTIONS.md. The Claude branch’s quick profile calls run_quick_test.py. It runs the original sections in that revision, which can write data/ and plots/, so keep a separate working copy from the tracked archives. Its legacy classifier suite includes the CNN/LSTM/attention sequence detector and the later MLP, CNN1D, BiLSTM-attention and Transformer controls. The tracked grouped-CV, final DL, temporal and calibrated CSVs provide the inputs for reviewing those results.

For the current complete standalone tier, the original entry point is python qkd_pipeline.py all --out out_full. For the separate five-grid transfer study on pre-existing counts, the original command is bash run_full.sh /absolute/path/to/out_full_new /absolute/path/to/new_transfer_root run. Follow the linked study guides for the research hardware and isolated-shift runners. These full jobs have materially larger simulation or fit budgets than the notebook smoke configuration.
