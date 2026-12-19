# QKD eavesdropping detection with machine learning

Can a classifier tell an eavesdropper from ordinary channel noise — and how
would we know it isn't just memorising the simulation? That is the question
this project is built around.

It simulates three quantum key distribution protocols — **BB84** (fully
quantum), **BKM07** (semi-quantum, round-trip), and **E91**
(entanglement-based, CHSH) — under several eavesdropping strategies, extracts
physically grounded features from each simulated session, and trains ML/DL
detectors to separate a secure channel from an attacked one. The classifiers
are standard; the work is in the discipline around them: a channel model
anchored to published experimental parameters, a leakage audit that runs
before any model is trusted, ablations that attribute performance to specific
feature groups, and generalisation tests across unseen attack intensities
and distances.

> **Status:** research code under active development; a paper is being
> written and the code is being organised. All results are from simulation —
> no quantum hardware, no security claim. Historical internal runs are
> labelled as such below and need re-confirmation on the current code before
> being quoted.

## Pipeline

```mermaid
flowchart LR
    A[Protocol + channel conditions + attack] --> B[Monte Carlo simulation<br/>BB84 / BKM07 / E91]
    B --> C[Session features<br/>QBER, decoy-state, temporal, CHSH]
    C --> D[8-test leakage audit]
    D --> E[ML classifiers + DL sequence model]
    E --> F[Ablations + generalisation tests<br/>unseen intensity / distance]
```

## What is implemented

- **Channel physics, not free knobs.** BB84/BKM07 use the Ma–Qi–Zhao–Lo
  decoy-state gain/QBER equations calibrated to the Gobby–Yuan–Shields fibre
  experiment, so honest QBER is flat (~3.3%) at short range and rises only at
  long range. BKM07 applies the model twice (forward + return leg).
- **E91 as a real density matrix.** Werner-state honest channel; attacks are
  CPTP maps sampled from the exact Born-rule distribution, so CHSH values
  cannot exceed the Tsirelson bound by construction.
- **Features per protocol:** aggregate error rates, decoy-state /
  photon-number estimators (the only way to see photon-number-splitting),
  temporal structure of the per-window error trace, and CHSH statistics.
- **Leakage audit (8 tests)** before training: single-feature AUC, class
  separation, nuisance-parameter parity across classes (KS test), shuffled-
  label and zero-strength controls that must collapse to AUC ≈ 0.50.
- **Models:** KNN, logistic regression, random forest, SVM-RBF,
  gradient boosting, isolation forest (secure-only), plus a PyTorch
  sequence model over event windows ([DL_README.md](DL_README.md)).
- **Evaluation that tries to break the model:** nested feature ablation
  (QBER-only → +aggregate → +temporal → +decoy) reporting per-class false-
  negative rate at a fixed false-positive budget; unseen-intensity,
  unseen-distance, and leave-one-cell-out generalisation splits;
  matched-QBER calibration so protocols are compared at equal honest QBER,
  not equal knob settings.
- **Reproducibility:** deterministic per-role RNG streams (`SeedBook`);
  two independent full runs were verified to diff identically except timing.

## Results — read the labels

There is no single headline number here, deliberately: a random-split AUC is
the weakest evidence in the repo. What the current code supports:

- The leakage audit catches real bugs — it found nuisance parameters being
  drawn independently per class (letting models classify the channel
  realisation, not the attack) and two seeding bugs that silently broke
  reproducibility. All three are fixed and documented in the notebooks.
- Detection difficulty is protocol-dependent: in historical internal
  full-feature runs (unpublished, pre-reorganisation), BKM07 was the most
  detectable protocol and BB84 the hardest, and a QBER-only baseline matched
  transferred neural models in a BKM07→E91 confirmation test — a reminder
  that extra model complexity has to earn its keep against a physics
  baseline. Treat these as internal observations to be re-run, not results.
- The DL revision executes and learns in controlled tests; a universal
  improvement over ML baselines has **not** been established
  ([DL_README.md](DL_README.md) §1, §11).

## Limitations

- Individual attacks only; coherent/collective attacks are stronger and not
  modelled.
- No finite-key composable security analysis; the BB84 secure-rate feature is
  an asymptotic quantity used as a channel-state feature, not a certificate.
- No detector-side attacks (blinding, efficiency mismatch) — a channel-level
  model cannot represent them.
- Dataset scale is kept small enough to run in minutes, so
  leave-one-cell-out confidence intervals are wide.

## Run it

Python 3.13 was used for the recorded runs; recent versions should work.

```bash
git clone https://github.com/himeshsoni704/QuantumKeyDistribution.git
cd QuantumKeyDistribution
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then open the notebooks top-to-bottom (expect several minutes, dominated by
dataset generation and tuning):

- `qkd_ml_v2.1.ipynb` — main ML pipeline: simulation, features, leakage
  audit, ablations, generalisation tests.
- `changed.py` — current DL implementation; see [DL_README.md](DL_README.md)
  for architecture, training, and validation protocol.
- `QKD_results_explained_complete.pdf`, `QKD_Pipeline_and_Experimental_Results.docx`
  — longer write-ups of pipeline and results.

Note: `run_qkd.sh` is a personal automation script with local paths; it is
not the supported entry point.

## Repository structure

```text
changed.py                 DL detector (current)
qkd_ml_v2.1.ipynb          ML pipeline notebook
qkd-finaldraft.ipynb       earlier consolidated draft
qkd.py / qkd_fixed.py      earlier simulators, kept for reference
DL_README.md               DL architecture, training, validation
documentation_work/        DL regularisation study + review tests
requirements.txt           pinned versions used for recorded runs
```

Older draft notebooks (`Quantumkey_Draft.ipynb`,
`QuantumKeyDistribution_Draft2 (1).ipynb`, `changed (1).ipynb`) and data/plot
archives are kept for provenance and will be pruned as the code is organised
for the paper.

## References

Ma, Qi, Zhao & Lo, *Phys. Rev. A* 72, 012326 (2005) · Gobby, Yuan & Shields,
*Appl. Phys. Lett.* 84, 3762 (2004) · Boyer, Kenigsberg & Mor, *PRL* 99,
140501 (2007) · Ekert, *PRL* 67, 661 (1991) · Werner, *Phys. Rev. A* 40, 4277
(1989) · Kapoor & Narayanan, *Patterns* 4, 100804 (2023), on leakage.
