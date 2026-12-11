# QKD physics v0.5 — corrected auxiliary likelihood ablation

**Status:** research implementation; outcomes unknown until workstation run. Does not overwrite historical runs. Based on v0.4 synthetic count cohorts and v4 five-seed paired ablation.

## Changes

- BB84: *unchanged* Poisson honest gain/count NLL. For independent WCP transmission, \(\sum_n P_\mu(n)[1-(1-Y_0)(1-\eta)^n] = 1-(1-Y_0)e^{-\eta\mu}\). Rewriting the photon-number sum alone changes nothing and cannot overcome observationally indistinguishable PNS variants.
- BKM07: add quantum-sensitive **CTRL X and Z count** binomial terms and forward/return conditional SIFT and CTRL detection bins to the original joint SIFT test-outcome multinomial. A simple independent-bit-flip model predicts \(p_{\mathrm{CTRL}}=p_f+p_r-2p_fp_r\). This is a **simplified honest classical model**, not a complete CPTP two-way BKM07 security simulator; learn parameters from observed prior windows, never an attack oracle. The derived SIFT key QBER is not independently scored a second time.
- E91: use a valid predicted density matrix for Born-rule outcomes, plus a *joint* singles/coincidence four-cell multinomial to avoid double-counting shared detection events. Model independently sampled detector sideband counts as Poisson. Assuming uniform accidental outcome marks, \(p_{\mathrm{obs}}(a,b|xy)=(q_{\mathrm{true}} p_\rho(a,b|xy)+q_{\mathrm{acc}}/4)/(q_{\mathrm{true}}+q_{\mathrm{acc}})\). The sideband/accidental-capping mechanics are an approximation of the v4 generator, not a calibrated physical optical system.

### BKM07 auxiliary loss

\[
L_B=L_{\text{joint SIFT}}+\beta_C(L_{\text{CTRL,X}}+L_{\text{CTRL,Z}})
       +\beta_D(L_{\text{Bob clicks}}+L_{\text{Alice|Bob clicks}}+L_{\text{CTRL clicks}}).
\]

### E91 auxiliary loss

\[
L_E=L_{\text{Born multinomial}} + \beta_D L_{\text{joint detector counts}}
    +\beta_A L_{\text{independent sideband Poisson}}.
\]

NLL terms are divided by measured emitted opportunities. The neural objective remains
\(L_{\text{classifier}}+\lambda L_{\text{honest auxiliary}}\), and honest supervision only
comes from known **training** honest sessions. The auxiliary one-window forecast uses
only earlier GRU hidden states. No test labels, attack timing or simulator channel oracles
are available to the model.

## Execute (existing v4 worktree on workstation)

From \`~/Documents/QuantumKeyDistribution-physics-v04\`:

\`\`\`bash
BR=research/physics-measurement-loss-v05-20261211
git fetch origin "refs/heads/$BR:refs/remotes/origin/$BR"
for file in \
    qkd_research/count_likelihoods_v5.py \
    qkd_research/run_physics_v5.py \
    qkd_research/compare_physics_v5.py \
    tests/test_physics_v5.py \
    scripts/start_physics_v5.sh; do
  git show "origin/$BR:$file" > "$file" || exit 1
done
mkdir -p out_physics_v5
nohup bash scripts/start_physics_v5.sh > out_physics_v5/run.log 2>&1 < /dev/null &
disown
\`\`\`

The full run is CPU-only (2 threads, nice=15), avoids duplicate launches with \`flock\`,
uses five seeds, six lambda weights, early stopping, preserves completed fits via
the inherited v4 runner, and computes normal-test and held-out-noise stress metrics,
paired bootstrap intervals and Holm-adjusted paired sign-flip p-values.

To monitor:
\`\`\`bash
tail -F out_physics_v5/run.log
cat out_physics_v5/lambda_sweep_full/status.json
\`\`\`

To compare to v4 after completion:
\`\`\`bash
$HOME/Documents/QuantumKeyDistribution/.venv/bin/python \
 -m qkd_research.compare_physics_v5 \
 --v4 out_physics_v4/lambda_sweep_full/results.csv \
 --v5 out_physics_v5/lambda_sweep_full/results.csv
\`\`\`

## Optional loss-component ablations

Run the Python module with a **new** output path and alternate
\`--ctrl-weight\`, \`--detection-weight\`, \`--accidentals-weight\` values.
All weights must be nonnegative. Values 0.25, 0.5, 1.0 are candidate *validation*
conditions, not justified default physical coefficients. Example:

\`\`\`bash
$HOME/Documents/QuantumKeyDistribution/.venv/bin/python \
 -m qkd_research.run_physics_v5 \
 --data out_physics_v4/full \
 --out out_physics_v5/e91_loss_components_d025 \
 --protocols e91 --seeds 0 1 2 3 4 \
 --weights 0 0.03 0.12 \
 --detection-weight 0.25 --accidentals-weight 1.0 --epochs 100
\`\`\`

**Scientific caution:** This experiment changes physical loss modelling but *not* the
honest training channel distribution. It is therefore not expected, by itself,
to guarantee fixed-FPR robustness under the extreme held-out noise shift observed
in v4. A separate nuisance-randomized honest training dataset, shifted honest
calibration and independently validated optical counts are required for a stronger
defense claim. Do not optimize weights on the already-inspected test/stress labels.
