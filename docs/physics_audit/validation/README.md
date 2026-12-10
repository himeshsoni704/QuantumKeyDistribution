# Small validation artifacts

These are code/physics diagnostic artifacts, not a new QKD classifier leaderboard.

- `model_smoke_dec9.json`: tiny fit/score checks for 35 registry entries. Runtime
  includes startup/compilation, uses CPU, and is not a workstation estimate.
- `physical_pilot_manifest.json` / `physical_pilot_effects.csv`: four independent
  paired draws per condition, 50 windows, 300 emitted rounds/window; two-window
  disturbances at the start, two strengths, first attack family per protocol,
  one operating condition. Feature support is required on both paired runs.
  Unsupported quantities are excluded, not treated as measured zeros. Intervals
  are exploratory and unadjusted; this pilot is far too small for a strong claim.
- `binomial_observability.json`: exact known-noise binomial calculations under
  explicit independent-bit assumptions, not empirical hardware results.
- `toy_pooling.csv`: Gaussian toy observations with a fixed identity encoder.
  It is not the QKD simulator and must not be presented as QKD attack detection.

The full benchmark and the requested richer continuous-channel factorial,
independent-data confirmation, physical likelihood losses, exact InceptionTime
ensemble and LoRA remain outstanding. Details are in the main report.
