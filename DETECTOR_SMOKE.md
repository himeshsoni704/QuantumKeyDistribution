# Three-protocol detector smoke study

Run from this branch using the existing sufficient-statistic arrays. The
interpreter needs PyTorch, scikit-learn, NumPy, pandas, SciPy and XGBoost.

```bash
project="$HOME/Documents/QuantumKeyDistribution"
"$project/.venv/bin/python" -u run_detector_smoke.py \
  --data-root "$project/out_full_new" --runs 25 --seeds 0 1 --epochs 3 \
  --out "$project/out_detector_smoke_$(date +%Y%m%d-%H%M%S)"
```

The class-stratified sample is fixed across training seeds. The budget counts
25 training sessions per source protocol (75 for pooled training). Honest
validation and calibration sessions are additional. Each single-source fit
is evaluated on its own protocol and both other protocols with its source
threshold frozen. Pooled fits use a pooled honest calibration split.
Calibration aims at 5% false alarms; an insufficient calibration count
disables threshold alerts. Report AUROC separately. Test and stress labels
are accessed to evaluate binary detection. The common input schema contains
key disagreement and its signed and absolute adjacent-window changes, plus
availability indicators. Session groups, saved splits and dataset checksums
come from the existing transfer loader.

## Detectors

- GAN with a supervised attack head on the discriminator, cGAN with
  attack-conditioned versus honest-conditioned discriminator logits, and
  AC-GAN with an auxiliary binary classifier.
- DCGAN-style temporal convolutions and SAGAN-style self-attention convolutions.
  Each has a supervised discriminator head. The compact TimeGAN-style arm
  trains recurrent embedding, recovery, generator, supervisor and critic
  networks and fits a supervised readout. These are small smoke implementations.
- Second-stage detection heads: cGAN features with MLP, clipped Wasserstein
  critic features with XGBoost, GAN features with CNN-LSTM, and AC-GAN features
  with a Transformer. Supervised heads see source labels.
- Honest-only GAN real/fake discriminator anomaly score. A second honest-only
  design trains distinct generators on stationary and drifting honest training
  sessions, then trains a shared real/fake discriminator on both. A separate
  supervised joint detector combines honest-trained and attack-trained GAN
  features. Drift tags are used only to select honest training rows. The
  two-regime arm is skipped with a message if either regime lacks a selected
  training example or metadata. Stationary means zero simulated drift amplitude;
  these sessions still contain ordinary noise.
- Honest-pretrained JEPA embeddings with a shrinkage Mahalanobis score or a
  supervised temporal Transformer, a GAN trained on frozen JEPA window
  embeddings, and a classifier fusing GAN and JEPA features. The temporal
  Transformer is CHARM-inspired only at the level of combining self-supervised
  representations with a downstream classifier; it does not implement CHARM's
  multimodal channel-description architecture.

Outputs are metrics, per-session predictions and a manifest. This is a binary
detection feasibility run. Three optimization steps per training phase and two
model seeds on the same data support execution checks. Scientific comparison
requires adequately trained models and independent simulation datasets.
