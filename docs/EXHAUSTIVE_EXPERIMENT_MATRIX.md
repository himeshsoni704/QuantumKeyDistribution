# Exhaustive QKD protocol benchmark: experimental contract

Branch: research/exhaustive-protocol-matrix-20261209. Dataset: original out_full_new. This new suite does not overwrite out_crossproto_full_paper or any historical output.

## Group 1: individual protocols
Evaluate each baseline and architecture on each protocol using the available native measurements in the 25-slot masked union (BB84 9, BKM07 10, E91 14). Include full and specific (no common key QBER) as distinct feature ablations, QBER-only comparison, and a known-protocol all-three joint native-measurement benchmark.

## Group 2: six directed pairwise transfers
BB84 to BKM07 and E91; BKM07 to BB84 and E91; E91 to BB84 and BKM07. Compare portable common three-feature, common_support four-feature, and shared_observables seven-feature inputs. The seven-feature arm adds detection_rate, accepted_fraction and log_key_count; these are identically named but their physical denominators differ between BB84, BKM07 and E91. Treat it as a nominal-shared robustness ablation rather than a physically equivalent mapping. Every source-model trains on its source protocol only for strict zero-shot. Evaluate target test only after source training and calibration. Also train target-scratch reference and carry out target-train-limited few-shot adaptation with budgets 5, 20, 100, 10% PER CLASS, and all training examples (where permitted by class counts). A paired gain is relative to target scratch using identical train/test group choices. Pooled classical source+target refitting is explicitly not weight fine-tuning.

Compare source-frozen thresholds with honest-only target threshold calibration. Never use target attack labels to set those thresholds. Add stress split testing. Include raw, standard and honest preprocessing ablations; fixed vs learned MoE and single vs multiscale causal TCN.

## Group 3: two-source to held-out and all-three joint
LOPO directions: BB84+BKM07 to E91, BB84+E91 to BKM07, BKM07+E91 to BB84. Evaluate strict zero-shot and few-shot adaptation to the excluded protocol. Also train on all three and evaluate their individual test splits, clearly labeled JOINT, not zero-shot. Include the same model families, schemas, stress evaluations and DANN adversarial loss ablations.

## Models
Original baseline QBER, Logistic Regression, Random Forest, histogram boosting, MLP, LSTM, AE-LSTM latent/combined, JEPA-LSTM latent/combined. New architectures: shared multiscale causal TCN, DANN, shared-private TCN, fixed MoE, learned MoE, and single-scale and adversarial-weight ablations.

## Fairness and limitations
The protocol feature UNION has 25 names but not 25 available measurements per protocol. Full feature models do not magically accept a different portable feature dimension at deployment; native individual/joint and portable transfer are separate experiments. Normalization and calibration use original group-disjoint splits: train, val, cal_A, cal_B, test, stress. The nominal few-shot budget applies to target TRAIN samples only; the previous fine-tuning/scratch implementations also access target val, cal_A and honest cal_B labels. Do not describe it as five total target labels. The source+target pooled classical refit calibrates on source; that method should be evaluated separately at matched achieved false-alarm rates. Reusing five fit seeds does not create five independent test datasets. The original test splits have about 30 honest sessions per protocol: measured FAR has approximately 3.3 percentage-point resolution for each test set. Cross-protocol low-FAR guarantees require many more independent honest test sessions and physics-shift confirmation. The suite uses historical simulated data only.

## Commands (workstation SSH)
Switch to research/exhaustive-protocol-matrix-20261209 via the qkdsource Git remote, then activate the existing .venv.

- Short pilot, all experiment families: bash scripts/run_exhaustive_qkd.sh pilot all
- Full five-seed, 100-epoch-cap matrix after pilot: bash scripts/run_exhaustive_qkd.sh full all
- The launcher verifies original arrays, CUDA, CI-style source tests, simulator self-test and prints the plan before nohup.
- Main full log: qkd_exhaustive_logs/full-all.log
- Stage log directory: out_qkd_exhaustive_full/logs/
- Stage results: out_qkd_exhaustive_full/stages/STAGE_NAME/results.csv
- Original old completed 2,100 evaluations remain unchanged in out_crossproto_full_paper.
- Consolidate results only after stages finish: python -m qkd_cross_protocol.matrix report --phase all --profile full --data-root out_full_new --out-root out_qkd_exhaustive_full

No job runs remotely merely because this branch was pushed. The user must start the workstation launcher over SSH. Each stage is serial to protect available GPU memory. Do not start another concurrent full QKD runner, and do not remove an active process lock. A crashed runner may leave incomplete output directories requiring manual recovery rather than automatic deletion.
