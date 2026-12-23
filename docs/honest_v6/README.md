# V6 honest-channel decision game

Run python3 honest_v6.py FRESH_OUTPUT from the repository root. Standard library only.
For the existing workstation use bash run_all_v6.sh from this branch in a separate worktree.
The latter reuses QKD-All-V5, its existing plan, environment and completed ideal control.
It skips active training via the suite lock. The installed user timer handles replay.
Without that timer, a transient replay service lasts only until reboot.

Each seed draws separate validation and test sessions, 2,000 each per condition.
An ordinary session has a uniform error probability 1–3.5%, shifted 2–5%.
Drift increases the ordinary probability linearly by two percentage points over ten windows.
Each window has 200 public comparisons. The fixed hypothetical native rule rejects
above 80 total errors. No early acceptance. Simulate all ten windows to score
counterfactual early discards. A block passing the native rule has the V5 ideal
20,000-observation, 10% disclosure gross planning budget of 1,611 bits.

Full waits ten windows. Certain stops once total errors already exceed 80.
Additional rules stop from window three at cumulative rates of 40–70 per thousand
in steps of five. Ordinary fit minimises validation cost on ordinary sessions.
Minimax selects a pure rule minimising the largest mean validation cost over
the three predefined environments. Ties prefer the first rule. No live opponent,
RL training, hardware measurements or security claim. Cost is planned bits
discarded plus an illustrative 10 bit-equivalents per window. Test conditions are
represented during validation. A negative delta means lower cost than full.
Seed SD measures paired variation over ten seeds. Actual time savings require
sequential access to public checks. If all checks arrive together these savings
may be zero. This separate numerical control does not read detector predictions.
