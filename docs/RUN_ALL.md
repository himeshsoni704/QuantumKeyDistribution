# Running all open experiments

One command runs the 14 experiments of the research roadmap, the transfer game G1, the BKM07 definition test B1 and the runs behind the paper that this release had not repeated at full size.

## Setup

Python 3.13 is needed. In the folder of the repository:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Commands

```bash
python -m roadmap.run_all --trial      # tiny run of every part, checks the installation
python -m roadmap.run_all              # everything
```

- The output goes to `runs/`. Use `--root FOLDER` to change it. A trial writes to `runs_trial/`.
- The number of processes is chosen from the cores and the memory. Use `--workers N` to change it. Give each process 4 GB of memory.
- `--device cuda` uses an NVIDIA card for the networks. The CPU is enough. With `cuda`, use few workers, because they share the card.
- `--only E1 E2 E3` runs some parts, `--skip L2` leaves parts out, `--list` shows all names.
- Stop with Ctrl+C at any time. The same command goes on with the part that was interrupted. Finished parts are skipped. Within a part, finished E1 datasets and detector fits are kept.
- If a part fails, the others still run. The same command tries the failed part again.

## What to send back

`runs/send_back.zip`. It is rewritten at the end of every run, also after a stop or a failure. It holds the result tables, settings, logs and the E1 scores of the two fixed monitors. It leaves out the simulated sessions, trained models and details of single fits. Folder paths and the computer name are removed from the text files. Keep the folder `runs/` until the results have been checked.

## Parts

| Part | Question | Main table in `runs/tables/` |
|---|---|---|
| `E1` | Do the predictions of the error formula hold on ten new datasets? | `E1_primary.csv` |
| `E2` | At which session lengths, spreads and drifts does the formula fail? | `E2_summary.csv` |
| `E3` | Do common statistical monitors do better than the scan monitor? | `E3_against_scan.csv` |
| `H1` | Does the formula hold on a real link? **Simulated stand-in data, see below** | `H1_SIMULATED_observed_and_predicted.csv` |
| `H2` | Can a threshold follow slow honest drift without missing slow attacks? | `H2_means.csv` |
| `H3` | Does a shared error score plus an unsupervised delivery score work? | `H3_against_own_monitor.csv` |
| `H4` | How exactly must the BB84 link loss be known? | `H4_auc_gain.csv` |
| `H5` | How much key does a monitor cost? | `H5_key_per_attempt.csv` |
| `O1` | Which attacks are missed if they were absent from training? | `O1_left_out_families.csv`, `O1_new_schedules.csv` |
| `O2` | How soon can an alarm come during a session? | `O2_means.csv` |
| `O3` | What can an attacker learn while a fixed monitor stays silent? | `O3_best_response.csv` |
| `L1` | Does the weight of a physics loss matter? | `L1_against_no_physics.csv` |
| `L2` | Do larger networks, pretraining or a GAN transfer better? | `L2_means.csv` |
| `L3` | Small game between monitor and attacker. **Proxy payoff, see below** | `L3_PROXY_game.csv` |
| `G1` | How much better does an attacker do when the monitor comes from another protocol? **Proxy payoff, see below** | `G1_PROXY_cost_of_transfer.csv` |
| `B1` | Does the BKM07 transfer result depend on how the key error is counted? Plan in `docs/BKM07_DEFINITION_PLAN.md` | `B1_primary.csv`, `B1_PROXY_game.csv` |
| `paper_...` | Study 1, Study 2 and label budget, see `docs/REPRODUCE.md` | folder `runs/paper/` |

After the run, `python -m experiments.compare --root runs/paper` compares the repeated runs with the archive.

E3, H3, H4, O1, O2, O3, L1, L2, L3 and G1 read the data of E1 and create them if they are missing. L3 needs the monitor of O3. The plan of E1 is in `docs/PREREGISTRATION.md`. Read it before the first real run, because it must not change afterwards.

## What these runs cannot show

- **H1 is not a hardware result.** No measured data came with the project. The blocks are invented, and the word SIMULATED stands in the file names and in a column of every table. The run tests the analysis only. With measured blocks, run `python -m roadmap.run_all --only H1 --real blocks.csv`. The file needs the columns `link, period, block, n_bits, n_errors`, one row per block in time order, honest operation only, and at least two links or periods. Files marked SIMULATED are refused.
- **L3 is not a security result.** A full game needs a payoff that joins Eve's information with a key account that holds against every attack. That does not exist yet. The table uses a proxy payoff and says so in a column. Only the solver is validated.
- **G1 is not a security result either.** Its payoff is the probability that a session is accepted, times Eve's information per raw key bit. It counts measure-and-resend attacks only, without channel noise, key length or general attacks. Photon splitting on BB84 is an extra set of rows. G1 is exploratory. It was added after the results of E1 were known.
- **O3** gives the best attack on one fixed BB84 monitor among two families. Matched photon-number splitting is reported in the grid only, since no monitor of this kind can see it. BKM07 and E91 are left out, because no justified information measure is available for their simulated attacks.
- **H4** uses the E1 data only. The pilot on the older Study 1 data was left out.
- **H5** uses the finite-key bound of Lim and others, Phys. Rev. A 89, 022307 (2014), arXiv:1311.7129, with one key basis. The counts are drawn directly from the model of the simulator, because blocks of 10^8 pulses and more are too large to simulate pulse by pulse.
- **H2** and **H1** contain correlated sessions. The exact intervals of single rows assume independence and are too narrow there.
- All other data are simulated as well.

## Reading the table of G1

- `procedure`: `source threshold` moves the monitor and its threshold unchanged. `threshold reset` sets the threshold again on honest sessions of the target. `formula` uses the error formula and no target sessions.
- `value` is what the attacker gets when both sides play their best mixture, in bits per raw key bit. `own_value` is the same with the target's own monitor, and `no_monitor` is the largest possible gain.
- `cost` is `value - own_value`, with a 95% interval over the ten datasets. A positive cost means that the move helps the attacker.
- The main rows are those with `budget` 0.01 and `attack_set` "measure and resend". Holm's correction covers exactly these rows.
- The defender is assumed to know the false-alarm rate of every rule on the target. Someone without honest target sessions does not know it for the learned monitors, so `source threshold` is the favourable case.
- The scan features use honest error and delivery rates of the target as reference, as in E1 and E3. The scan and SVM rows therefore do need some honest target sessions.

## Time and space

Estimated from full-size pieces that were timed on a Linux machine with four CPU cores. The full run itself has not been done.

| Part | Processor hours |
|---|---|
| E1, data and 1,020 detector fits | 4 |
| E2 | 10 |
| H2 | 4 |
| O3 | 3 |
| L2 | 2 |
| L1 | 1 |
| G1 | 7 |
| E3, H1, H3, H4, H5, O1, O2, L3 together | less than 1 |

With three or four processes the 14 roadmap experiments should take 6 to 9 hours. E2 needs up to 3 GB of memory per process.

The runs behind the paper come after that. Study 2 takes about 1.5 hours and the Study 1 data one to three hours. The time for training the Study 1 detectors and for the label budget was not measured. Expect many hours. They can be left for another day with `--only E1 E2 E3 H1 H2 H3 H4 H5 O1 O2 O3 L1 L2 L3 G1`.

The E1 data need about 200 MB. The Study 1 data and models need several GB, so keep 20 GB free.
