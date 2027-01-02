# Release checklist, 1.0.0-rc1

Status on 28 December 2026. This is a release candidate. The open items at the end need the authors.

## Verified

- [x] Clean environment from `requirements.txt`, Python 3.13.18, Linux, CPU only
- [x] All imports, configurations and command-line programs load
- [x] Test suite: 187 passed, 0 failed (109 existing tests, 42 for the paper, 36 for the follow-up experiments)
- [x] Research code is identical to the recorded commits (41 files, checked by hash)
- [x] All 18 data tables rebuilt from the archived results
- [x] Eight figures match the draft pixel by pixel, ten tables match its LaTeX files byte by byte
- [x] 119 numbers quoted in the manuscript agree with the rebuilt data
- [x] Simulated BB84, BKM07 and E91 statistics agree with closed forms
- [x] All nine experiment stages run from start to end at small scale
- [x] Study 1 data regenerated from the seed. The E91 arrays (2,800 sessions) are identical to the archive byte for byte. For BKM07, 973 of 2,100 sessions were regenerated and for BB84 320 of 3,500, all with identical session features
- [x] Study 2, dataset 841, repeated from the seed. Every monitor reported in the paper gives the archived recall and false-alarm rate exactly
- [x] No session appears in two splits
- [x] No personal paths, credentials, datasets or trained models in the branch

## Follow-up experiments

- [x] Code for the 14 experiments of the research roadmap in `roadmap/`, started with one command
- [x] `python -m roadmap.run_all --trial` finishes all 23 parts in 9 minutes on four cores. A run that was stopped went on correctly
- [x] The scan monitor of `roadmap/` gives the archived scores of Study 2 dataset 841 exactly
- [x] Plan and predictions of E1 committed before any E1 session was simulated
- [ ] Full runs. No result of these experiments exists yet
- [ ] H1 with measured data. Only simulated stand-in data exist
- [ ] L3 with a valid payoff. Only a proxy exists

## Not done

- [ ] The remaining Study 1 sessions of BKM07 and BB84 have not been regenerated. `experiments.run data` does it and checks the hashes
- [ ] Study 1 detectors have not been trained again at full size. Their results come from the archived tables
- [ ] Study 2 datasets 842 to 845 have not been regenerated
- [ ] The label-budget experiment has not been repeated at full size
- [ ] Figure 1 has not been compiled for this release, because no LaTeX was available
- [ ] One archived hash of `run_transfer_study.py` has no matching commit, see `docs/PROVENANCE.md`

## Open for the authors

- [ ] Choose a license
- [ ] Add authors and a citation file
- [ ] Archive the final version and add its DOI to the manuscript
