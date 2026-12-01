"""Test whether extra disclosed measurements separate sessions with identical key counts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from qkd_transfer.data import load_runs
from qkd_transfer.evaluation import honest_threshold, save_json
from qkd_transfer.physics_monitor import CHSH_SETTINGS, counts, chsh
from run_physics_monitor import PROTOCOLS, classifier_scores, score_metrics


CHANNELS = {"bb84": ("gain_mu", "gain_nu", "gain_vacuum"),
            "bkm07": ("qber_zc", "qber_xc", "ret_monitor"),
            "e91": CHSH_SETTINGS}


def features(d):
    k, n = (a.sum(axis=1) for a in counts(d, "qber_key"))
    if d.protocol == "e91":
        _, numerator, support = chsh(d)
        if np.any(np.abs(numerator) > support) or np.any((support + numerator) % 2):
            raise ValueError("Invalid signed E91 setting counts")
    else:
        pairs = [counts(d, name) for name in CHANNELS[d.protocol]]
        numerator, support = [np.column_stack([p[i].sum(1) for p in pairs]) for i in (0, 1)]
    # Zero-support values have a fixed fill and an explicit missingness indicator.
    values = np.divide(numerator, support, out=np.zeros_like(support, dtype=float), where=support > 0)
    base = np.column_stack((k, n, k / np.maximum(n, 1)))
    design = np.column_stack((base, np.log1p(support), support == 0))
    return k, n, {"key": base, "key_support": design,
                  "key_support_values": np.column_stack((design, values))}


def exact_matches(k, n, y, support_score, full_score, permutations, rng):
    # Within each cell the key-only score ties. Midranks give half credit for ties.
    cells = {}
    for i, key in enumerate(zip(k, n)):
        cells.setdefault(key, []).append(i)
    pairs = covered_h = covered_a = mixed = 0
    wins = np.zeros(2)
    null = np.zeros(permutations)
    for indices in cells.values():
        idx = np.array(indices)
        a = y[idx].sum()
        h = len(idx) - a
        if not a or not h:
            continue
        mixed += 1
        pairs += a*h
        covered_a += a
        covered_h += h
        ranks = np.column_stack([rankdata(s[idx]) for s in (support_score, full_score)])
        wins += ranks[y[idx]].sum(0) - a*(a+1)/2
        difference = ranks[:, 1] - ranks[:, 0]
        for j in range(permutations):
            null[j] += difference[rng.choice(len(idx), a, replace=False)].sum()
    # Resample sessions, preserving class totals. One session can occur in many pairs.
    # Inner products within each cell recover weighted pair wins without storing pairs.
    boot_rng = np.random.default_rng(219)
    repeats = 1000
    weights = np.zeros((repeats, len(y)), dtype=int)
    for mask in (y, ~y):
        size = int(mask.sum())
        if size:
            weights[:, mask] = boot_rng.multinomial(size, np.full(size, 1/size), size=repeats)
    den = np.zeros(repeats)
    num = np.zeros(repeats)
    for indices in cells.values():
        idx = np.array(indices)
        attacks, honest = idx[y[idx]], idx[~y[idx]]
        if not len(attacks) or not len(honest):
            continue
        wa, wh = weights[:, attacks], weights[:, honest]
        den += wa.sum(1)*wh.sum(1)
        for sign, score in ((1, full_score), (-1, support_score)):
            order = np.argsort(score[honest])
            ordered = score[honest][order]
            cumulative = np.column_stack((np.zeros(repeats), np.cumsum(wh[:, order], axis=1)))
            left = np.searchsorted(ordered, score[attacks], side="left")
            right = np.searchsorted(ordered, score[attacks], side="right")
            num += sign*(wa*(cumulative[:, left] + cumulative[:, right])/2).sum(1)
    valid = den > 0
    ci = np.quantile(num[valid]/den[valid], [.025, .975]) if valid.any() else (np.nan, np.nan)
    delta = wins[1] - wins[0]
    return dict(mixed_cells=mixed, matched_pairs=pairs, matched_honest=covered_h,
                matched_attack=covered_a, total_honest=int((~y).sum()), total_attack=int(y.sum()),
                support_concordance=wins[0]/pairs if pairs else np.nan,
                full_concordance=wins[1]/pairs if pairs else np.nan,
                delta=delta/pairs if pairs else np.nan, delta_ci_low=ci[0], delta_ci_high=ci[1],
                valid_bootstrap=int(valid.sum()),
                joint_null_p=(1 + (null >= delta).sum())/(1 + permutations) if pairs else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--permutations", type=int, default=1999)
    args = ap.parse_args()
    if args.permutations < 1:
        ap.error("--permutations must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    scores, metrics, matched, manifest = [], [], [], {}
    rng = np.random.default_rng(704)
    for protocol in PROTOCOLS:
        d = load_runs(args.data_root, protocol)
        k, n, arms = features(d)
        train = d.splits["train"]
        cal = d.splits["cal_B"]
        cal = cal[d.labels[cal] == 0]
        y = d.labels != 0
        fitted = {}
        manifest[protocol] = dict(hash=d.provenance["arrays_sha256"], channels=CHANNELS[protocol],
                                  train=len(train), honest_calibration=len(cal),
                                  cross_split_duplicate_observations=d.provenance["cross_split_duplicate_observations"])
        for arm, x in arms.items():
            score = classifier_scores(x[train], y[train], x)
            if not np.isfinite(score).all():
                raise ValueError(f"{protocol}/{arm}: nonfinite scores")
            fitted[arm] = score
            ref = honest_threshold(score[cal], .05, upper_bound=np.inf)
            for split in ("test", "stress"):
                idx = d.splits.get(split, [])
                if not len(idx):
                    continue
                stat, alerted = score_metrics(y[idx], score[idx], ref["threshold"], .05)
                metrics.append(dict(protocol=protocol, split=split, arm=arm, **ref, **stat))
                scores.append(pd.DataFrame(dict(protocol=protocol, split=split, arm=arm,
                    group=d.groups[idx], label=d.labels[idx], k=k[idx], n=n[idx],
                    score=score[idx], alerted=alerted)))
        for split in ("test", "stress"):
            idx = d.splits.get(split, [])
            if len(idx):
                row = exact_matches(k[idx], n[idx], y[idx], fitted["key_support"][idx],
                                    fitted["key_support_values"][idx], args.permutations, rng)
                matched.append(dict(protocol=protocol, split=split, **row))
    frame = pd.DataFrame(matched)
    frame["joint_null_p_bonferroni"] = (6*frame.joint_null_p).clip(upper=1)
    frame.to_csv(args.out/"collision_tests.csv", index=False)
    pd.DataFrame(metrics).to_csv(args.out/"operating_points.csv", index=False)
    pd.concat(scores).to_csv(args.out/"predictions.csv.gz", index=False)
    save_json(args.out/"manifest.json", dict(protocols=manifest, permutations=args.permutations,
                                              permutation_seed=704, target_far=.05))
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
