"""Exploratory results quoted in the discussion and the supplement.

expected_gain      BB84 session features with and without observed/expected gain
session_scaling    QBER rule scaled with honest sessions of the tested protocol
gated_fusion       learned weighting of the evidence streams against equal weights
protocol_identity  how well a linear probe recovers the protocol from detector states

usage: python -m paper.exploratory [--out build/exploratory]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import DIRECTIONS, PROTOCOLS, QBER, ROOT, auc, paired_t, result, threshold

# Labels, simulator settings and bookkeeping. A detector must not see these.
NOT_FEATURES = {
    *("protocol", "run_id", "seed", "split", "attack", "strength", "distance_km", "visibility_setting"),
    *("drift_amp", "attack_duty_cycle", "dataset", "r_secure_di"),
    *("k_achieved", "N_used", "N_trunc", "N_capped", "N_generated"),
    *("key_yield", "detection_yield", "loss_rate"),
}


def _sessions(name, protocol):
    table = result(name)
    return table[table.protocol == protocol].reset_index(drop=True)


def expected_gain(alpha=0.05, draws=300):
    """Logistic regression fitted and calibrated on Study 1, tested on three datasets."""
    study1, short = _sessions("study1_sessions.csv.gz", "bb84"), _sessions("short_sessions.csv.gz", "bb84")
    everything = [c for c in study1 if c not in NOT_FEATURES and study1[c].notna().any()]
    without = [c for c in everything if c != "gain_vs_expected"]
    honest = study1.attack == "honest"
    # Calibration block A is used neither for fitting nor for the threshold.
    tests = {"study1": study1[study1.split.isin(["test", "cal_A"])]}
    for seed, part in short[(short.split != "stress") & short.N_generated.notna()].groupby("dataset"):
        tests[str(seed)] = part
    rows, rng = [], np.random.default_rng(0)
    for name, columns in (("all", everything), ("without expected gain", without)):
        values = lambda t: t[columns].astype(float).fillna(0).to_numpy()
        train = study1[study1.split == "train"]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        model.fit(values(train), train.attack != "honest")
        limit = threshold(
            model.predict_proba(values(study1[honest & (study1.split == "cal_B")]))[:, 1], alpha
        )
        for dataset, part in tests.items():
            score, attacked = model.predict_proba(values(part))[:, 1], (part.attack != "honest").to_numpy()
            picks = [rng.integers(len(part), size=len(part)) for _ in range(draws)]
            low, high = np.quantile([auc(attacked[i], score[i]) for i in picks], [0.025, 0.975])
            rows.append(
                dict(
                    features=name,
                    dataset=dataset,
                    n_features=len(columns),
                    n_honest=int((~attacked).sum()),
                    n_attack=int(attacked.sum()),
                    auc=auc(attacked, score),
                    lo=low,
                    hi=high,
                    far=(score[~attacked] > limit).mean(),
                    recall=(score[attacked] > limit).mean(),
                    recall_blocking=(score[(part.attack == "blocking").to_numpy()] > limit).mean(),
                )
            )
    return pd.DataFrame(rows)


def session_scaling(alpha=0.05):
    """Express the QBER in honest standard deviations of each protocol; keep the source threshold."""
    sessions, scaled = result("study1_sessions.csv.gz"), {}
    for p in PROTOCOLS:
        s = sessions[sessions.protocol == p]
        honest = s[s.attack == "honest"]
        reference = honest[honest.split == "cal_A"][QBER[p]]
        z = lambda t: (t[QBER[p]] - reference.mean()) / reference.std(ddof=0)
        scaled[p] = (
            z(honest[honest.split == "cal_B"]),
            z(honest[honest.split.isin(["train", "val", "test"])]),
        )
    rows = []
    for a, b in DIRECTIONS:
        score = scaled[b][1]
        flagged = score > threshold(scaled[a][0], alpha)
        rows.append(dict(source=a, target=b, n_honest=len(score), false_alarm_rate=flagged.mean()))
    return pd.DataFrame(rows)


def gated_fusion(alpha=0.01):
    """Recall of the learned gate minus recall with equal weights, in points, over five datasets."""
    runs = result("gate_runs.csv.gz")
    runs = runs[(runs.alpha == alpha) & (runs.regime == "within")]
    rows = []
    for p, part in runs.groupby("protocol"):
        recall = part.pivot(index="seed", columns="model", values="recall")
        mean, low, high, pvalue = paired_t(100 * (recall.gate - recall.equal))
        rows.append(dict(protocol=p, delta_points=mean, lo=low, hi=high, p=pvalue))
    return pd.DataFrame(rows)


def protocol_identity():
    """Archived probes of the Study 1 networks. Chance is one third."""
    return (
        result("protocol_probe.csv")
        .groupby("model")
        .balanced_accuracy.agg(["mean", "min", "max", "size"])
        .reset_index()
    )


ANALYSES = (expected_gain, session_scaling, gated_fusion, protocol_identity)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "exploratory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for analysis in ANALYSES:
        table = analysis()
        table.to_csv(args.out / f"{analysis.__name__}.csv", index=False)
        print(f"\n{analysis.__name__}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
