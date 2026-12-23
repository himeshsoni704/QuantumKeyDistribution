"""One score and one decision per complete session."""

import math
from decimal import Decimal
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def cutoff(cal, alpha):
    if not 0 < alpha < 1 or not np.isfinite(cal).all():
        raise ValueError("Invalid calibration")
    rank = math.ceil((len(cal) + 1) * (1 - Decimal(str(alpha))))
    return float(np.partition(cal, rank - 1)[rank - 1]) if rank <= len(cal) else None


def p_values(cal, scores):
    if not len(cal):
        raise ValueError("Empty reference")
    return (1 + len(cal) - np.searchsorted(np.sort(cal), scores, side="left")) / (
        1 + len(cal)
    )


def rates(y, alert):
    pos = y == 1
    tp = int(alert[pos].sum())
    fp = int(alert[~pos].sum())
    h = int((~pos).sum())
    a = int(pos.sum())
    tn = h - fp
    fn = a - tp
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else np.nan,
        recall=tp / a,
        miss=fn / a,
        far=fp / h,
        accuracy=(tp + tn) / (h + a),
        macro_f1=tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
        rejected=(tp + fp) / (a + h),
        far_low=0 if fp == 0 else beta.ppf(0.025, fp, tn + 1),
        far_high=1 if tn == 0 else beta.ppf(0.975, fp + 1, tn),
    )


def probability_metrics(y, s):
    bins = np.clip((10 * s).astype(int), 0, 9)
    ece = sum(abs((s - y)[bins == b].sum()) for b in range(10)) / len(s)
    return dict(brier=np.mean((s - y) ** 2), ece=ece)


def ledger(path, view):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not df["group_id"].is_unique:
        raise ValueError("Duplicate group_id values")
    df = df.set_index("group_id")
    expected = view.groups[view.splits["test"]][view.y[view.splits["test"]] == 0]
    if set(df.index) != set(expected):
        raise ValueError("Expected one independent ledger row per honest test session")
    df = df.loc[expected]
    values = df[["eligible_bits", "emissions", "protocol_accept"]].to_numpy(float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (df.emissions <= 0).any()
        or not df.protocol_accept.isin([0, 1]).all()
    ):
        raise ValueError("Invalid ledger")
    return np.where(df.protocol_accept == 1, df.eligible_bits, 0), df.emissions.sum()


def evaluate(meta, view, scores, cal, ref, sizes, cfg, probability=False, utility=None):
    test = view.splits["test"]
    y = view.y[test]
    s = scores[test].astype(float)
    if not np.isfinite(s).all() or not np.isfinite(cal).all():
        raise ValueError("Non-finite scores")
    base = dict(
        meta,
        target=view.p,
        calibration=ref,
        auroc=roc_auc_score(y, s),
        ap=average_precision_score(y, s),
        test_honest=int((y == 0).sum()),
        test_positive=int(y.sum()),
    )
    if probability:
        base.update(probability_metrics(y, s))
    labels = view.labels[test]
    # Descriptive ROC slice only. Test labels never set the operating threshold.
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    available = view.undisclosed[test][y == 0]
    for size in sorted(set(sizes)):
        for alpha in cfg["alphas"]:
            row = dict(
                base,
                n_cal=size,
                alpha=alpha,
                target_cal_labels=(
                    min(size, len(cal)) if ref == "target_reference" else 0
                ),
                test_far_step=1 / base["test_honest"],
                roc_tpr_at_far=(
                    np.interp(alpha, fpr, tpr)
                    if alpha * base["test_honest"] >= 1
                    else np.nan
                ),
            )
            if size > len(cal):
                yield dict(row, status="not_available")
                continue
            threshold = cutoff(cal[:size], alpha)
            if threshold is None:
                yield dict(row, status="insufficient_resolution")
                continue
            alert = s > threshold
            row.update(status="ok", threshold=threshold, **rates(y, alert))
            row["raw_opportunity_retained"] = (
                1 - available[alert[y == 0]].sum() / available.sum()
                if available.sum()
                else np.nan
            )
            if size == len(cal):
                for k in np.unique(labels[y == 1]):
                    row[f"recall_label_{k}"] = alert[labels == k].mean()
            if utility is not None:
                bits, emissions = utility
                lost = bits[alert[y == 0]].sum()
                row.update(
                    eligible_bits=bits.sum(),
                    lost_bits=lost,
                    retained_fraction=1 - lost / bits.sum() if bits.sum() else np.nan,
                    retained_bits_per_emission=(bits.sum() - lost) / emissions,
                )
            yield row
