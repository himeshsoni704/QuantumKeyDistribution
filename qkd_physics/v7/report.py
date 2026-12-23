"""Average training replicates before inference. Pair within acquisition and configuration."""

import numpy as np
import pandas as pd
from scipy.stats import t

METRICS = [
    "auroc",
    "ap",
    "macro_f1",
    "recall",
    "far",
    "miss",
    "accuracy",
    "rejected",
    "brier",
    "ece",
    "forecast_nll",
    "threshold",
    "roc_tpr_at_far",
    "raw_opportunity_retained",
    "precision",
    "retained_fraction",
    "retained_bits_per_emission",
]
KEYS = [
    "disclosure",
    "source",
    "target",
    "schema",
    "regime",
    "model",
    "fraction",
    "calibration",
    "n_cal",
    "alpha",
    "mode",
    "weights",
    "normalization",
]


def paired_summary(df, keys, values):
    # A single independent unit is the entire simulator acquisition, even for reused targets.
    a = df.groupby(keys + ["acquisition"], dropna=False)[values].mean().reset_index()
    g = a.groupby(keys, dropna=False)[values]
    out = g.mean()
    sd = g.std()
    count = g.count()
    c = t.ppf(0.975, count - 1) * sd / np.sqrt(count)
    return pd.concat(
        [
            out.add_suffix("_mean"),
            sd.add_suffix("_sd"),
            count.add_suffix("_n"),
            (out - c).add_suffix("_lo"),
            (out + c).add_suffix("_hi"),
        ],
        axis=1,
    ).reset_index()


def tost(values, margin):
    a = np.asarray(values, dtype=float)
    result = dict(n=len(a), delta=a.mean(), margin=margin)
    if len(a) < 5 or a.std(ddof=1) == 0:
        return dict(result, status="insufficient_variation")
    se = a.std(ddof=1) / np.sqrt(len(a))
    half = t.ppf(0.95, len(a) - 1) * se
    p = max(
        t.sf((a.mean() + margin) / se, len(a) - 1),
        t.cdf((a.mean() - margin) / se, len(a) - 1),
    )
    return dict(
        result, status="estimated", p=p, low90=a.mean() - half, high90=a.mean() + half
    )


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    result = np.empty_like(ps, dtype=float)
    result[order] = np.minimum(
        1, np.maximum.accumulate(ps[order] * (len(ps) - np.arange(len(ps))))
    )
    return result


def mechanism_report(rows, out, cfg):
    # AUROC does not vary with alpha. Keep each acquisition only once.
    d = rows[
        (rows.regime == "physics") & (rows.disclosure == cfg["primary_disclosure"])
    ]
    means = (
        d.groupby(["target", "schema", "acquisition", "model"]).auroc.mean().unstack()
    )
    diffs = (means.constrained - means.free).unstack("schema")
    output = []
    for p, part in diffs.groupby(level="target"):
        for name, x in [
            ("common", part.common),
            ("rich", part.rich),
            ("rich_minus_common", part.rich - part.common),
        ]:
            output.append(
                dict(target=p, schema=name, **tost(x, cfg["equivalence_margin"]))
            )
    frame = pd.DataFrame(output)
    if "p" in frame:
        selected = frame.schema != "rich_minus_common"
        frame.loc[selected, "holm_p"] = holm(frame.loc[selected, "p"].fillna(1))
    frame.to_csv(out / "physics_equivalence.csv", index=False)


def compare(df, keys, versus, cols):
    index = keys + ["acquisition", "seed"]
    left = df[versus].set_index(index)
    right = df[~versus].set_index(index)
    if (
        not left.index.is_unique
        or not right.index.is_unique
        or not left.index.sort_values().equals(right.index.sort_values())
    ):
        raise ValueError("Unmatched runs")
    return (left[cols] - right[cols]).reset_index()


def gains(df, out):
    f = df[
        (df.regime == "few") & (df["mode"] == "full") & (df.model != "logistic")
    ].copy()
    if f.empty:
        return
    keys = ["source", "target", "model", "fraction", "alpha", "disclosure", "n_cal"]
    cols = ["macro_f1", "auroc", "recall", "far"]
    results = []
    for norm in ["source", "target"]:
        d = f[f.normalization == norm]
        results.append(
            compare(d, keys, d.weights == "pretrained", cols).assign(
                contrast="weights_at_" + norm + "_scale"
            )
        )
    for w in ["random", "pretrained"]:
        d = f[f.weights == w]
        results.append(
            compare(d, keys, d.normalization == "source", cols).assign(
                contrast="scale_at_" + w
            )
        )
    d = f[
        ((f.weights == "pretrained") & (f.normalization == "source"))
        | ((f.weights == "random") & (f.normalization == "target"))
    ]
    results.append(
        compare(d, keys, d.weights == "pretrained", cols).assign(
            contrast="both_vs_scratch"
        )
    )
    r = pd.concat(results, ignore_index=True)
    r.to_csv(out / "paired_deltas.csv", index=False)
    paired_summary(r, keys + ["contrast"], cols).to_csv(
        out / "paired_gains.csv", index=False
    )


def plot(summary, out, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = summary[
        (summary.regime == "zero")
        & (summary.model == "mlp")
        & (summary.calibration == "target_reference")
        & (summary.disclosure == cfg["primary_disclosure"])
    ]
    if chosen.empty:
        return
    fig, axes = plt.subplots(
        len(cfg["alphas"]), 1, figsize=(9, 3.6 * len(cfg["alphas"])), squeeze=False
    )
    for alpha, ax in zip(cfg["alphas"], axes[:, 0]):
        for (src, dst), g in chosen[chosen.alpha == alpha].groupby(
            ["source", "target"]
        ):
            g = g.sort_values("n_cal")
            ax.plot(g.n_cal, g.far_mean * 100, "o-", label=src + " → " + dst)
            ax.fill_between(
                g.n_cal,
                g.far_lo.clip(0, 1) * 100,
                g.far_hi.clip(0, 1) * 100,
                alpha=0.09,
            )
        ax.axhline(alpha * 100, color="black", ls="--", label="Nominal FAR")
        ax.set(
            xscale="log",
            ylabel="Observed false alarms (%)",
            title=f"MLP • Nominal FAR {alpha:.1%}",
        )
        ax.legend(ncol=3, fontsize=8)
    axes[-1, 0].set_xlabel("Honest target calibration sessions")
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)


def report(out, cfg):
    files = sorted(out.glob("acq_*/disclose_*/fit_*/*/metrics.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.groupby(["regime", "status"], dropna=False).size().to_csv(out / "coverage.csv")
    mechanism_report(df, out, cfg)
    ok = df[df.status == "ok"].copy()
    if ok.empty:
        raise ValueError("No resolvable operating points")
    for k in KEYS:
        if k not in ok:
            ok[k] = "-"
    cols = [k for k in METRICS if k in ok]
    summary = paired_summary(ok, KEYS, cols)
    summary.to_csv(out / "summary.csv", index=False)
    gains(ok, out)
    fusion = ok[ok.model.isin(["equal", "learned"])]
    if len(fusion):
        keys = [
            k for k in KEYS if k not in ["model", "mode", "weights", "normalization"]
        ]
        delta = compare(
            fusion,
            keys,
            fusion.model == "learned",
            ["auroc", "macro_f1", "recall", "far"],
        )
        paired_summary(delta, keys, ["auroc", "macro_f1", "recall", "far"]).to_csv(
            out / "learned_minus_equal.csv", index=False
        )
    plot(summary, out, cfg)
