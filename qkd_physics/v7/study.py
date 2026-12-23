"""Fixed training schedules. No selection or tuning on target test predictions."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from .data import Scale, budget, ratio
from .models import (
    count_targets,
    train,
    predict,
    forecast_nll,
    summary,
    cusum,
    physical_score,
    ecdf,
)
from .evaluation import evaluate


def merge(arrays, ps, views, split):
    return np.concatenate([arrays[p][views[p].splits[split]] for p in ps])


def fit_inputs(views, ps):
    return [
        merge({p: getattr(v, name) for p, v in views.items()}, ps, views, "train")
        for name in ("x", "support", "y", "code")
    ]


def get_ref(values, ps, views):
    # Alternate sources in multi-source calibration. Freeze the mixture before evaluation.
    parts = [values[p][views[p].splits["cal_B"]] for p in ps]
    if len(set(map(len, parts))) != 1:
        raise ValueError("Equal calibration sizes required")
    return np.stack(parts, axis=1).reshape(-1)


def source_scores(views, ps, rich, seed, cfg, folder):
    x, n, y, pid = fit_inputs(views, ps)
    scale = Scale.fit(x, n, y)
    z = {p: scale.transform(v.x, v.support, rich) for p, v in views.items()}
    tr = merge(z, ps, views, "train")
    tab = summary(tr)
    tabular = {p: summary(v) for p, v in z.items()}
    scores = {}
    parents = {}
    for name in cfg["models"]:
        if name in ("mlp", "tcn"):
            net = train(name, tr, pid, y, seed, cfg)
            if name == "tcn" and cfg.get("opportunity_weight", 0) > 0:
                opportunity = merge(
                    {p: v.undisclosed for p, v in views.items()}, ps, views, "train"
                )
                if opportunity.sum() > 0:
                    extra = train(name, tr, pid, y, seed, cfg, opportunity=opportunity)
                    scores["opportunity_tcn"] = {
                        p: predict(extra, z[p], v.code)[0] for p, v in views.items()
                    }
            parents[name] = net.state_dict()
            scores[name] = {p: predict(net, z[p], v.code)[0] for p, v in views.items()}
            torch.save(
                dict(
                    state={k: v.cpu() for k, v in net.state_dict().items()},
                    mean=scale.mean.tolist(),
                    sd=scale.sd.tolist(),
                    seen=scale.seen.tolist(),
                    rich=rich,
                    kind=name,
                    protocols=list(ps),
                ),
                folder / (name + ".pt"),
            )
        elif name in ("logistic", "xgboost"):
            if name == "logistic":
                estimator = LogisticRegression(max_iter=1500)
            else:
                from xgboost import XGBClassifier

                estimator = XGBClassifier(
                    n_estimators=80, max_depth=3, n_jobs=1, random_state=seed
                )
            w = np.zeros(len(y))
            for ip in np.unique(pid):
                for label in (0, 1):
                    sel = (pid == ip) & (y == label)
                    w[sel] = len(y) / (2 * len(ps) * sel.sum())
            estimator.fit(tab, y, sample_weight=w)
            scores[name] = {
                p: estimator.predict_proba(a)[:, 1] for p, a in tabular.items()
            }
        else:
            raise ValueError(name)
    scores["cusum"] = {p: cusum(a) for p, a in z.items()}
    scores["residual"] = {p: physical_score(a) for p, a in z.items()}
    scores["qber"] = {
        p: ratio((v.x[..., 0] * v.support[..., 0]).sum(1), v.support[..., 0].sum(1))
        for p, v in views.items()
    }
    # Count empty sessions explicitly. QBER baseline uses honest mean fallback.
    for p, v in views.items():
        scores["qber"][p][v.support[..., 0].sum(1) == 0] = scale.mean[0]
    if "tcn" in scores:
        iso = IsolationForest(n_estimators=64, n_jobs=1, random_state=seed).fit(
            tab[y == 0]
        )
        scores["one_class"] = {p: -iso.score_samples(a) for p, a in tabular.items()}
        # Separate source validation from honest conformal calibration.
        val = merge({p: v.y for p, v in views.items()}, ps, views, "val")
        refs = np.flatnonzero(val == 0)[::2]
        keep = np.ones(len(val), bool)
        keep[refs] = False
        channels = ["one_class", "tcn", "residual"]
        ranked = {p: [] for p in views}
        for name in channels:
            ref = merge(scores[name], ps, views, "val")[refs]
            for p in views:
                ranked[p].append(ecdf(ref, scores[name][p]))
        ranked = {p: np.column_stack(v) for p, v in ranked.items()}
        matrix = merge(ranked, ps, views, "val")
        learner = LogisticRegression(class_weight="balanced").fit(
            matrix[keep], val[keep]
        )
        scores["equal"] = {p: a.mean(1) for p, a in ranked.items()}
        scores["learned"] = {
            p: learner.predict_proba(a)[:, 1] for p, a in ranked.items()
        }
        scores["half_half"] = {p: a[:, :2].mean(1) for p, a in ranked.items()}
    return scores, parents, scale


def few_shot(views, target, scale, parents, seed, cfg, base, utility, folder):
    v = views[target]
    for frac in cfg["budgets"]:
        ids = budget(v, frac, seed)
        y = v.y[ids]
        meta = dict(
            base,
            regime="few",
            target=target,
            fraction=frac,
            train_labels=len(y),
            honest_train=int((y == 0).sum()),
            val_labels=0,
        )
        np.save(folder / f"budget_{target}_{frac}.npy", ids)
        if len(np.unique(y)) < 2:
            yield dict(meta, status="single_class_budget")
            continue
        target_scale = Scale.fit(v.x[ids], v.support[ids], y)
        for norm, scaler in [("target", target_scale), ("source", scale)]:
            z = scaler.transform(v.x, v.support, False)
            for kind in ["logistic", *parents]:
                designs = [("random", "full")]
                if kind != "logistic":
                    designs.extend(("pretrained", m) for m in cfg["modes"])
                for weights, mode in designs:
                    row = dict(
                        meta, model=kind, weights=weights, normalization=norm, mode=mode
                    )
                    if kind == "logistic":
                        clf = LogisticRegression(
                            max_iter=1500, class_weight="balanced"
                        ).fit(summary(z[ids]), y)
                        s = clf.predict_proba(summary(z))[:, 1]
                    else:
                        init = parents[kind] if weights == "pretrained" else None
                        net = train(kind, z[ids], v.code[ids], y, seed, cfg, init, mode)
                        s = predict(net, z, v.code)[0]
                    cal = s[v.splits["cal_B"]]
                    yield from evaluate(
                        row,
                        v,
                        s,
                        cal,
                        "target_reference",
                        [len(cal)],
                        cfg,
                        True,
                        utility[target],
                    )


def run_sources(views, ps, rich, seed, cfg, base, folder, utility):
    scores, parents, scale = source_scores(views, ps, rich, seed, cfg, folder)
    base = dict(
        base,
        source="+".join(ps),
        schema="rich" if rich else "common",
        fraction=0.0,
        source_train=sum(len(views[p].splits["train"]) for p in ps),
    )
    for p, v in views.items():
        if len(ps) == 2 and p in ps:
            continue
        if len(ps) == 1 and rich and p not in ps:
            continue
        regime = (
            "joint"
            if len(ps) == 3
            else "lopo" if len(ps) == 2 else "within" if p in ps else "zero"
        )
        if regime == "lopo" and rich:
            continue
        archive = {}
        for name, values in scores.items():
            val_n = (
                sum(len(views[t].splits["val"]) for t in ps)
                if name in ("equal", "learned", "half_half")
                else 0
            )
            meta = dict(
                dict(base, fraction=1.0 if p in ps else 0.0),
                regime=regime,
                model=name,
                source_val=val_n,
                train_labels=len(v.splits["train"]) if p in ps else 0,
                val_labels=len(v.splits["val"]) if p in ps and val_n else 0,
            )
            s = values[p]
            prob = name in (
                "logistic",
                "mlp",
                "tcn",
                "xgboost",
                "learned",
                "opportunity_tcn",
            )
            archive[name + "_test"] = s[v.splits["test"]]
            archive[name + "_target_cal"] = s[v.splits["cal_B"]]
            if p not in ps:
                cal = get_ref(values, ps, views)
                archive[name + "_source_cal"] = cal
                yield from evaluate(
                    meta, v, s, cal, "source_frozen", [len(cal)], cfg, prob, utility[p]
                )
            cal = s[v.splits["cal_B"]]
            yield from evaluate(
                meta,
                v,
                s,
                cal,
                "target_reference",
                cfg["cal_sizes"] + [len(cal)],
                cfg,
                prob,
                utility[p],
            )
        np.savez_compressed(
            folder / (p + ".npz"),
            groups=v.groups[v.splits["test"]],
            labels=v.labels[v.splits["test"]],
            **archive,
        )
        if regime == "zero" and base["disclosure"] == cfg["primary_disclosure"]:
            yield from few_shot(
                views, p, scale, parents, seed, cfg, base, utility, folder
            )


def mechanism(v, seed, cfg, base, utility):
    tr = v.splits["train"]
    test = v.splits["test"]
    honest = test[v.y[test] == 0]
    scale = Scale.fit(v.x[tr], v.support[tr], v.y[tr])
    q, n = count_targets(v.x, v.support)
    mu = v.audit["provenance"]["config"].get("public_intensities")
    if v.p == "bb84" and (not mu or not mu[0] > mu[1] > mu[2] == 0):
        raise ValueError("Cannot evaluate decoy constraint without public intensities")
    for rich in [False, True]:
        z = scale.transform(v.x, v.support, rich)
        for penalty in [False, True]:
            net = train(
                "tcn",
                z[tr],
                v.code[tr],
                v.y[tr],
                seed,
                cfg,
                aux=(q[tr], n[tr], v.p, mu, penalty),
            )
            s, next_logits = predict(net, z, v.code)
            nll = float(
                forecast_nll(
                    next_logits[honest],
                    torch.tensor(q[honest]),
                    torch.tensor(n[honest]),
                )
            )
            meta = dict(
                base,
                source=v.p,
                regime="physics",
                schema="rich" if rich else "common",
                model="constrained" if penalty else "free",
                forecast_nll=nll,
                fraction=1.0,
                train_labels=len(tr),
                val_labels=0,
            )
            cal = s[v.splits["cal_B"]]
            yield from evaluate(
                meta, v, s, cal, "target_reference", [len(cal)], cfg, True, utility[v.p]
            )


def heldout(v, seed, cfg, base, utility):
    """Exclude one local positive class from training, then score it and honest sessions."""
    from dataclasses import replace

    test = v.splits["test"]
    train_ids = v.splits["train"]
    for k in np.unique(v.labels[train_ids]):
        if k == 0:
            continue
        ids = train_ids[v.labels[train_ids] != k]
        keep = test[np.isin(v.labels[test], [0, k])]
        if set(v.labels[keep]) != {0, k}:
            raise ValueError("Held-out class missing")
        view = replace(v, splits={**v.splits, "train": ids, "test": keep})
        scale = Scale.fit(v.x[ids], v.support[ids], v.y[ids])
        z = scale.transform(v.x, v.support, True)
        tab = summary(z)
        for kind in ["tcn", "logistic"]:
            if kind == "tcn":
                net = train(kind, z[ids], v.code[ids], v.y[ids], seed, cfg)
                s = predict(net, z, v.code)[0]
            else:
                clf = LogisticRegression(max_iter=1500, class_weight="balanced").fit(
                    tab[ids], v.y[ids]
                )
                s = clf.predict_proba(tab)[:, 1]
            meta = dict(
                base,
                source=v.p,
                regime="heldout_label_" + str(k),
                schema="rich",
                model=kind,
                fraction=1.0,
                train_labels=len(ids),
                val_labels=0,
            )
            cal = s[v.splits["cal_B"]]
            yield from evaluate(
                meta,
                view,
                s,
                cal,
                "target_reference",
                [len(cal)],
                cfg,
                True,
                utility[v.p],
            )
