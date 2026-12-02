"""Frozen weak-interception BKM07 comparison on saved datasets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import beta, binomtest

from qkd_transfer.evaluation import honest_threshold, save_json
from qkd_transfer.physics_monitor import counts
from run_bkm07_final import read


def extract(data):
    pairs = [counts(data, name) for name in ("qber_zc", "qber_xc")]
    return tuple(np.stack(items, axis=1) for items in zip(*pairs))


def tensor(k, n, seeds, shuffle):
    x = np.log1p(np.concatenate([k, n], axis=1)).astype("float32")
    if shuffle:
        for i, seed in enumerate(seeds):
            order = np.random.default_rng(int(seed)).permutation(x.shape[-1])
            x[i] = x[i][:, order]
    return torch.from_numpy(x)


def fit(x, labels):
    torch.manual_seed(704)
    net = nn.Sequential(nn.Conv1d(4, 12, 3, padding=1), nn.ReLU(),
                        nn.Conv1d(12, 12, 3, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(12, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    y = torch.tensor(labels, dtype=torch.float32)
    for _ in range(30):
        for ids in torch.randperm(len(x)).split(32):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids])[:, 0], y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def scores(data, seeds, rates, models):
    k, n = extract(data)
    totals = n.sum(2)
    if (totals == 0).any():
        raise ValueError("Unsupported session-level CTRL basis; investigate coverage")
    # Joint cutoff on the maximum implements either-basis alarm control.
    result = dict(pooled=k.sum((1, 2))/totals.sum(1),
                  either_basis=(k.sum(2)/totals).max(1))
    # A sliding five-window sum preserves adjacency and reduces single-count spikes.
    kw, nw = (np.lib.stride_tricks.sliding_window_view(a, 5, axis=2).sum(-1) for a in (k,n))
    z = (kw-nw*rates)/np.sqrt(np.maximum(nw,1)*rates*(1-rates))
    result["five_window_peak"] = np.where(nw>0,z,-np.inf).max((1,2))
    with torch.no_grad():
        for name, model in models.items():
            x = tensor(k,n,seeds,name=="shuffled_tcn")
            result[name] = torch.cat([model(batch)[:,0] for batch in x.split(256)]).numpy()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--diagnostic", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src, seeds, _ = read(a.source)
    k,n = extract(src)
    tr = src.splits["train"]
    tr = tr[np.isin(src.labels[tr],[0,2])]
    h = tr[src.labels[tr]==0]
    rates = ((k[h].sum((0,2))+.5)/(n[h].sum((0,2))+1)).reshape(1,2,1)
    models = {}
    for name in ("ordered_tcn","shuffled_tcn"):
        x = tensor(k[tr], n[tr], seeds[tr], name=="shuffled_tcn")
        models[name] = fit(x, src.labels[tr]!=0)
    cal = src.splits["cal_B"]
    cal = cal[src.labels[cal]==0]
    refs = {name:honest_threshold(s[cal],.05,upper_bound=np.inf)
            for name,s in scores(src,seeds,rates,models).items()}
    if any(r["insufficient_resolution"] for r in refs.values()):
        raise ValueError("Too few honest calibration sessions")
    save_json(a.out/"lock.json",dict(source=src.provenance,primary=str(a.primary),
        hypothesis="primary stress: ordered TCN gains weak symmetric attacks over pooled CTRL (one-sided paired p<=.05); honest FAR upper95<=.05",
        weak_strength_max=.05, seed=704, epochs=30, rates=rates, references=refs))
    torch.save({k:m.state_dict() for k,m in models.items()},a.out/"weights.pt")
    roots = [("historical",a.source)] + ([("primary",a.primary)] if a.primary else [])
    roots += [("diagnostic",r) for r in a.diagnostic]
    rows, decisions = [], []
    for role,root in roots:
        d, target_seeds, meta = read(root)
        if role=="primary":
            cfg,orig = d.provenance["config"],src.provenance["config"]
            if np.intersect1d(seeds,target_seeds).size or cfg.get("data_seed") in (None,orig.get("data_seed")):
                raise ValueError("Primary seeds overlap or lack provenance")
            for field in ("windows","key_events","source_sha256","hardware_effects","stress_suite"):
                if cfg.get(field) is None or cfg[field]!=orig.get(field):
                    raise ValueError(f"Primary configuration differs in {field}")
        sc = scores(d,target_seeds,rates,models)
        for split in ("test","stress"):
            ids=np.asarray(d.splits.get(split,[]),dtype=int)
            if not len(ids):
                if role=="primary" and split=="stress":
                    raise ValueError("No primary stress split")
                continue
            ids=ids[np.isin(d.labels[ids],[0,1,2])]
            y=d.labels[ids]
            strength=meta.attack_strength.to_numpy()[ids]
            frame=pd.DataFrame(dict(root=str(root),role=role,split=split,seed=target_seeds[ids],
                group=d.groups[ids],label=y,strength=strength))
            alerts={}
            for name,s in sc.items():
                frame[name]=s[ids]
                alerts[name]=s[ids]>refs[name]["threshold"]
            decisions.append(frame)
            for name,alarms in alerts.items():
                fp=int(alarms[y==0].sum())
                nh=int((y==0).sum())
                upper=beta.ppf(.95,fp+1,nh-fp) if fp<nh else 1.
                for band,select in {"weak":strength<=.05,"all":np.ones(len(y),bool)}.items():
                    sel=(y==1)&select
                    diff=alarms[sel].astype(int)-alerts["pooled"][sel].astype(int)
                    g,l=int((diff>0).sum()),int((diff<0).sum())
                    pv=binomtest(g,g+l,.5,alternative="greater").pvalue if g+l else 1.
                    ci=[np.nan,np.nan]
                    if len(diff):
                        rng=np.random.default_rng(704)
                        ci=np.quantile(rng.multinomial(len(diff),[l/len(diff),1-(g+l)/len(diff),g/len(diff)],2000)@np.array([-1,0,1])/len(diff),[.025,.975])
                    verdict="descriptive"
                    if (role,split,name,band)==("primary","stress","ordered_tcn","weak"):
                        verdict="pass" if g>l and pv<=.05 and upper<=.05 else "unconfirmed"
                    rows.append(dict(root=str(root),role=role,split=split,model=name,band=band,
                        attacks=len(diff),hits=int(alarms[sel].sum()),honest=nh,fp=fp,far_upper95=upper,
                        gained=g,lost=l,paired_p=pv,delta_ci_low=ci[0],delta_ci_high=ci[1],verdict=verdict))
    sessions=pd.concat(decisions,ignore_index=True)
    sessions.to_csv(a.out/"scores.csv.gz",index=False)
    # Actual asymmetric leg multipliers are not saved. Keep a session only if
    # its entire possible sum of leg probabilities lies in one fixed band.
    attack=sessions[sessions.label!=0].copy()
    lower=attack.strength*np.where(attack.label==1,2.,.7)
    upper=attack.strength*np.where(attack.label==1,2.,1.4)
    edges=[0,.1,.4,2.]
    low_bin=pd.cut(lower,edges)
    high_bin=pd.cut(upper,edges)
    attack["leg_sum_band"]=low_bin.astype(str).where(low_bin==high_bin,"ambiguous")
    for name in refs:
        attack[name]=attack[name]>refs[name]["threshold"]
    grouped=attack.groupby(["root","split","leg_sum_band","label"])[list(refs)]
    grouped.agg(["size","sum","mean"]).to_csv(a.out/"profile_bands.csv")
    result=pd.DataFrame(rows)
    result.to_csv(a.out/"results.csv",index=False)
    print(result.query("split=='stress' and band=='weak'")[["root","model","hits","attacks","fp","honest","verdict"]].to_string(index=False))


if __name__=="__main__":
    main()
