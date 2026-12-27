"""Source-compatible QKD cross-protocol experimental runner.

Uses the ORIGINAL qkd_transfer loader, feature view, preprocessor, and metrics.
Only model architecture and training loop are new. Synthetic smoke performance
must not be presented as real research results. Never modifies old data roots.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch.nn import functional as F
from qkd_transfer.data import load_runs, label_budget
from qkd_transfer.evaluation import (bootstrap, calibrate_temperature,
                                     honest_threshold, metrics, save_json,
                                     temperature_score)
from qkd_transfer.features import Preprocessor, features
from .models import PROTOCOLS, ProtocolDetector

@dataclass
class Cfg:
    schema: str = "common"
    normalization: str = "standard"
    hidden: int = 32
    scales: tuple = (1, 2, 4)
    epochs: int = 100
    patience: int = 10
    batch_size: int = 32
    lr: float = 0.001
    weight_decay: float = 0.0001
    alpha: float = 0.05
    bootstrap: int = 1000
    domain_lambda: float = 0.1
    adversarial_weight: float = 0.15
    routing: str = "explicit"
    lora_rank: int = 4
    modes: tuple = ("shared", "dann", "shared_private", "moe")
    regimes: tuple = ("within", "zero_shot", "few_shot", "lopo", "joint", "honest_reference")
    seeds: tuple = (0, 1, 2, 3, 4)
    budgets: tuple = (5, 20, 100, -1)
    adaptation: tuple = ("head_only", "lora", "full")
    evaluate_stress: bool = False

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def prepare(bundles, subset, split, schema):
    rows = []
    for protocol in subset:
        data = bundles[protocol]
        x, mask, names = features(data, schema)
        ids = data.splits[split]
        rows.append((x[ids], mask[ids], data.binary[ids],
                     data.groups[ids], [protocol] * len(ids), names))
    if len({tuple(part[-1]) for part in rows}) != 1:
        raise ValueError("Source feature names differ: strict cross-protocol mapping invalid")
    return (np.concatenate([p[0] for p in rows]),
            np.concatenate([p[1] for p in rows]),
            np.concatenate([p[2] for p in rows]),
            np.concatenate([p[3] for p in rows]),
            sum([p[4] for p in rows], []), rows[0][-1])

def target_subset(data, ids, schema):
    x, m, names = features(data, schema)
    return x[ids], m[ids], data.binary[ids], data.groups[ids], [data.protocol] * len(ids), names

def normalize_fit(train, cfg):
    x, m, y, groups, protocols, names = train
    eligible = y == 0 if cfg.normalization == "honest" else np.ones(len(y), dtype=bool)
    return Preprocessor.fit(x[eligible], m[eligible], groups[eligible], names, cfg.normalization)

def torch_batches(data, device, batch, seed=None):
    x,mask,y,groups,protocols,_=data
    ids=np.arange(len(y))
    if seed is not None:
        np.random.default_rng(seed).shuffle(ids)
    for start in range(0,len(ids),batch):
        subset=ids[start:start+batch]
        yield (torch.as_tensor(x[subset], device=device),
               torch.as_tensor(mask[subset], device=device),
               torch.as_tensor(y[subset], device=device, dtype=torch.float32),
               [protocols[int(i)] for i in subset])

def transform(tup, norm):
    x,m,y,groups,protocols,names=tup
    if names != norm.names:
        raise ValueError("Features incompatible with source normalizer")
    return (norm.transform(x,m),m,y,groups,protocols,names)

def scores(model, data, device, batch_size=64):
    # The original training/checkpoint writer stores weights on CPU.
    # Always place the loaded model on the requested inference device.
    # Otherwise CUDA evaluation after save_fit()/resume fails with a device mismatch.
    model.to(device)
    model.eval()
    result=[]
    with torch.inference_mode():
        for x,m,y,protocol in torch_batches(data,device,batch_size):
            result.append(model(x,m,protocol)["logits"].sigmoid().cpu().numpy())
    return np.concatenate(result) if result else np.empty(0)

def train_model(model, train, val, cfg, device, seed, strategy="full"):
    """Original groups/validation, new architecture. Validation never uses target test."""
    seed_all(seed)
    model=model.to(device)
    params=model.adaptation_parameters(strategy)
    if not params:
        raise ValueError("No trainable parameters")
    optimizer=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=cfg.weight_decay)
    train_protocols=model.training_protocols
    best=float("inf")
    best_state=copy.deepcopy(model.state_dict())
    patience=0
    history=[]
    for epoch in range(cfg.epochs):
        model.train()
        cumulative=0.0
        n=0
        for x,m,y,protocols in torch_batches(train,device,cfg.batch_size,seed+10007*epoch):
            optimizer.zero_grad(set_to_none=True)
            output=model(x,m,protocols,cfg.domain_lambda)
            weights=torch.where(y>0,0.5/max(1,int((y>0).sum())),0.5/max(1,int((y==0).sum())))
            loss=(F.binary_cross_entropy_with_logits(output["logits"],y,reduction="none")*weights).sum()
            domain=output.get("domain_logits")
            honest=(y==0)
            # During LOPO few-shot adaptation, target is not among source domains.
            # Do not invent a source-domain label for the unseen target.
            known=torch.tensor([p in train_protocols for p in protocols],device=device,dtype=torch.bool)
            domain_valid=honest & known
            if domain is not None and domain_valid.any() and cfg.adversarial_weight>0:
                labels=torch.tensor([train_protocols.index(p) if p in train_protocols else 0
                                     for p in protocols],device=device)
                loss=loss+cfg.adversarial_weight*F.cross_entropy(domain[domain_valid],
                                                                   labels[domain_valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.0)
            optimizer.step()
            cumulative+=float(loss.detach())*len(y)
            n+=len(y)
        truth=val[2]
        prob=scores(model,val,device,cfg.batch_size)
        if not np.isfinite(prob).all(): raise ValueError("Non-finite model predictions")
        value=log_loss(truth,prob,labels=[0,1])
        history.append(dict(epoch=epoch+1,training_objective=cumulative/max(1,n),validation_log_loss=float(value)))
        if value < best - 1e-4:
            best=float(value)
            best_state=copy.deepcopy(model.state_dict())
            patience=0
        else:
            patience+=1
            if patience>=cfg.patience: break
    model.load_state_dict(best_state)
    model.cpu()
    return model,history

def fit_calibration(model,norm,bundles,source,cfg,device):
    a=transform(prepare(bundles,source,"cal_A",cfg.schema),norm)
    b=transform(prepare(bundles,source,"cal_B",cfg.schema),norm)
    probability=scores(model,a,device)
    temperature=calibrate_temperature(a[2],probability)
    honest=b[2]==0
    if not honest.any(): raise ValueError("Need source honest calibration sessions")
    transformed=temperature_score(scores(model,b,device)[honest],temperature)
    lock=honest_threshold(transformed,cfg.alpha)
    lock["temperature"]=float(temperature)
    lock["cal_A_groups"]=a[3].tolist()
    lock["honest_cal_B_groups"]=b[3][honest].tolist()
    return lock

def safe_json(value):
    if isinstance(value,dict):return {str(k):safe_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe_json(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    return value

def save_fit(path,model,norm,history,lock,metadata):
    path.mkdir(parents=True,exist_ok=True)
    temp=path/"weights.tmp.pt"
    torch.save(model.cpu().state_dict(),temp)
    os.replace(temp,path/"weights.pt")
    np.savez_compressed(path/"preprocessor.npz",mean=norm.mean,std=norm.std)
    save_json(path/"metadata.json",safe_json(dict(**metadata,normalizer_mode=norm.mode,
                       feature_names=norm.names,fit_groups=norm.fit_groups,
                       parameters=model.parameter_counts(),
                       checkpoint_sha256=sha256(path/"weights.pt"))))
    save_json(path/"calibration.json",safe_json(lock))
    pd.DataFrame(history).to_csv(path/"training_history.csv",index=False)

def evaluate(model,norm,lock,data,cfg,device,path,regime,source,seed,budget=None,
             target_honest=False,split="test"):
    """Target_honest only reads target honest cal_B; never target test labels."""
    if path.exists() and any(path.iterdir()):
        if (path/"metrics.json").is_file() and (path/"predictions.npz").is_file():
            return json.loads((path/"metrics.json").read_text())
        raise FileExistsError("Incomplete evaluation directory, manual recovery required: "+str(path))
    test=transform(prepare({data.protocol:data},[data.protocol],split,cfg.schema),norm)
    score=temperature_score(scores(model,test,device),lock["temperature"])
    threshold=lock["threshold"]
    calibration_groups=lock["honest_cal_B_groups"]
    if target_honest:
        honest_cal=transform(prepare({data.protocol:data},[data.protocol],"cal_B",cfg.schema),norm)
        s=temperature_score(scores(model,honest_cal,device),lock["temperature"])
        selected=honest_cal[2]==0
        threshold=honest_threshold(s[selected],cfg.alpha)["threshold"]
        calibration_groups=honest_cal[3][selected].tolist()
    if set(test[3]) & set(calibration_groups):
        raise ValueError("Evaluation sessions overlap threshold-calibration groups")
    measured=metrics(test[2],score,threshold)
    interval=bootstrap(test[2],score,test[3],threshold,cfg.bootstrap,seed)
    path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(path/"predictions.npz",groups=test[3],labels=test[2],
                        original_labels=data.labels[data.splits[split]],score=score,
                        threshold=float(threshold))
    record=dict(regime=regime,source=source,target=data.protocol,seed=seed,
                schema=cfg.schema,normalization=cfg.normalization,input_feature_count=len(test[-1]),
                budget=budget,model=model.mode,routing=model.routing,
                target_honest_adaptation=target_honest,split=split,
                metrics=measured,bootstrap=interval,threshold=float(threshold),
                test_groups_sha256=hashlib.sha256(test[3].tobytes()).hexdigest(),
                calibration_group_count=len(calibration_groups),
                checkpoint_experiment="new (not legacy)")
    save_json(path/"metrics.json",safe_json(record))
    return record

def training_run(root,bundles,sources,cfg,mode,seed,device,regime,name,
                 train_override=None,init_state=None,strategy="full",budget=None):
    path=root/"runs"/name/f"{mode}_seed{seed}"
    if path.exists():
        metadata=path/"metadata.json"; weights=path/"weights.pt"; lockfile=path/"calibration.json"
        if not all(f.is_file() for f in (metadata,weights,lockfile,path/"preprocessor.npz")):
            raise FileExistsError("Interrupted partial training needs manual inspection: "+str(path))
        meta=json.loads(metadata.read_text())
        if meta["checkpoint_sha256"] != sha256(weights):
            raise ValueError("Existing checkpoint content changed: "+str(weights))
        names=meta["feature_names"]
        normfile=path/"preprocessor.npz"
        with np.load(normfile,allow_pickle=False) as z:
            norm=Preprocessor(meta["normalizer_mode"],z["mean"],z["std"],
                              meta["fit_groups"],names)
        model=ProtocolDetector(len(names),hidden=cfg.hidden,mode=mode,
                   routing=cfg.routing,lora_rank=cfg.lora_rank,scales=cfg.scales,
                   training_protocols=meta["trained_experts"])
        model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
        return model,norm,json.loads(lockfile.read_text()),path
    train=train_override or prepare(bundles,sources,"train",cfg.schema)
    val=prepare(bundles,sources,"val",cfg.schema)
    if len(set(train[2]))!=2 or len(set(val[2]))!=2:
        raise ValueError("Both binary classes needed in train and validation")
    if init_state is None:
        norm=normalize_fit(train,cfg)
    else:
        norm=copy.deepcopy(init_state[1])
    train=transform(train,norm);val=transform(val,norm)
    # Set seed BEFORE weight initialization, not just before training.
    seed_all(seed)
    model=ProtocolDetector(len(train[-1]),hidden=cfg.hidden,mode=mode,
                           routing=cfg.routing,lora_rank=cfg.lora_rank,scales=cfg.scales,
                           training_protocols=sources)
    if init_state is not None:
        model=copy.deepcopy(init_state[0])
    started=time.perf_counter()
    model,history=train_model(model,train,val,cfg,device,seed,strategy)
    seconds=time.perf_counter()-started
    lock=fit_calibration(model,norm,bundles,sources,cfg,device)
    save_fit(path,model,norm,history,lock,metadata=dict(regime=regime,source_protocols=sources,
         seed=seed,mode=mode,training_seconds=seconds,actual_epochs=len(history),
         training_run_count=len(train[2]),validation_run_count=len(val[2]),
         train_groups_sha256=hashlib.sha256(train[3].tobytes()).hexdigest(),budget=budget,
         adaptation_strategy=strategy,trained_experts=list(model.training_protocols)))
    return model,norm,lock,path

def fingerprint(root,config,args,bundles):
    source=Path(__file__).resolve().parent.parent
    return dict(config=vars(config),protocols=list(bundles),
        sha256={str(p.relative_to(source)):sha256(p) for p in
                [source/"qkd_cross_protocol"/"models.py",source/"qkd_cross_protocol"/"runner.py"]},
        datasets={p:data.provenance for p,data in bundles.items()},
        data_root=str(Path(args.data_root).resolve()))

def plan(cfg,bundles):
    source_jobs=(3 if any(x in cfg.regimes for x in ("within","zero_shot","few_shot","honest_reference")) else 0)
    lopo_jobs=3 if any(x in cfg.regimes for x in ("lopo", "lopo_few_shot")) else 0
    joint_jobs=1 if "joint" in cfg.regimes else 0
    n=(source_jobs+lopo_jobs+joint_jobs)*len(cfg.modes)*len(cfg.seeds)
    n_fewshot=(3*2*len(cfg.modes)*len(cfg.seeds)*len(cfg.budgets)*(1+len(cfg.adaptation))) if "few_shot" in cfg.regimes else 0
    if "lopo_few_shot" in cfg.regimes:
        n_fewshot += 3*len(cfg.modes)*len(cfg.seeds)*len(cfg.budgets)*(1+len(cfg.adaptation))
    total_bytes=sum(d.num.nbytes+d.den.nbytes for d in bundles.values())
    return dict(fit_jobs_before_fewshot=n,potential_fewshot_jobs=n_fewshot,first_stage_max_epochs=cfg.epochs,
                input_arrays_gib=total_bytes/(1024**3),
                result_files="new output only; actual artifact size must be measured in pilot",
                wall_time="unavailable until a source-compatible small training pilot completes",
                session_counts={p:len(d.labels) for p,d in bundles.items()},
                split_counts={p:{k:len(v) for k,v in d.splits.items()} for p,d in bundles.items()})

def load_config(path):
    raw=json.loads(Path(path).read_text())
    cfg=Cfg(**{k:tuple(v) if k in {"modes","regimes","seeds","budgets","adaptation","scales"} else v
               for k,v in raw.items()})
    if any(x not in ("within","zero_shot","few_shot","lopo","lopo_few_shot","joint","honest_reference") for x in cfg.regimes):
        raise ValueError("Unsupported evaluation regime")
    if cfg.schema not in ("qber","common","common_support","shared_observables","full","specific"):
        raise ValueError("Unknown original feature schema")
    if cfg.schema in ("full","specific") and any(
        r not in ("within","joint") for r in cfg.regimes):
        raise ValueError("Full/specific only within/joint: not portable to strict transfer")
    if not cfg.scales or any(int(k)<1 for k in cfg.scales):
        raise ValueError("Causal TCN scales must be positive")
    if cfg.normalization not in ("raw","standard","honest"):
        raise ValueError("Unsupported normalization")
    if cfg.epochs<1 or cfg.patience<1 or cfg.alpha<=0 or cfg.alpha>=1:
        raise ValueError("Invalid training or alarm configuration")
    if not cfg.modes or any(x not in ("shared","dann","shared_private","moe") for x in cfg.modes):
        raise ValueError("Unsupported mode")
    return cfg

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["plan","run","report"])
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--config",default="configs/cross_protocol_pilot.json")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--resume",action="store_true",
                        help="Resume matching manifest; completed model fits/evaluations reused")
    args=parser.parse_args(argv)
    data=Path(args.data_root).resolve();out=Path(args.out).resolve()
    if out==data or out in data.parents or data in out.parents:
        raise ValueError("Choose a sibling output directory, NEVER original data root")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    cfg=load_config(args.config)
    bundles={p:load_runs(data,p) for p in PROTOCOLS}
    manifest=fingerprint(out,cfg,args,bundles)
    overview=plan(cfg,bundles)
    print(json.dumps(safe_json(overview),indent=2))
    if args.command=="plan":return
    if args.command=="report":
        for path in out.rglob("metrics.json"):
            record=json.loads(path.read_text());row=dict(**{k:v for k,v in record.items() if k!="metrics" and k!="bootstrap"},**record["metrics"])
            print(json.dumps(safe_json(row)))
        return
    if out.exists() and any(out.iterdir()):
        previous=out/"manifest.json"
        if not args.resume or not previous.is_file():
            raise FileExistsError("Output exists, pass --resume only for a matching manifest")
        if json.loads(previous.read_text()) != safe_json(manifest):
            raise ValueError("Source/model/data/config changed; use a fresh output root")
    else:
        out.mkdir(parents=True,exist_ok=True)
        save_json(out/"manifest.json",safe_json(manifest))
    lockfile=out/"process.lock"
    try:
        descriptor=os.open(lockfile,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
    except FileExistsError:
        raise RuntimeError("Another run or stale lock exists; inspect process.lock, never override blindly")
    os.write(descriptor,str(os.getpid()).encode())
    os.close(descriptor)
    records=[]
    scratch_cache={}
    for mode in cfg.modes:
        for seed in cfg.seeds:
            if any(x in cfg.regimes for x in ("within","zero_shot","few_shot","honest_reference")):
                for source in PROTOCOLS:
                    model,norm,lock,path=training_run(out,bundles,[source],cfg,mode,seed,args.device,"source",f"source_{source}")
                    targets=[source] if "within" in cfg.regimes else []
                    if "zero_shot" in cfg.regimes:targets+=list(p for p in PROTOCOLS if p!=source)
                    for target in dict.fromkeys(targets):
                        regime="within" if target==source else "zero_shot"
                        r=evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                   path/f"{regime}_{target}",regime,[source],seed)
                        records.append(r)
                        if cfg.evaluate_stress and "stress" in bundles[target].splits:
                            records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                path/f"{regime}_{target}_stress",regime+"_stress",[source],seed,
                                split="stress"))
                        if target != source and "honest_reference" in cfg.regimes:
                            records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                   path/f"honest_reference_{target}","honest_reference",[source],seed,
                                   target_honest=True))
                            if cfg.evaluate_stress and "stress" in bundles[target].splits:
                                records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                    path/f"honest_reference_{target}_stress","honest_reference_stress",[source],seed,
                                    target_honest=True,split="stress"))
                    if "few_shot" in cfg.regimes:
                        for target in PROTOCOLS:
                            if target == source: continue
                            for budget in cfg.budgets:
                                try:
                                    selected=label_budget(bundles[target],int(budget),seed)
                                except ValueError as error:
                                    missing=out/"unavailable"/f"{mode}_seed{seed}_{source}_to_{target}_budget{budget}.json"
                                    save_json(missing,{"status":"unavailable","reason":str(error)})
                                    continue
                                chosen=target_subset(bundles[target],selected,cfg.schema)
                                scratch_name=f"scratch_{target}_budget{budget}"
                                scratch_key=(mode,seed,target,budget)
                                if scratch_key not in scratch_cache:
                                    sc_model,sc_norm,sc_lock,sc_folder=training_run(
                                        out,bundles,[target],cfg,mode,seed,args.device,
                                        "few_shot",scratch_name,train_override=chosen,budget=budget)
                                    sc_record=evaluate(sc_model,sc_norm,sc_lock,bundles[target],cfg,args.device,
                                         sc_folder/"test","few_shot_scratch",[target],seed,budget=budget)
                                    records.append(sc_record)
                                    scratch_cache[scratch_key]=(sc_record,sc_folder)
                                sc_record,sc_folder=scratch_cache[scratch_key]
                                for strategy in cfg.adaptation:
                                    if strategy=="lora" and cfg.lora_rank==0: continue
                                    name=f"transfer_{source}_to_{target}_budget{budget}_{strategy}"
                                    ft_model,ft_norm,ft_lock,ft_folder=training_run(
                                        out,bundles,[target],cfg,mode,seed,args.device,"few_shot",
                                        name,train_override=chosen,init_state=(model,norm),
                                        strategy=strategy,budget=budget)
                                    trained=evaluate(ft_model,ft_norm,ft_lock,bundles[target],cfg,args.device,
                                        ft_folder/"test","few_shot_transfer",[source],seed,budget=budget)
                                    records.append(trained)
                                    with np.load(sc_folder/"test"/"predictions.npz",allow_pickle=False) as a, \
                                         np.load(ft_folder/"test"/"predictions.npz",allow_pickle=False) as b:
                                        if not np.array_equal(a["groups"],b["groups"]):
                                            raise ValueError("Scratch/transfer target groups differ")
                                        paired=bootstrap(b["labels"],b["score"],b["groups"],
                                         float(b["threshold"]),cfg.bootstrap,seed,
                                         a["score"],float(a["threshold"]))
                                    difference={k:trained["metrics"][k]-sc_record["metrics"][k]
                                        for k in ("macro_f1","attack_recall","honest_false_alarm_rate",
                                                  "auroc","average_precision")}
                                    save_json(ft_folder/"test"/"paired_gain.json",safe_json(
                                        {"source":source,"target":target,"seed":seed,"budget":budget,
                                         "method":strategy,"point":difference,"paired_bootstrap":paired,
                                         "total_supervised_training_runs":len(selected),
                                         "validation_and_calibration_labels_additional":True}))
            if "lopo" in cfg.regimes or "lopo_few_shot" in cfg.regimes:
                for target in PROTOCOLS:
                    sources=[p for p in PROTOCOLS if p!=target]
                    model,norm,lock,path=training_run(out,bundles,sources,cfg,mode,seed,args.device,"lopo",f"lopo_{target}")
                    if "lopo" in cfg.regimes:
                        records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                                path/f"test_{target}","lopo",sources,seed))
                        if cfg.evaluate_stress and "stress" in bundles[target].splits:
                            records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                path/f"stress_{target}","lopo_stress",sources,seed,split="stress"))
                    if "lopo_few_shot" in cfg.regimes:
                        for budget in cfg.budgets:
                            try:
                                selected=label_budget(bundles[target],int(budget),seed)
                            except ValueError as error:
                                save_json(out/"unavailable"/f"lopo_{mode}_seed{seed}_{target}_budget{budget}.json",
                                          {"status":"unavailable","reason":str(error)})
                                continue
                            chosen=target_subset(bundles[target],selected,cfg.schema)
                            scratch_name=f"scratch_{target}_budget{budget}"
                            scratch_key=(mode,seed,target,budget)
                            if scratch_key not in scratch_cache:
                                sc_model,sc_norm,sc_lock,sc_folder=training_run(
                                    out,bundles,[target],cfg,mode,seed,args.device,
                                    "lopo_few_shot",scratch_name,train_override=chosen,budget=budget)
                                sc_record=evaluate(sc_model,sc_norm,sc_lock,bundles[target],cfg,args.device,
                                    sc_folder/"test","lopo_few_shot_scratch",[target],seed,budget=budget)
                                records.append(sc_record)
                                scratch_cache[scratch_key]=(sc_record,sc_folder)
                            sc_record,sc_folder=scratch_cache[scratch_key]
                            for strategy in cfg.adaptation:
                                name=f"lopo_transfer_{'+'.join(sources)}_to_{target}_budget{budget}_{strategy}"
                                ft_model,ft_norm,ft_lock,ft_folder=training_run(
                                    out,bundles,[target],cfg,mode,seed,args.device,"lopo_few_shot",
                                    name,train_override=chosen,init_state=(model,norm),
                                    strategy=strategy,budget=budget)
                                trained=evaluate(ft_model,ft_norm,ft_lock,bundles[target],cfg,args.device,
                                    ft_folder/"test","lopo_few_shot_transfer",sources,seed,budget=budget)
                                records.append(trained)
                                with np.load(sc_folder/"test"/"predictions.npz",allow_pickle=False) as a, \
                                     np.load(ft_folder/"test"/"predictions.npz",allow_pickle=False) as b:
                                    if not np.array_equal(a["groups"],b["groups"]):
                                        raise ValueError("LOPO scratch/transfer groups differ")
                                    paired=bootstrap(b["labels"],b["score"],b["groups"],
                                                     float(b["threshold"]),cfg.bootstrap,seed,
                                                     a["score"],float(a["threshold"]))
                                difference={k:trained["metrics"][k]-sc_record["metrics"][k]
                                            for k in ("macro_f1","attack_recall",
                                                      "honest_false_alarm_rate","auroc","average_precision")}
                                save_json(ft_folder/"test"/"paired_gain.json",safe_json(
                                    {"source":sources,"target":target,"seed":seed,"budget":budget,
                                     "method":strategy,"point":difference,"paired_bootstrap":paired,
                                     "total_supervised_training_runs":len(selected),
                                     "validation_and_calibration_labels_additional":True}))
            if "joint" in cfg.regimes:
                model,norm,lock,path=training_run(out,bundles,list(PROTOCOLS),cfg,mode,seed,args.device,"joint","joint")
                for target in PROTOCOLS:
                    records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                                            path/f"test_{target}","joint",list(PROTOCOLS),seed))
                    if cfg.evaluate_stress and "stress" in bundles[target].splits:
                        records.append(evaluate(model,norm,lock,bundles[target],cfg,args.device,
                            path/f"stress_{target}","joint_stress",list(PROTOCOLS),seed,split="stress"))
    rows=[]
    for r in records:
        rows.append({**{k:v for k,v in r.items() if k not in ("metrics","bootstrap")},**r["metrics"]})
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    save_json(out/"completion.json",dict(completed=True,fit_jobs=overview["fit_jobs_before_fewshot"],
             saved_evaluations=len(rows)))
    print("Completed original-data synthetic monitor experiment; not hardware/security validation.")
    lockfile.unlink()

if __name__=="__main__":
    main()
