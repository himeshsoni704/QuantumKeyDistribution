"""No dataset downloads or GPU work in these suite-scheduling tests."""
import numpy as np
import pytest

from qkd_cross_protocol.matrix import (
    ARCHITECTURES, BASELINES, PHASES, all_stages, architecture_config, profile,
)
from qkd_transfer.data import Runs, label_budget
from qkd_cross_protocol.runner import load_config


def test_all_benchmark_families_and_models():
    stages = all_stages("all", True)
    assert {s.phase for s in stages} == set(PHASES)
    assert len({s.name for s in stages}) == len(stages)
    for phase in PHASES:
        selected = [s for s in stages if s.phase == phase]
        assert any(set(s.models) == set(BASELINES) for s in selected)
        assert any(set(s.models) == set(ARCHITECTURES) for s in selected)
    pairwise = [s for s in stages if s.phase=="pairwise" and s.family=="architecture"]
    assert any("zero_shot" in s.regimes and "few_shot" in s.regimes for s in pairwise)
    threeway = [s for s in stages if s.phase=="threeway"]
    assert any("lopo_few_shot" in s.regimes for s in threeway)
    assert any("joint" in s.regimes for s in threeway)
    assert any(s.schema=="full" and s.phase=="individual" for s in stages)
    assert all(s.schema not in ("full","specific") for s in stages
               if s.phase in ("pairwise","threeway"))


def test_full_and_pilot_profiles_are_distinct():
    a, b = profile("full"), profile("pilot")
    assert a["seeds"] == [0,1,2,3,4]
    assert a["epochs"] == 100 and a["bootstrap"] == 1000
    assert b["epochs"] == 5 and b["seeds"] == [0]
    assert -10 in a["budgets"] and -1 in a["budgets"]
    assert any(s.routing=="learned" for s in all_stages("pairwise"))
    assert not any(s.routing=="learned" for s in all_stages("pairwise", False))


def test_tcn_ablation_config():
    stages = all_stages("all")
    configs = {s.name:architecture_config(s,profile("pilot"))
               for s in stages if s.family=="architecture"}
    assert configs["pairwise_tcn_single_scale"]["scales"] == [1]
    assert configs["threeway_dann_lambda_zero"]["adversarial_weight"] == 0.0
    assert configs["threeway_dann_lambda_half"]["adversarial_weight"] == 0.5
    assert configs["pairwise_architectures_common_norm_honest"]["normalization"] == "honest"
    assert configs["pairwise_architectures_common_norm_raw"]["normalization"] == "raw"
    assert "lopo_few_shot" in configs["threeway_architectures_common"]["regimes"]


def test_10_percent_budget_uses_train_only():
    n=120
    labels=np.array(([0]*40)+([1]*40)+([2]*40))
    splits={"train":np.concatenate((np.arange(0,30),np.arange(40,70),np.arange(80,110))),
            "val":np.array([30,70,110]),"cal_A":np.array([31,71,111]),
            "cal_B":np.array([32,72,112]),"test":np.array([33,73,113])}
    d=Runs("bb84",np.zeros((n,1,1)),np.ones((n,1,1)),labels,
           np.array([f"bb84:{i}" for i in range(n)]),splits,["qber_key"],{})
    chosen=label_budget(d,-10,0)
    assert len(chosen)==9
    assert set(chosen).issubset(set(splits["train"]))
    assert {int((labels[chosen]==x).sum()) for x in range(3)}=={3}
    assert len(label_budget(d,5,0))==15
    with pytest.raises(ValueError):
        label_budget(d,-3,0)


def test_lopo_few_shot_dann_unknown_domain_on_tiny_fixture(tmp_path, monkeypatch):
    """End-to-end source/target transfer on tiny **test-only** synthetic arrays."""
    import json
    import qkd_cross_protocol.runner as experiment
    from qkd_transfer.data import validate

    def fixture(protocol):
        rng=np.random.default_rng(87)
        n,t=20,6
        y=np.tile([0,1],10)
        den=np.full((n,t,1),10.,dtype=float)
        num=rng.binomial(10,.08+y[:,None,None]*.07,size=(n,t,1)).astype(float)
        splits=dict(train=np.arange(8), val=np.arange(8,12),
                    cal_A=np.arange(12,14), cal_B=np.arange(14,16),
                    test=np.arange(16,20))
        return validate(Runs(protocol,num,den,y,
            np.array([f"{protocol}:{i}" for i in range(n)]),
            splits,["qber_key"],dict(test_fixture=True,protocol=protocol)))

    bundles={p:fixture(p) for p in ("bb84","bkm07","e91")}
    monkeypatch.setattr(experiment,"load_runs",lambda root,p:bundles[p])
    config=tmp_path/"lopo.json"
    config.write_text(json.dumps(dict(schema="common", hidden=12,
        epochs=1, patience=1, batch_size=8, bootstrap=2,
        alpha=.05, modes=["dann"], regimes=["lopo","lopo_few_shot","joint"],
        seeds=[0], budgets=[1], adaptation=["head_only","lora","full"])))
    out=tmp_path/"new"
    experiment.main(["run","--data-root",str(tmp_path/"source"),
                     "--out",str(out),"--config",str(config),
                     "--device","cpu","--threads","2"])
    completed=json.loads((out/"completion.json").read_text())
    assert completed["completed"]
    import pandas as pd
    result=pd.read_csv(out/"results.csv")
    assert set(result["regime"])=={
        "lopo","lopo_few_shot_transfer","lopo_few_shot_scratch","joint"}
    assert (result["regime"]=="lopo_few_shot_transfer").sum()==9
    assert (result["regime"]=="lopo").sum()==3


def test_nominal_shared_observable_schema_seven_window_features():
    from qkd_transfer.features import features
    names=["qber_key","detection_rate","accepted_fraction","key_count"]
    n,t,f=6,5,len(names)
    den=np.ones((n,t,f))
    den[:,:,0]=40
    num=np.ones((n,t,f))
    num[:,:,0]=2
    d=Runs("bb84",num,den,np.array([0,1,0,1,0,1]),
           np.array([f"bb84:{i}" for i in range(n)]),
           {"train":np.arange(2),"val":np.arange(2,3),
            "cal_A":np.arange(3,4),"cal_B":np.arange(4,5),
            "test":np.arange(5,6)},names,{})
    x,m,selected=features(d,"shared_observables")
    assert x.shape==(n,t,7)
    assert len(selected)==7
    assert m.all()
    assert selected[-3:]==["detection_rate","accepted_fraction","log_key_count"]
