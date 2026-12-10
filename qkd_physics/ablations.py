"""Generate separately versioned, serial ablation configurations; no test tuning."""

import argparse
import copy
import json
from pathlib import Path
from .benchmark import configuration, run
from .models import POOLINGS


def configs(base):
    result = {}
    for pool in POOLINGS:
        c = copy.deepcopy(base)
        c.update(models=["tcn"], pooling=pool)
        result["pool_retrained_" + pool] = c
    for branch in ("shared", "private", "local", "residual"):
        c = copy.deepcopy(base)
        c.update(
            models=["physics_multibranch"],
            branches=[b for b in base["branches"] if b != branch],
        )
        result["without_" + branch] = c
    for loss in ("bce", "focal", "cost"):
        c = copy.deepcopy(base)
        c.update(models=["tcn", "physics_multibranch"], loss=loss)
        result["loss_" + loss] = c
    for weight in (0.0, 0.01, 0.1):
        c = copy.deepcopy(base)
        c.update(models=["shared_private"], orth_weight=weight)
        result["orth_" + str(weight)] = c
    for weight in (0.0, 0.01, 0.1):
        c = copy.deepcopy(base)
        c.update(models=["dann"], domain_weight=weight, regimes=["lopo", "joint"])
        result["domain_" + str(weight)] = c
    groups = {
        "errors": ["qber", "ret_monitor"],
        "gains": ["gain_"],
        "correlations": ["correlation_", "chsh_"],
        "detections": ["detection_rate", "accepted_fraction"],
        "counts": ["key_count", "ctrl_count", "sift_count"],
    }
    for name, drop in groups.items():
        c = copy.deepcopy(base)
        c.update(
            models=["logistic", "rf", "tcn"],
            schemas=["full"],
            drop_features=drop,
            regimes=["within", "joint"],
        )
        result["remove_" + name] = c
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/physics/diagnostic.json")
    p.add_argument("--out", required=True)
    p.add_argument("--data-root")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    for name, c in configs(configuration(a.config)).items():
        path = root / (name + ".json")
        if path.exists() and json.loads(path.read_text()) != c:
            raise ValueError("Ablation configuration changed")
        path.write_text(json.dumps(c, indent=2))
        if a.run:
            if not a.data_root:
                p.error("--data-root required with --run")
            run(c, a.data_root, root / name)
