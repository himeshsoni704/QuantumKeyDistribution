"""Infrastructure-only synthetic fixtures. Never use these for scientific claims."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .benchmark import configuration, run


def fixture(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "feature_schema.json").write_text(
        json.dumps({"names": ["qber_key", "detection_rate"]})
    )
    for p in ("bb84", "bkm07", "e91"):
        d = root / p
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(10 + len(p))
        n = 100
        y = np.arange(n) % 2
        den = np.full((n, 10, 2), 100.0)
        num = rng.binomial(
            100, np.broadcast_to((0.03 + 0.04 * y)[:, None, None], den.shape)
        ).astype(float)
        np.savez_compressed(d / "arrays.npz", num=num, den=den)
        pd.DataFrame({"label": y, "group_id": [str(i) for i in range(n)]}).to_csv(
            d / "runs.csv", index=False
        )
        splits = {
            "train": list(range(40)),
            "val": list(range(40, 50)),
            "cal_A": list(range(50, 60)),
            "cal_B": list(range(60, 80)),
            "test": list(range(80, 100)),
        }
        (d / "splits.json").write_text(json.dumps(splits))
        (d / "config.json").write_text(
            json.dumps({"fixture": True, "not_qkd_data": True})
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    root = Path(a.root)
    fixture(root / "fixture")
    c = configuration("configs/physics/smoke.json")
    start = time.monotonic()
    result = run(c, root / "fixture", root / "results")
    result["wall_seconds"] = time.monotonic() - start
    result["purpose"] = (
        "Infrastructure validation only; fixture is not physical QKD data"
    )
    (root / "smoke_status.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
