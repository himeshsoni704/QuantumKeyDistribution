"""Read exported evidence without extracting archives or loading pickled models."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import pandas as pd


def audit(archive, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, failures, selected, hashes = [], [], [], []
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            if n.endswith("/"):
                continue
            if "/source/" in n and n.endswith(".py"):
                hashes.append(
                    {
                        "file": n.split("/source/", 1)[1],
                        "sha256": hashlib.sha256(z.read(n)).hexdigest(),
                    }
                )
            if n.endswith("/metrics.json"):
                a = json.loads(z.read(n))
                if "metrics" in a and "model" in a:
                    r = {
                        k: v
                        for k, v in a.items()
                        if isinstance(v, (str, int, float, bool)) or v is None
                    }
                    r.update(
                        {
                            k: v
                            for k, v in a["metrics"].items()
                            if isinstance(v, (str, int, float, bool)) or v is None
                        }
                    )
                    r["source"] = "+".join(a.get("source", []))
                    r["evidence_path"] = n
                    r["experiment"] = n.split("/results/", 1)[1].split("/")[0]
                    r["dataset_id"] = a.get("dataset", {}).get(
                        "arrays_sha256", "unavailable"
                    )
                    rows.append(r)
            if n.endswith("/status.json"):
                s = json.loads(z.read(n))
                if s.get("stage") == "failed":
                    failures.append({"path": n, **s})
            if n.endswith(
                (
                    "replication_summary.csv",
                    "replication_dataset_means.csv",
                    "threshold_direction_summary.csv",
                    "main_summary.csv",
                )
            ):
                relative = n.split("/results/", 1)[-1]
                dest = out / "source_tables" / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(n))
                selected.append(relative)
        collection = next(
            n for n in z.namelist() if n.endswith("/collection_summary.json")
        )
        (out / "collection_summary.json").write_bytes(z.read(collection))
        inventory = next(n for n in z.namelist() if n.endswith("/file_inventory.csv"))
        # Keep the inventory in the audit output, not in the source-code commit.
        (out / "file_inventory.csv").write_bytes(z.read(inventory))
    pd.DataFrame(rows).to_csv(out / "available_evaluations.csv", index=False)
    pd.DataFrame(hashes).to_csv(out / "exported_source_hashes.csv", index=False)
    if rows:
        df = pd.DataFrame(rows)
        keys = [
            "experiment",
            "dataset_id",
            "regime",
            "source",
            "target",
            "schema",
            "normalization",
            "representation",
            "model",
            "method",
            "budget_per_original_class",
            "split",
        ]
        keys = [k for k in keys if k in df]
        vals = [
            k
            for k in [
                "macro_f1",
                "auroc",
                "attack_recall",
                "honest_false_alarm_rate",
                "average_precision",
                "brier",
                "ece",
            ]
            if k in df
        ]
        summary = df.groupby(keys, dropna=False)[vals].agg(["mean", "std", "count"])
        summary.to_csv(out / "available_summary.csv")
    evidence = dict(
        archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        evaluations_read=len(rows),
        failures=failures,
        copied_tables=selected,
        caveat="Partial export. Counts do not prove experiment completion. Training seeds on the same dataset are not independent dataset replications. No checkpoints loaded.",
    )
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2))
    return evidence


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(audit(a.archive, a.out), indent=2))
