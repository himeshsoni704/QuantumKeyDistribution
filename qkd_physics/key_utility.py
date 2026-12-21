"""Offline accounting for a veto AFTER independent QKD acceptance.

Only counts are used. Never provide key material, reconciliation transcripts or
raw bits. A detector can discard an output, never authorize or enlarge one.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from qkd_transfer.data import load_runs, sha256

PROTOCOLS = ("bb84", "bkm07", "e91")


def accounting(honest, alerts, scored, output=None):
    """Alert = discard, abstention = hold for review. All-session rate denominators are explicit."""
    h, a, m = map(lambda v: np.asarray(v, dtype=bool), (honest, alerts, scored))
    if h.ndim != 1 or h.shape != a.shape or h.shape != m.shape or np.any(a & ~m):
        raise ValueError("Misaligned sessions or alert on an unscored session")
    k, n = int((h & a).sum()), int((h & m).sum())
    result = dict(
        honest_sessions=int(h.sum()),
        honest_scored=n,
        honest_alerts=k,
        honest_held=int((h & ~m).sum()),
        honest_far=k / n if n else None,
        far_lower=beta.ppf(0.025, k, n - k + 1) if k else (0 if n else None),
        far_upper=beta.ppf(0.975, k + 1, n - k) if k < n else (1 if n else None),
        honest_eligible=None,
        honest_incremental_aborts=None,
        honest_bits_before=None,
        honest_bits_lost=None,
        honest_bits_held=None,
        honest_bits_retained=None,
        honest_bit_loss_fraction=None,
    )
    if output is None:
        return result
    bits = np.asarray(output)
    if bits.shape != h.shape or bits.dtype.kind not in "iu" or (bits < 0).any():
        raise ValueError("Require nonnegative integer output lengths in session order")

    # Python integers avoid overflow when adding many long blocks.
    def total(mask):
        return sum(map(int, bits[mask & h]))

    before, lost, held, kept = total(h), total(a), total(~m), total(m & ~a)
    if before != lost + held + kept:
        raise ValueError("Ledger does not balance")
    eligible = h & (bits > 0)
    result.update(
        honest_eligible=int(eligible.sum()),
        honest_incremental_aborts=int((eligible & a).sum()),
        honest_bits_before=before,
        honest_bits_lost=lost,
        honest_bits_held=held,
        honest_bits_retained=kept,
        honest_bit_loss_fraction=lost / before if before else None,
    )
    return result


def read_ledger(path):
    """Optional ledger from independent protocol accounting, one row per test block."""
    if path is None:
        return {}
    ledger = {}
    columns = {
        "protocol",
        "arrays_sha256",
        "group",
        "approved_bits",
        "accounting_reference",
        "separate_key_block",
    }
    with Path(path).open(newline="") as stream:
        rows = csv.DictReader(stream)
        if set(rows.fieldnames or []) != columns or len(rows.fieldnames) != len(
            columns
        ):
            raise ValueError("Unexpected ledger schema. Supply lengths only")
        for row in rows:
            key = tuple(row[s] for s in ("protocol", "arrays_sha256", "group"))
            if (
                key in ledger
                or row["separate_key_block"] != "yes"
                or not row["accounting_reference"].strip()
            ):
                raise ValueError("Duplicate, undocumented or non-disjoint key block")
            if not row["approved_bits"].isdigit():
                raise ValueError("Invalid approved length")
            ledger[key] = int(row["approved_bits"])
    if not ledger:
        raise ValueError("Empty ledger")
    return ledger


def check_scores(directory, data):
    """Rebuild membership from the original split, never infer missing cases as negatives."""
    ids = data.splits["test"]
    h = data.binary[ids] == 0
    groups = data.groups[ids].astype(str)
    lookup = {g: i for i, g in enumerate(groups)}
    meta = json.loads((directory / f"{data.protocol}.json").read_text())["data"]
    for field in ("arrays_sha256", "metadata_sha256", "schema_sha256"):
        if meta[field] != data.provenance[field]:
            raise ValueError(f"Result/data mismatch: {field}")
    # Recreate the support mask used by both versions from the recorded exposures.
    names = {
        "bb84": (["qber_z", "qber_x"], ["gain_mu", "gain_nu", "gain_vacuum"]),
        "bkm07": (
            ["qber_zs", "qber_key", "ret_monitor", "qber_zc", "qber_xc"],
            ["detection_rate"],
        ),
        "e91": (
            [f"correlation_a{i}_b{j}" for i in (1, 2, 3) for j in (1, 2, 3)],
            ["detection_rate"],
        ),
    }

    def count(columns):
        return sum(data.den[ids, :, data.names.index(name)].sum(1) for name in columns)

    support = count(["qber_key"])
    if not np.array_equal(support, support.round()):
        raise ValueError("Non-integer support")
    errors, delivery = names[data.protocol]
    valid = (support > 0) & (count(errors) > 0) & (count(delivery) > 0)
    return ids, h, groups, lookup, support.astype(np.int64), valid


def replay(root, studies, ledger):
    """Use saved thresholds exactly, retaining the original score dtype for comparisons."""
    fingerprints = {}
    results = []
    used = set()
    for study, directory in studies.items():
        if not (directory / "complete.json").is_file():
            raise ValueError(f"Unfinished study: {directory}")
        fingerprints[study] = {
            p.name: sha256(p)
            for p in directory.iterdir()
            if p.name
            in {"scores.csv", "complete.json", *(p + ".json" for p in PROTOCOLS)}
            or p.name.endswith(".npz")
        }
        marker = directory / "verified.json"
        if marker.exists():
            expected = json.loads(marker.read_text())["artifacts"]
            if any(expected.get(k) != v for k, v in fingerprints[study].items()):
                raise ValueError(
                    "Saved utility inputs changed since the study completed"
                )
    tables = {
        s: pd.read_csv(d / "scores.csv", float_precision="round_trip")
        for s, d in studies.items()
    }
    for name, table in tables.items():
        marker = json.loads((studies[name] / "complete.json").read_text())
        if len(table) != marker.get("rows", len(table)) or set(table.protocol) != set(
            PROTOCOLS
        ):
            raise ValueError("Incomplete score table")
        for target in PROTOCOLS:
            expected = set(PROTOCOLS)
            if name == "v4":
                expected.update(
                    ["_".join(PROTOCOLS), "_".join(p for p in PROTOCOLS if p != target)]
                )
            subset = table[table.protocol == target]
            if set(subset.source) != expected or any(
                set(g.alpha) != {0.01, 0.05}
                for _, g in subset.groupby(["source", "model"])
            ):
                raise ValueError("Incomplete directions or operating points")
    for protocol in PROTOCOLS:
        data = load_runs(root, protocol)
        digest = data.provenance["arrays_sha256"]
        seed = data.provenance["config"]["seed"]
        for study, directory in studies.items():
            ids, h, groups, lookup, support, valid = check_scores(directory, data)
            keys = [(protocol, digest, g) for g in groups]
            bits = None
            if ledger:
                if not all(k in ledger for k in keys):
                    raise ValueError("Missing independent test-block accounting")
                bits = [ledger[k] for k in keys]
                used.update(keys)
            table = tables[study]
            table = table[table.protocol == protocol]
            if table.empty or table.duplicated(["source", "model", "alpha"]).any():
                raise ValueError("Empty or duplicate result cells")
            for source, block in table.groupby("source"):
                with np.load(
                    directory / f"{source}_to_{protocol}.npz", allow_pickle=False
                ) as saved:
                    ix = np.array([lookup[str(g)] for g in saved["groups"]], dtype=int)
                    if not np.array_equal(
                        np.sort(ix), np.flatnonzero(valid)
                    ) or not np.array_equal(data.labels[ids[ix]], saved["labels"]):
                        raise ValueError("Test membership or labels differ")
                    for row in block.itertuples():
                        if (
                            row.test != len(h)
                            or row.abstentions != int((~valid).sum())
                            or row.far_n != int((h & valid).sum())
                        ):
                            raise ValueError("Result denominators differ")
                        if row.insufficient or not math.isfinite(row.threshold):
                            raise ValueError(
                                "Insufficient calibration, no recorded decision"
                            )
                        s = saved[row.model]
                        if s.shape != ix.shape or not np.isfinite(s).all():
                            raise ValueError("Invalid scores")
                        alerts = np.zeros(len(h), dtype=bool)
                        alerts[ix] = s > float(row.threshold)
                        stats = accounting(h, alerts, valid, bits)
                        if stats["honest_scored"] and not np.isclose(
                            stats["honest_far"], row.far, rtol=0, atol=1e-12
                        ):
                            raise ValueError("Saved FAR differs from replay")
                        results.append(
                            dict(
                                study=study,
                                data_seed=seed,
                                source=source,
                                target=protocol,
                                regime=row.regime,
                                model=row.model,
                                alpha=row.alpha,
                                accounting=(
                                    "external_lengths"
                                    if ledger
                                    else "disclosed_comparisons_only"
                                ),
                                honest_test_comparisons=int(support[h].sum()),
                                honest_flagged_comparisons=int(
                                    support[h & alerts].sum()
                                ),
                                **stats,
                            )
                        )
    return results, used, fingerprints


def run(args):
    if args.suite:
        if args.data_root or args.v3 or args.v4:
            raise ValueError("Choose either a suite or explicit study directories")
        plan = json.loads((args.suite / "plan.json").read_text())
        seeds = plan["full_seeds"]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Missing or repeated data seeds")
        items = [
            (
                args.suite / f"data_{i}",
                {
                    "v3": args.suite / "v3" / "full" / f"results_{i}",
                    "v4": args.suite / "v4" / f"results_{i}",
                },
            )
            for i in seeds
        ]
    else:
        if not args.data_root or not (args.v3 or args.v4):
            raise ValueError("Provide --suite or --data-root with --v3 and/or --v4")
        items = [
            (args.data_root, {s: p for s, p in [("v3", args.v3), ("v4", args.v4)] if p})
        ]
    for path in [p for data, studies in items for p in (data, *studies.values())] + (
        [args.suite] if args.suite else []
    ):
        if args.out.resolve().is_relative_to(path.resolve()):
            raise ValueError("Use a separate output directory")
    ledger = read_ledger(args.ledger)
    used = set()
    rows = []
    manifests = []
    seen = set()
    for data, studies in items:
        block, keys, digests = replay(data, studies, ledger)
        hashes = {
            json.loads((next(iter(studies.values())) / f"{p}.json").read_text())[
                "data"
            ]["arrays_sha256"]
            for p in PROTOCOLS
        }
        if hashes & seen:
            raise ValueError("Repeated data")
        seen.update(hashes)
        if used & keys:
            raise ValueError("Repeated test blocks")
        rows.extend(block)
        used.update(keys)
        manifests.append(dict(data=data.name, inputs=digests))
    if set(ledger) != used:
        raise ValueError("Unexpected ledger sessions")
    df = pd.DataFrame(rows)
    group = ["study", "source", "target", "regime", "model", "alpha", "accounting"]
    count_fields = [
        k
        for k in df
        if k.startswith("honest_")
        and k not in ("honest_far", "honest_bit_loss_fraction")
    ]
    if df.duplicated(group + ["data_seed"]).any():
        raise ValueError("Duplicate acquisition")
    summed = df.groupby(group)[count_fields].sum(min_count=1)
    summed["datasets"] = df.groupby(group).size()
    summed["honest_far"] = summed.honest_alerts / summed.honest_scored.replace(
        0, np.nan
    )
    summed["honest_bit_loss_fraction"] = (
        summed.honest_bits_lost / summed.honest_bits_before.replace(0, np.nan)
        if ledger
        else None
    )
    args.out.mkdir(parents=True, exist_ok=False)
    df.to_csv(args.out / "per_dataset.csv", index=False)
    summed.to_csv(args.out / "pooled.csv")
    (args.out / "complete.json").write_text(
        json.dumps(
            dict(
                rows=len(df),
                cohorts=manifests,
                script=sha256(__file__),
                ledger=sha256(args.ledger) if ledger else None,
            ),
            indent=2,
        )
    )
    print(f"Audited {len(df)} operating points. Results in {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "v3", "v4", "data-root", "ledger", "out"):
        parser.add_argument("--" + name, type=Path, required=name == "out")
    run(parser.parse_args())
