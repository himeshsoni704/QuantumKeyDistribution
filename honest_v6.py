"""Finite decision game for honest-channel early aborts. Python 3.10+."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

REFERENCE = Path(__file__).resolve().parent / "docs/key_utility/ideal_pooled.csv"
SCENARIOS = ("ordinary", "shifted", "drift")
POLICIES = ("full", "certain", 40, 45, 50, 55, 60, 65, 70)
BITS = 1611  # V5 ideal 20k block with 2k public comparisons
COST = 10  # illustrative bit-equivalent observation cost per window


def binomial(rng, p):
    # Independent geometric gaps between errors in 200 comparisons.
    pos = errors = 0
    log_q = math.log1p(-p)
    while True:
        pos += 1 + int(math.log1p(-rng.random()) / log_q)
        if pos > 200:
            return errors
        errors += 1


def session(rng, scenario):
    p = rng.uniform(.02, .05) if scenario == "shifted" else rng.uniform(.01, .035)
    return [binomial(rng, p + (.02*i/9 if scenario == "drift" else 0))
            for i in range(10)]


def stop(counts, policy):
    # A round can be discarded early. Only a complete native check can pass.
    if policy == "full":
        return 10
    errors = 0
    for t, count in enumerate(counts, 1):
        errors += count
        if errors > 80:
            return t
        if isinstance(policy, int) and t >= 3 and errors * 5 >= policy * t:
            return t
    return 10


def evaluate(samples, policy):
    windows = lost = approved = 0
    for x in samples:
        t = stop(x, policy)
        windows += t
        if sum(x) <= 80:
            approved += 1
            lost += int(t < 10)
    n = len(samples)
    return dict(sessions=n, eligible=approved, unnecessary_stops=lost,
                mean_windows=windows/n, lost_bits=lost*BITS,
                retained_bits=(approved-lost)*BITS,
                cost=(lost*BITS + COST*windows)/n)


def sample(seed, split, size):
    for s in SCENARIOS:
        rng = random.Random(f"v6/{seed}/{split}/{s}")
        yield s, [session(rng, s) for _ in range(size)]


def experiment(seed, size):
    validation = {s: {p: evaluate(xs, p)["cost"] for p in POLICIES}
                  for s, xs in sample(seed, "validation", size)}
    robust = min(POLICIES, key=lambda p: max(v[p] for v in validation.values()))
    ordinary = min(POLICIES, key=validation["ordinary"].get)
    for s, xs in sample(seed, "test", size):
        for name, policy in [("full", "full"), ("certain", "certain"),
                             ("ordinary_fit", ordinary), ("minimax", robust)]:
            yield dict(seed=seed, scenario=s, method=name, rule=policy,
                       **evaluate(xs, policy))


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    with REFERENCE.open() as f:
        values = {int(r["planned_bits_if_accepted"]) for r in csv.DictReader(f)
                  if r["total"] == "20000" and r["disclosure_percent"] == "10"}
    if values != {BITS}:
        raise ValueError("V5 budget mismatch")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in range(61, 71):
        rows.extend(experiment(seed, 2000))
        print("Finished seed", seed, flush=True)
    save(out/"seeds.csv", rows)
    summary = []
    for s in SCENARIOS:
        baseline = [r["cost"] for r in rows if r["scenario"] == s and r["method"] == "full"]
        for m in ("full", "certain", "ordinary_fit", "minimax"):
            group = [r for r in rows if r["scenario"] == s and r["method"] == m]
            deltas = [r["cost"] - b for r, b in zip(group, baseline)]
            summary.append(dict(scenario=s, method=m,
                mean_windows=statistics.mean(r["mean_windows"] for r in group),
                lost_bits=sum(r["lost_bits"] for r in group),
                retained_bits=sum(r["retained_bits"] for r in group),
                cost_delta=statistics.mean(deltas), seed_sd=statistics.stdev(deltas)))
    save(out/"summary.csv", summary)
    (out/"complete.json").write_text(json.dumps(dict(seeds=list(range(61,71)),
        per_split_per_scenario=2000, bits=BITS, cost=COST,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    main(parser.parse_args().out)
