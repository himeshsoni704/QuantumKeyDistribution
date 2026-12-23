"""Versioned public views of existing fixed-emission cohorts. Never mutate archives."""

from dataclasses import dataclass
import numpy as np
from qkd_transfer.data import load_runs
from qkd_pipeline import KEY_PAIRS, CHSH_PAIRS, CHSH_SIGNS

PROTOCOLS = ("bb84", "bkm07", "e91")
PAIR = [f"correlation_a{i}_b{j}" for i in range(1, 4) for j in range(1, 4)]
KEY = [f"correlation_{a}_{b}" for a, b in KEY_PAIRS]
COMMON = ["qber_key", "detection_rate"]
NATIVE = {
    "bb84": ["qber_z", "qber_x", "gain_mu", "gain_nu", "gain_vacuum"],
    "bkm07": ["qber_zs", "ret_monitor", "qber_zc", "qber_xc", "roundtrip_observed"],
    "e91": PAIR + ["chsh_S"],
}
NAMES = COMMON + sum(NATIVE.values(), [])


@dataclass
class View:
    p: str
    x: np.ndarray
    support: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    splits: dict
    audit: dict
    undisclosed: np.ndarray

    @property
    def y(self):
        return (self.labels != 0).astype(int)

    @property
    def code(self):
        return np.full(len(self.labels), PROTOCOLS.index(self.p), int)


def ratio(k, n):
    return np.divide(k, n, out=np.zeros_like(k, dtype=float), where=n > 0)


def thin(counts, fractions, seed):
    """Uniform independent event inclusion. Common random subset nested across budgets."""
    if np.any(counts < 0) or not np.array_equal(counts, counts.round()):
        raise ValueError("Inconsistent joint event counts")
    rng = np.random.default_rng(seed)
    counts = counts.astype("int64")
    selected = np.zeros_like(counts)
    prev = 0.0
    for f in sorted(set(fractions)):
        if not 0 < f <= 1:
            raise ValueError("Invalid disclosure probability")
        selected = selected + rng.binomial(counts - selected, (f - prev) / (1 - prev))
        yield f, selected
        prev = f


def public_views(root, p, fractions):
    d = load_runs(root, p)
    cfg = d.provenance["config"]
    if not cfg.get("segmented") or cfg["protocol"] != p:
        raise ValueError("V7 requires segmented V3/V4 telemetry")
    if d.provenance["cross_split_duplicate_observations"]:
        raise ValueError("Cross-split duplicates require investigation")
    if d.binary[d.splits["cal_B"]].any():
        raise ValueError("Calibration must be honest only")

    def pair(name):
        j = d.names.index(name)
        return d.num[..., j], d.den[..., j]

    k, n = pair("qber_key")
    # A single disclosure mask must apply to every statistic of the same event.
    if p == "bkm07":
        a, na = pair("qber_zs")
        r, nr = pair("roundtrip_observed")
        if not (np.array_equal(n, na) and np.array_equal(n, nr)):
            raise ValueError("BKM support mismatch")
        both = (a + k - r) / 2
        counts = [both, a - both, k - both, n - a - k + both]
    else:
        partition = ["qber_z", "qber_x"] if p == "bb84" else KEY
        counts = []
        for name in partition:
            a, b = pair(name)
            same = (a + b) / 2 if p == "e91" else a
            counts.extend([same, b - same])
        if not (
            np.array_equal(k, counts[0] + counts[2]) and np.array_equal(n, sum(counts))
        ):
            raise ValueError("Key comparisons do not partition cleanly")
    for f, c in thin(
        np.stack(counts), fractions, [cfg["seed"], PROTOCOLS.index(p), 701]
    ):
        x = np.zeros((*k.shape, len(NAMES)), np.float32)
        support = np.zeros_like(x)

        def put(name, a, b):
            j = NAMES.index(name)
            x[..., j] = ratio(a, b)
            support[..., j] = b

        for name in ["detection_rate"] + NATIVE[p]:
            if name not in (
                "chsh_S",
                "qber_zs",
                "roundtrip_observed",
                "qber_z",
                "qber_x",
                *KEY,
            ):
                put(name, *pair(name))
        total = c.sum(0)
        put("qber_key", c[0] + c[2], total)
        if p == "bkm07":
            put("qber_zs", c[0] + c[1], total)
            put("roundtrip_observed", c[1] + c[2], total)
        else:
            for name, u, v in zip(partition, c[::2], c[1::2]):
                put(name, u - v if p == "e91" else u, u + v)
        if p == "e91":
            ids = [NAMES.index(f"correlation_{a}_{b}") for a, b in CHSH_PAIRS]
            s = x[..., ids] @ np.array(CHSH_SIGNS)
            m = support[..., ids].min(-1)
            put("chsh_S", s * m, m)
        audit = dict(
            provenance=d.provenance,
            disclosure_probability=f,
            eligible=int(n.sum()),
            disclosed=int(total.sum()),
            missing_key_windows=int((total == 0).sum()),
            by_split={
                s: dict(
                    sessions=len(i),
                    eligible=int(n[i].sum()),
                    disclosed=int(total[i].sum()),
                    missing_key_sessions=int((total[i].sum(1) == 0).sum()),
                )
                for s, i in d.splits.items()
            },
        )
        yield f, View(
            p, x, support, np.array(d.labels, copy=True), d.groups, d.splits, audit, (n - total).sum(1)
        )


def budget(view, fraction, seed):
    """No target-label access for sampling. The saved data order cycles through classes."""
    train = view.splits["train"]
    if not 0 < fraction <= 1:
        raise ValueError("Use frozen source for zero-shot")
    ids = np.random.default_rng(
        [view.audit["provenance"]["config"]["seed"], seed, PROTOCOLS.index(view.p), 71]
    ).permutation(train)
    return ids[: int(np.ceil(fraction * len(train)))]


@dataclass
class Scale:
    mean: np.ndarray
    sd: np.ndarray
    seen: np.ndarray

    @classmethod
    def fit(cls, x, n, y):
        if not (y == 0).any():
            raise ValueError("No honest reference")
        mask = (n > 0) & (y == 0)[:, None, None]
        m = mask.sum((0, 1))
        mean = ratio((x * mask).sum((0, 1), dtype=float), m)
        var = ratio((((x - mean) ** 2) * mask).sum((0, 1)), m)
        return cls(mean, np.sqrt(var).clip(0.001), m > 0)

    def transform(self, x, n, rich):
        valid = (n > 0) & self.seen
        if not rich:
            valid[..., len(COMMON) :] = False
        z = np.where(valid, ((x - self.mean) / self.sd).clip(-8, 8), 0)
        return np.concatenate(
            (z, valid, np.where(valid, np.log1p(n) / 10, 0)), axis=-1
        ).astype("float32")
