"""E2: where does the error formula stop working?

Honest sessions only, produced by the simulator. The grid varies the number of key bits, the
spread of the honest settings and the drift within a session. The formula is compared with a
Gaussian approximation and with a threshold that is set on the target itself.
"""

import numpy as np
from scipy.stats import norm

import qkd_pipeline as sim
from paper.error_model import bb84_qber, bkm07_qber, e91_qber, far

from .common import PROTOCOLS, binomial_interval, parallel, threshold, write_table

SEED = 2027020100
BITS = (64, 250, 1000, 2000, 10000)
DRIFTS = (0.0, 0.25, 0.5, 1.0)
WIDTHS = dict(narrow=0.5, base=1.0, wide=1.5)
# Half a drift period per session, so that the mean error of a session moves with the drift.
CYCLES = 0.5
CENTRE = dict(error=(0.03, 0.02), visibility=(0.935, 0.055))
ALPHA = 0.01


def limits(name, width):
    centre, half = CENTRE[name]
    low, high = centre - half * width, centre + half * width
    return max(low, 0.0), min(high, 1.0)


def session(job):
    """(wrong key bits, key bits) of one honest session with exactly ``bits`` key bits."""
    protocol, bits, width, drift, seed = job
    rng = np.random.default_rng(seed)
    detector = dict(drift_amp=drift, drift_cycles=CYCLES)
    error, distance = rng.uniform(*limits("error", width)), rng.uniform(5, 25)
    visibility = rng.uniform(*limits("visibility", width))
    loss = 10 ** (-0.021 * distance)
    share = dict(bb84=0.35 * 0.48 * 0.045 * loss, bkm07=0.25 * 0.038 * loss**2, e91=2 / 9 * 0.64)[protocol]
    # Enough rounds for the wanted key length, in one piece. A rare shortfall is reported as failed.
    rounds = int((bits + 6 * np.sqrt(bits) + 20) / share)
    if protocol == "bb84":
        r = sim.simulate_bb84_decoy(rounds, distance, rng=rng, detector=detector, e_detector=error)
        key = r["sift"] & (r["k"] == 0)
        return thin(rng, (r["bit_A"] != r["bit_B"])[key].sum(), key.sum(), bits)
    if protocol == "bkm07":
        optics = dict(optical_model="two_way", eta_bob_detector=0.2, eta_alice_detector=0.2)
        optics.update(bob_dark=1.7e-6, alice_dark=1.7e-6, **detector)
        r = sim.simulate_bkm07_batch(
            rounds, distance, "none", 0, 0, rng=rng, detector=optics, e_detector=error
        )
    else:
        r = sim.run_e91(rounds, V=visibility, rng=rng, optical_efficiency=0.8, dark_count=1e-5, **detector)
        r = dict(zip(("a", "b", "ra", "rb"), r))
    num, den, _ = sim.window_features(protocol, r, 1)
    j = list(sim.FEATURES).index("qber_key")
    return thin(rng, num[0][j], den[0][j], bits)


def thin(rng, wrong, total, bits):
    """Disclose a random sample of exactly ``bits`` key bits."""
    if total < bits:
        return np.nan, bits
    return rng.hypergeometric(int(wrong), int(total - wrong), bits), bits


def chunk(jobs):
    return [session(job) for job in jobs]


def settings(protocol, width, drift):
    """Honest QBER on a grid. The drift term averages over the phase of the drift."""
    u = (np.arange(40) + 0.5) / 40
    phase = 2 * np.pi * (np.arange(24) + 0.5) / 24 if drift else np.zeros(1)
    time = (np.arange(64) + 0.5) / 64
    factor = 1 + drift * np.sin(2 * np.pi * CYCLES * time[:, None] + phase)
    if protocol == "e91":
        low, high = limits("visibility", width)
        noise = 1 - (low + (high - low) * u)
        return e91_qber(1 - np.clip(noise * factor[..., None], 0, 1)).mean(0).ravel()
    low, high = limits("error", width)
    error = np.clip((low + (high - low) * u) * factor[..., None], 0, 0.5)
    if protocol == "bkm07":
        return bkm07_qber(error).mean(0).ravel()
    distance = 5 + 20 * u[:, None, None, None]
    return bb84_qber(distance, error).mean(1).ravel()


def gaussian(q, n, tau):
    """Normal approximation of the honest QBER with the same mean and variance."""
    spread = np.sqrt(q.var() + (q * (1 - q)).mean() / n)
    return float(norm.sf((tau - q.mean()) / spread))


def grid():
    for protocol in PROTOCOLS:
        for bits in BITS:
            for drift in DRIFTS:
                yield protocol, bits, "base", drift
            for width in ("narrow", "wide"):
                yield protocol, bits, width, 0.0


def run(run):
    calibration, test = run.size((500, 1000), (120, 60))
    points = [p for p in grid() if not run.smoke or p[1] in (64, 250)]
    jobs = []
    for i, (protocol, bits, width, drift) in enumerate(points):
        seeds = np.random.SeedSequence([SEED, i]).spawn(calibration + test)
        jobs += [(protocol, bits, WIDTHS[width], drift, s) for s in seeds]
    # Mix long and short sessions, so that all processes stay busy.
    order = np.random.default_rng(0).permutation(len(jobs))
    size = 50
    parts = [[jobs[i] for i in order[j : j + size]] for j in range(0, len(order), size)]
    print(f"  simulating {len(jobs)} honest sessions", flush=True)
    flat = [x for part in parallel(chunk, parts, run.workers) for x in part]
    values = np.empty((len(jobs), 2))
    values[order] = flat
    counts = values.reshape(len(points), calibration + test, 2)
    np.savez_compressed(run.folder("e2") / "counts.npz", counts=counts, points=np.array(points, str))

    rate = counts[..., 0] / counts[..., 1]
    own = [threshold(r[:calibration][np.isfinite(r[:calibration])], ALPHA) for r in rate]
    index = {p: i for i, p in enumerate(points)}
    rows = []
    for t, (target, bits, width, drift) in enumerate(points):
        # The source always has the base settings and no drift, with the same key length.
        for source in PROTOCOLS:
            s = index[source, bits, "base", 0.0]
            tau = own[s]
            sample = rate[t, calibration:]
            sample = sample[np.isfinite(sample)]
            k, n = int((sample > tau).sum()), len(sample)
            low, high = binomial_interval(k, n)
            plain, drifting = settings(target, WIDTHS[width], 0.0), settings(target, WIDTHS[width], drift)
            predicted = dict(
                formula=far(plain, bits, tau),
                formula_with_drift=far(drifting, bits, tau),
                gaussian=gaussian(plain, bits, tau),
            )
            row = dict(source=source, target=target, bits=bits, width=width, drift=drift, threshold=tau)
            row.update(alarms=k, n=n, observed_far=k / n, lo=low, hi=high)
            row["far_own_threshold"] = float((sample > own[t]).mean())
            row["failed_sessions"] = int(np.isnan(rate[t]).sum())
            for name, value in predicted.items():
                row[name] = value
                row[f"error_{name}"] = k / n - value
                row[f"covered_{name}"] = low <= value <= high
            rows.append(row)
    frame = write_table(run, "E2", "grid", rows)
    summary = []
    for name in ("formula", "formula_with_drift", "gaussian"):
        for (drift, width), g in frame.groupby(["drift", "width"]):
            error = g[f"error_{name}"]
            summary.append(
                dict(
                    prediction=name,
                    drift=drift,
                    width=width,
                    points=len(g),
                    mean_error=error.mean(),
                    mean_absolute_error=error.abs().mean(),
                    largest_absolute_error=error.abs().max(),
                    share_within_two_points=(error.abs() <= 0.02).mean(),
                    interval_coverage=g[f"covered_{name}"].mean(),
                )
            )
    write_table(run, "E2", "summary", summary)
