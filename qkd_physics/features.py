"""Observable-only additions. Original schemas delegate unchanged to their owner."""

import numpy as np
from qkd_transfer.features import features

ORIGINAL = ("common", "specific", "full")


def representation(data, schema):
    if schema in ("portable_v2", "rich_v2"):
        from .evidence import evidence

        x, m, names = evidence(data, schema == "rich_v2")
        if schema == "portable_v2":
            return x, m, names
        raw, mask, labels = representation(data, "physics_v1")
        keep = [i for i, label in enumerate(names) if label not in labels]
        return (
            np.concatenate([raw, x[:, :, keep]], -1),
            np.concatenate([mask, m[:, :, keep]], -1),
            labels + [names[i] for i in keep],
        )
    if schema == "common_physics_v1":
        # Common measurements with finite-count precision; no channel truth.
        x, mask, names = features(data, "common_support")
        j = data.names.index("qber_key")
        errors, count = data.num[:, :, j : j + 1], data.den[:, :, j : j + 1]
        valid = count > 0
        posterior_mean = (errors + 0.5) / (count + 1.0)
        variance = posterior_mean * (1 - posterior_mean) / (count + 2.0)
        standard_error = np.where(valid, np.sqrt(variance), 0.0)
        standardized_change = np.zeros_like(standard_error)
        adjacent_valid = np.zeros_like(valid)
        adjacent_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
        scale = np.sqrt(variance[:, 1:] + variance[:, :-1]).clip(1e-8)
        standardized_change[:, 1:] = np.where(
            adjacent_valid[:, 1:],
            (posterior_mean[:, 1:] - posterior_mean[:, :-1]) / scale,
            0.0,
        )
        return (
            np.concatenate([x, standard_error, standardized_change], -1).astype(
                "float32"
            ),
            np.concatenate([mask, valid, adjacent_valid], -1),
            names
            + ["jeffreys_error_standard_deviation", "precision_scaled_error_change"],
        )
    if schema != "physics_v1":
        return features(data, schema)
    x, mask, names = features(data, "full")
    parts, masks, labels = [x], [mask], list(names)
    # Count support is observable; latent photon numbers and simulator settings are not.
    ids = [data.names.index(n) for n in names]
    parts.append(np.log1p(data.den[:, :, ids]).astype("float32"))
    masks.append(np.ones_like(mask))
    labels += ["support:" + n for n in names]
    delta = np.zeros_like(x)
    valid = np.zeros_like(mask)
    delta[:, 1:] = x[:, 1:] - x[:, :-1]
    valid[:, 1:] = mask[:, 1:] & mask[:, :-1]
    parts += [delta, abs(delta)]
    masks += [valid, valid]
    labels += ["delta:" + n for n in names] + ["abs_delta:" + n for n in names]

    # Model checks derived from public rates, not from simulator channel truth.
    # BB84: fit eta from signal/vacuum gains under a stationary Poisson-loss model.
    def column(name):
        j = names.index(name)
        return x[:, :, j : j + 1], mask[:, :, j : j + 1]

    if all(n in names for n in ("gain_mu", "gain_nu", "gain_vacuum")):
        signal, sm = column("gain_mu")
        weak, wm = column("gain_nu")
        vacuum, vm = column("gain_vacuum")
        # Intensities are configured publicly by the source; use recorded config,
        # never silently invent an intensity absent from the dataset manifest.
        intensities = data.provenance.get("config", {}).get("public_intensities")
        residual = np.zeros_like(signal)
        good = np.zeros_like(sm)
        if intensities is not None:
            mu, nu = map(float, intensities[:2])
            if not 0 < nu < mu:
                raise ValueError("Public intensities require 0 < nu < mu")
            transmission = np.clip((1 - signal) / np.maximum(1 - vacuum, 1e-8), 1e-8, 1)
            predicted = 1 - (1 - vacuum) * transmission ** (nu / mu)
            good = sm & wm & vm
            residual = np.where(good, weak - predicted, 0)
        parts.append(residual)
        masks.append(good)
        labels.append("poisson_decoy_residual")
    # Werner consistency is a diagnostic, not a Bell-security constraint.
    if "qber_key" in names:
        q, qm = column("qber_key")
        visibility = 1 - 2 * q
        aa = {"a1": 0.0, "a2": 22.5, "a3": 45.0}
        bb = {"b1": 22.5, "b2": 45.0, "b3": 67.5}
        for a in aa:
            for b in bb:
                name = f"correlation_{a}_{b}"
                if name in names:
                    corr, cm = column(name)
                    good = qm & cm
                    residual = corr + visibility * np.cos(
                        np.deg2rad(2 * (aa[a] - bb[b]))
                    )
                    parts.append(np.where(good, residual, 0))
                    masks.append(good)
                    labels.append("werner_residual:" + name)
    return np.concatenate(parts, -1), np.concatenate(masks, -1), labels


def nested_budget(data, fraction, seed):
    """Percentage per ORIGINAL attack class. Shared permutation makes budgets nested."""
    if not 0 < fraction <= 1:
        raise ValueError("Zero fraction is frozen zero-shot, never an empty fit")
    rng = np.random.default_rng(seed)
    chosen = []
    train = data.splits["train"]
    for label in sorted(set(data.labels[train])):
        ids = train[data.labels[train] == label].copy()
        rng.shuffle(ids)
        chosen.extend(ids[: max(1, int(np.ceil(fraction * len(ids))))])
    return np.array(sorted(chosen), dtype=int)
