"""Support-aware session scores from disclosed QKD counts."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from scipy.stats import betabinom, binom


CHSH_SETTINGS = ("correlation_a1_b1", "correlation_a1_b3",
                 "correlation_a3_b1", "correlation_a3_b3")
CHSH_SIGNS = np.array([1, -1, 1, 1])
NATIVE_CHANNELS = {
    "bb84": (("qber_x", "upper"), ("qber_z", "upper"),
             ("gain_mu", "two_sided"), ("gain_nu", "two_sided"),
             ("gain_vacuum", "two_sided")),
    "bkm07": (("qber_zc", "upper"), ("qber_xc", "upper"),
              ("ret_monitor", "upper"), ("detection_rate", "two_sided")),
    "e91": (("detection_rate", "two_sided"),),
}


def counts(data, name):
    col = data.names.index(name)
    k, n = data.num[..., col], data.den[..., col]
    if np.any((k < 0) | (k > n) | (k != np.rint(k)) | (n != np.rint(n))):
        raise ValueError(f"{data.protocol}/{name} must contain integer counts with 0 <= k <= n")
    return k, n


@dataclass(frozen=True)
class HonestCountModel:
    rate: float
    concentration: float | None = None

    @classmethod
    def fit(cls, k, n, *, overdispersion=False):
        k, n = np.asarray(k), np.asarray(n)
        keep = n > 0
        k, n = k[keep], n[keep]
        if not len(k):
            raise ValueError("No supported honest observations for this reference")
        rate = float((k.sum() + .5) / (n.sum() + 1))
        if not overdispersion or len(k) < 3 or np.max(n) <= 1:
            return cls(rate)

        def objective(parameters):
            p, c = expit(parameters[0]), np.exp(parameters[1])
            return -float(betabinom.logpmf(k, n, p*c, (1-p)*c).sum())

        fit = minimize(objective, [np.clip(logit(rate), -16, 16), 5.],
                       method="L-BFGS-B", bounds=[(-16, 16), (-4, 14)])
        if not fit.success or not np.isfinite(fit.fun):
            return cls(rate)
        # At the binomial boundary use the simpler likelihood.
        if fit.fun >= -binom.logpmf(k, n, rate).sum() - 1e-6:
            return cls(rate)
        return cls(float(expit(fit.x[0])), float(np.exp(fit.x[1])))

    def score(self, k, n, direction="upper"):
        k, n = np.broadcast_arrays(k, n)
        if self.concentration is None:
            distribution, parameters = binom, (n, self.rate)
        else:
            concentration = self.concentration
            distribution = betabinom
            parameters = (n, self.rate * concentration, (1-self.rate) * concentration)
        # Prefer the survival function. Some beta-binomial tails underflow in SciPy.
        with np.errstate(divide="ignore", invalid="ignore"):
            upper = distribution.logsf(k-1, *parameters)
            if distribution is betabinom:
                upper = np.asarray(upper).copy()
                for index in np.flatnonzero((n > 0) & ~np.isfinite(upper)):
                    support = np.arange(int(k.flat[index]), int(n.flat[index]) + 1)
                    upper.flat[index] = logsumexp(distribution.logpmf(
                        support, n.flat[index], *parameters[1:]))
            if direction == "two_sided":
                lower = distribution.logcdf(k, *parameters)
                upper = np.minimum(0., np.minimum(upper, lower) + np.log(2.))
        return np.where(n > 0, np.clip(-upper, 0., 700.), np.nan)


def session_columns(data, reference=None):
    """Same session and window summaries for raw and count-aware classifiers."""
    k, n = counts(data, "qber_key")
    total_k, total_n = k.sum(1), n.sum(1)
    if reference is None:
        total = np.divide(total_k, total_n, out=np.full(total_k.shape, np.nan), where=total_n > 0)
        window = np.divide(k, n, out=np.full(k.shape, np.nan), where=n > 0)
    else:
        total = reference.score(total_k, total_n)
        window = reference.score(k, n)
    peak = np.where(n > 0, window, -np.inf).max(1)
    return np.column_stack([total, np.where(total_n > 0, peak, np.nan)])


def fit_qber(data, honest, *, overdispersion=False):
    k, n = counts(data, "qber_key")
    return HonestCountModel.fit(k[honest].sum(1), n[honest].sum(1),
                                overdispersion=overdispersion)


def chsh(data):
    """Aggregate each setting's signed outcomes before calculating CHSH."""
    columns = [data.names.index(name) for name in CHSH_SETTINGS]
    num = data.num[..., columns].sum(1)
    den = data.den[..., columns].sum(1)
    corr = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
    return corr @ CHSH_SIGNS, num, den


def native_scores(data, honest):
    qber = session_columns(data)[:, 0]
    score = session_columns(data, fit_qber(data, honest))[:, 0]
    components = [score]
    metadata = {}
    for name, direction in NATIVE_CHANNELS[data.protocol]:
        if name not in data.names:
            continue
        k, n = (v.sum(1) for v in counts(data, name))
        if not n[honest].any():
            continue
        model = HonestCountModel.fit(k[honest], n[honest])
        components.append(model.score(k, n, direction))
        metadata[name] = model.rate
    scores = {"native_qber": qber}
    if data.protocol == "e91" and all(name in data.names for name in CHSH_SETTINGS):
        s, numerator, support = chsh(data)
        total = support[honest].sum(0)
        if np.all(total > 0):
            mean = (numerator[honest].sum(0) / total) @ CHSH_SIGNS
            # Each +/-1 outcome has variance at most one. This is a score
            # scale, not a CHSH p-value or a device-independent security bound.
            scale = np.sqrt(np.sum(1 / np.maximum(support, 1), axis=1))
            chsh_deficit = np.maximum(0, (mean-s)/scale)
            scores["native_chsh"] = -s
            scores["native_qber_chsh"] = score + chsh_deficit
            components.append(chsh_deficit)
            metadata["honest_chsh"] = float(mean)
    scores["native_joint"] = np.max(np.stack(components), axis=0)
    return scores, metadata
