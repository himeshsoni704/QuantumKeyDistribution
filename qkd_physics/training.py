"""Run-level fits; validation-only selection and honest calibration are separate."""

import copy
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from qkd_transfer.models import BinaryModel, seed_all, batches
from qkd_transfer.features import summaries
from .models import Detector, CLASSICAL

LEGACY = ("ae_lstm", "jepa_lstm", "legacy_mlp", "legacy_lstm")
ANOMALY = ("ae", "denoising_ae", "predictive_gru", "predictive_tcn")


class Anomaly(nn.Module):
    def __init__(self, f, kind, width=32):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(
            nn.Linear(2 * f, width), nn.ReLU(), nn.Linear(width, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, width), nn.ReLU(), nn.Linear(width, f)
        )
        self.forecaster = Detector(f, "tcn", width)
        from .models import Temporal

        self.tcn = Temporal(width, "tcn")
        self.project = nn.Linear(2 * f, width)
        self.output = nn.Linear(width, f)

    def errors(self, x, m, training=False):
        if self.kind.startswith("predictive"):
            if self.kind == "predictive_gru":
                pred = self.forecaster.predict_next(x, m)
            else:
                pred = self.output(
                    self.tcn(
                        self.project(torch.cat([x[:, :-1], m[:, :-1].float()], -1)),
                        m[:, :-1].any(-1),
                    )
                )
            valid = m[:, 1:] & m[:, :-1]
            target = x[:, 1:]
        else:
            corrupted = (
                x + torch.randn_like(x) * 0.1
                if training and self.kind == "denoising_ae"
                else x
            )
            pred = self.decoder(self.encoder(torch.cat([corrupted, m.float()], -1)))
            valid = m
            target = x
        loss = (pred - target).square() * valid
        return loss.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)


class Fit:
    def __init__(self, kind, n_features, config, seed):
        seed_all(seed)
        self.kind, self.config, self.seed = kind, config, seed
        self.history = []
        self.estimator = None
        self.legacy = None
        self.net = None
        if kind in LEGACY:
            self.legacy = BinaryModel(
                kind.replace("legacy_", ""),
                n_features,
                config.get("representation", "latent"),
            )
        elif kind in ANOMALY:
            self.net = Anomaly(n_features, kind, config["width"])
        elif kind not in CLASSICAL:
            self.net = Detector(
                n_features, kind, config["width"], config["pooling"], config["branches"]
            )

    def args(self):
        return SimpleNamespace(
            epochs=self.config["epochs"],
            patience=self.config["patience"],
            batch_size=self.config["batch_size"],
            lr=self.config["lr"],
            device=self.config["device"],
            threads=self.config["threads"],
        )

    def _tensor(self, a):
        return torch.as_tensor(a, device=self.config["device"])

    def fit(self, train, val, mode="scratch"):
        x, m, y, p = train
        vx, vm, vy, vp = val
        cfg = self.config
        seed_all(self.seed)
        begin = time.monotonic()
        if self.legacy:
            self.legacy.fit(x, m, y, vx, vm, vy, self.args(), self.seed, mode=mode)
            self.seconds = time.monotonic() - begin
            return self
        if self.kind in CLASSICAL:
            if mode != "scratch":
                raise ValueError("Classical baselines use scratch fits only")
            models = {
                "logistic": lambda: LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=self.seed
                ),
                "rf": lambda: RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    n_jobs=cfg["threads"],
                    random_state=self.seed,
                ),
                "decision_tree": lambda: DecisionTreeClassifier(
                    min_samples_leaf=3, class_weight="balanced", random_state=self.seed
                ),
                "svm": lambda: SVC(
                    probability=True, class_weight="balanced", random_state=self.seed
                ),
                "boosting": lambda: HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=15,
                    early_stopping=False,
                    random_state=self.seed,
                ),
                "isolation_forest": lambda: IsolationForest(
                    n_estimators=200, n_jobs=cfg["threads"], random_state=self.seed
                ),
            }
            if self.kind == "xgboost":
                from xgboost import XGBClassifier

                self.estimator = XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    n_jobs=cfg["threads"],
                    random_state=self.seed,
                )
            elif self.kind in ("minirocket", "multirocket"):
                from aeon.classification.convolution_based import (
                    MiniRocketClassifier,
                    MultiRocketClassifier,
                )

                self.estimator = (
                    MiniRocketClassifier
                    if self.kind == "minirocket"
                    else MultiRocketClassifier
                )(n_jobs=cfg["threads"], random_state=self.seed)
            else:
                self.estimator = models[self.kind]()
            a = self.design(x, m)
            if self.kind == "isolation_forest":
                self.estimator.fit(a[y == 0])
            elif self.kind in ("boosting", "xgboost"):
                self.estimator.fit(
                    a, y, sample_weight=compute_sample_weight("balanced", y)
                )
            else:
                self.estimator.fit(a, y)
        else:
            net = self.net.to(cfg["device"])
            anomaly = self.kind in ANOMALY
            if mode != "scratch":
                net.adapt(mode)
            if isinstance(net, Detector):
                # Only full adaptation trains new private branches.
                if mode in ("scratch", "full"):
                    net.seen_protocols[
                        torch.as_tensor(np.unique(p), device=cfg["device"])
                    ] = True
                if self.kind == "physics_multibranch" and mode == "scratch":
                    self._forecast_pretrain(
                        x[y == 0], m[y == 0], vx[vy == 0], vm[vy == 0]
                    )
                for module in (net.forecaster, net.forecast_head):
                    for parameter in module.parameters():
                        parameter.requires_grad = False
            if anomaly:
                x, m, y, p = x[y == 0], m[y == 0], y[y == 0], p[y == 0]
                vx, vm, vy, vp = vx[vy == 0], vm[vy == 0], vy[vy == 0], vp[vy == 0]
            if not len(x) or not len(vx):
                raise ValueError("Training and validation observations required")
            optimizer = torch.optim.AdamW(
                [a for a in net.parameters() if a.requires_grad],
                lr=cfg["lr"],
                weight_decay=1e-4,
            )
            rng = np.random.default_rng(self.seed)
            best = float("inf")
            stale = 0
            state = copy.deepcopy(net.state_dict())
            weights = (
                np.ones(len(y), dtype="float32")
                if anomaly
                else compute_sample_weight("balanced", y).astype("float32")
            )
            for epoch in range(cfg["epochs"]):
                net.train()
                for ids in batches(len(x), cfg["batch_size"], rng):
                    a, mask = self._tensor(x[ids]), self._tensor(m[ids])
                    optimizer.zero_grad()
                    if anomaly:
                        loss = net.errors(a, mask, True).mean()
                    else:
                        output = net(
                            a,
                            mask,
                            self._tensor(p[ids]),
                            cfg["domain_weight"] if self.kind == "dann" else 0.0,
                        )
                        target = self._tensor(y[ids].astype("float32"))
                        bce = nn.functional.binary_cross_entropy_with_logits(
                            output["logit"], target, reduction="none"
                        )
                        if cfg["loss"] == "focal":
                            bce = bce * (1 - torch.exp(-bce)).square()
                        if cfg["loss"] == "cost":
                            bce = bce * torch.where(
                                target == 0, cfg["honest_cost"], 1.0
                            )
                        loss = (bce * self._tensor(weights[ids])).mean()
                        if self.kind == "dann" and len(np.unique(p)) > 1:
                            loss = loss + nn.functional.cross_entropy(
                                output["domain"], self._tensor(p[ids])
                            )
                        if (
                            self.kind in ("shared_private", "physics_multibranch")
                            and cfg["orth_weight"]
                        ):
                            cosine = nn.functional.cosine_similarity(
                                output["shared"], output["private"]
                            )
                            loss = loss + cfg["orth_weight"] * cosine.square().mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5)
                    optimizer.step()
                net.eval()
                values = []
                with torch.no_grad():
                    for ids in batches(len(vx), cfg["batch_size"]):
                        a, mask = self._tensor(vx[ids]), self._tensor(vm[ids])
                        if anomaly:
                            v = net.errors(a, mask)
                        else:
                            logits = net(a, mask, self._tensor(vp[ids]))["logit"]
                            v = nn.functional.binary_cross_entropy_with_logits(
                                logits,
                                self._tensor(vy[ids].astype("float32")),
                                reduction="none",
                            )
                        values.extend(v.cpu().tolist())
                value = float(np.mean(values))
                self.history.append({"epoch": epoch + 1, "validation_loss": value})
                if value < best - 1e-4:
                    best = value
                    stale = 0
                    state = copy.deepcopy(net.state_dict())
                else:
                    stale += 1
                if stale >= cfg["patience"]:
                    break
            self.parameters_receiving_gradients = [
                name
                for name, parameter in net.named_parameters()
                if parameter.grad is not None
            ]
            net.load_state_dict(state)
            net.cpu()
        self.seconds = time.monotonic() - begin
        return self

    def _forecast_pretrain(self, x, m, vx, vm):
        if not len(x) or not len(vx):
            raise ValueError("Honest training and validation required")
        net = self.net
        cfg = self.config
        opt = torch.optim.AdamW(
            list(net.forecaster.parameters()) + list(net.forecast_head.parameters()),
            lr=cfg["lr"],
        )
        best = float("inf")
        stale = 0
        state = None
        self.forecast_history = []

        def objective(a, mask):
            valid = mask[:, 1:] & mask[:, :-1]
            err = (net.predict_next(a, mask) - a[:, 1:]).square() * valid
            return err.sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)

        for epoch in range(cfg["epochs"]):
            for ids in batches(
                len(x), cfg["batch_size"], np.random.default_rng(self.seed + epoch)
            ):
                opt.zero_grad()
                objective(self._tensor(x[ids]), self._tensor(m[ids])).mean().backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
            with torch.no_grad():
                vals = []
                for ids in batches(len(vx), cfg["batch_size"]):
                    vals.extend(
                        objective(self._tensor(vx[ids]), self._tensor(vm[ids]))
                        .cpu()
                        .tolist()
                    )
            value = float(np.mean(vals))
            self.forecast_history.append(value)
            if value < best - 1e-4:
                best = value
                stale = 0
                state = copy.deepcopy(net.state_dict())
            else:
                stale += 1
            if stale >= cfg["patience"]:
                break
        net.load_state_dict(state)

    def design(self, x, m):
        if self.kind in ("minirocket", "multirocket"):
            return np.concatenate([x, m], -1).transpose(0, 2, 1)
        return summaries(x, m)

    def score(self, x, m, p):
        if self.legacy:
            score = self.legacy.score(x, m, self.args())
            if self.legacy.net is not None:
                self.legacy.net.cpu()
            return score
        if self.estimator is not None:
            a = self.design(x, m)
            if self.kind == "isolation_forest":
                return 1 / (1 + np.exp(self.estimator.score_samples(a)))
            return self.estimator.predict_proba(a)[:, 1]
        net = self.net.to(self.config["device"]).eval()
        results = []
        with torch.no_grad():
            for ids in batches(len(x), self.config["batch_size"]):
                a, mask = self._tensor(x[ids]), self._tensor(m[ids])
                if self.kind in ANOMALY:
                    error = net.errors(a, mask)
                    score = error / (
                        1 + error
                    )  # bounded monotone, NOT calibrated probability
                else:
                    score = net(a, mask, self._tensor(p[ids]))["logit"].sigmoid()
                results.extend(score.cpu().tolist())
        net.cpu()
        return np.asarray(results)
