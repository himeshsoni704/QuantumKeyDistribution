"""L2: do larger or generative models transfer better?

A causal network in four widths, pretraining with an autoencoder or a JEPA, and the
discriminator of a small GAN that sees honest sessions only. All use the common features of
E1. The first five E1 datasets are enough for this low-priority question.
"""

import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qkd_transfer.features import features, summaries

from . import e1, monitors, sessions
from .common import ALPHAS, ATTACKS, PROTOCOLS, alarm_row, auc, parallel, threshold, write_table

WIDTHS = (32, 64, 128, 256)
MODELS = tuple(f"causal network {w}" for w in WIDTHS) + ("ae_lstm", "jepa_lstm", "gan")


def gan(honest, epochs, seed, latent=8, width=64):
    """Discriminator logit of a GAN trained on standardised features of honest sessions."""
    torch.manual_seed(seed)
    size = honest.shape[1]
    generator = nn.Sequential(nn.Linear(latent, width), nn.ReLU(), nn.Linear(width, size))
    critic = nn.Sequential(nn.Linear(size, width), nn.LeakyReLU(0.2), nn.Linear(width, 1))
    settings = dict(lr=2e-4, betas=(0.5, 0.999))
    first = torch.optim.Adam(generator.parameters(), **settings)
    second = torch.optim.Adam(critic.parameters(), **settings)
    loss, x = nn.BCEWithLogitsLoss(), torch.as_tensor(honest, dtype=torch.float32)
    for _ in range(epochs):
        for ids in torch.randperm(len(x)).split(32):
            real, one, zero = x[ids], torch.ones(len(ids), 1), torch.zeros(len(ids), 1)
            fake = generator(torch.randn(len(ids), latent))
            second.zero_grad()
            (loss(critic(real), one) + loss(critic(fake.detach()), zero)).backward()
            second.step()
            first.zero_grad()
            loss(critic(fake), one).backward()
            first.step()
    return lambda z: -critic(torch.as_tensor(z, dtype=torch.float32)).detach().numpy()[:, 0]


def scorer(data, source, model, seed, epochs, device):
    """A function that maps (features, mask, protocol) to scores."""
    if model.startswith("causal"):
        from qkd_cross_protocol import runner

        width = int(model.split()[-1])
        cfg = runner.Cfg(hidden=width, epochs=epochs)
        with tempfile.TemporaryDirectory() as scratch:
            net, norm, _, _ = runner.training_run(
                *(Path(scratch), data, [source], cfg, "shared", seed, device, "l2", source)
            )

        def score(x, mask, protocol):
            n = len(x)
            block = (norm.transform(x, mask), mask, np.zeros(n), np.arange(n), [protocol] * n, norm.names)
            return runner.scores(net, block, device)

        return score
    d = data[source]
    if model == "gan":
        x, mask, _ = features(d, "common")
        ids = d.splits["train"][d.labels[d.splits["train"]] == 0]
        z = summaries(x[ids], mask[ids])
        mean, scale = z.mean(0), z.std(0).clip(1e-5)
        critic = gan((z - mean) / scale, 10 * epochs, seed)
        return lambda x, mask, protocol: critic((summaries(x, mask) - mean) / scale)
    from qkd_transfer.experiments import make_fit

    args = Namespace(epochs=epochs, patience=10, batch_size=32, lr=1e-3, device=device, threads=1, alpha=0.05)
    fit = make_fit([d], model, "common", "standard", "latent", args, seed)
    return lambda x, mask, protocol: fit["model"].score(fit["normalizer"].transform(x, mask), mask, args)


def evaluate(job):
    seed, root, source, model, model_seed, epochs, device = job
    data = sessions.load(root)
    score = scorer(data, source, model, model_seed, epochs, device)
    values = {}
    for target, d in data.items():
        x, mask, _ = features(d, "common")
        honest = d.splits["cal_B"][d.labels[d.splits["cal_B"]] == 0]
        test = d.splits["test"]
        values[target] = (score(x[honest], mask[honest], target), score(x[test], mask[test], target))
    rows = []
    for target, (honest, here) in values.items():
        labels, names, pooled = (
            data[target].labels[data[target].splits["test"]],
            ATTACKS[target],
            monitors.POOLED[target],
        )
        known = np.isin(labels, [0] + [names.index(a) + 1 for a in pooled])
        for procedure, reference in (("source threshold", values[source][0]), ("threshold reset", honest)):
            if procedure == "threshold reset" and source == target:
                continue
            for alpha in ALPHAS:
                tau = threshold(reference, alpha)
                if tau is None:
                    continue
                keys = dict(dataset=seed, model=model, model_seed=model_seed, source=source, target=target)
                keys.update(procedure=procedure, alpha=alpha, auc=auc(labels[known] > 0, here[known]))
                rows.append(alarm_row(here > tau, labels, names, pooled, **keys))
    return rows


def run(run):
    roots = dict(list(e1.datasets(run).items())[: run.size(5, 1)])
    seeds, models = run.size((0, 1, 2), (0,)), run.size(MODELS, (MODELS[0], *MODELS[-3:]))
    epochs = run.size(100, 2)
    jobs = [
        (s, r, source, model, m, epochs, run.device)
        for s, r in roots.items()
        for source in PROTOCOLS
        for model in models
        for m in seeds
    ]
    rows = [r for part in parallel(evaluate, jobs, run.workers) for r in part]
    results = write_table(run, "L2", "all_results", rows)
    keys = ["model", "procedure", "alpha", "source", "target"]
    means = results.groupby([*keys, "dataset"], as_index=False)[["far", "recall", "auc"]].mean()
    write_table(run, "L2", "means", means.groupby(keys, as_index=False)[["far", "recall", "auc"]].mean())
