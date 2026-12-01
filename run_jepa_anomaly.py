#!/usr/bin/env python3
"""Compare honest-only QKD anomaly detectors on saved simulation splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from qkd_transfer.data import load_runs, sha256
from qkd_transfer.evaluation import binomial_ci, honest_threshold, save_json
from qkd_transfer.features import Preprocessor, features, summaries
from qkd_transfer.masked_gan import fit_masked_gan, gan_scores
from qkd_transfer.models import Network, batches, pretrain, seed_all


def maskable_windows(valid):
    """Require an observed window and earlier observed context."""
    return valid & (valid.cumsum(-1) > 1)


def pretraining_mask(valid, mode, generator, fraction):
    eligible = maskable_windows(valid)
    available = eligible.sum(-1, keepdim=True)
    count = (available * fraction).round().long().clamp_min(1).minimum(available)
    # Preserve at least the first observed window as causal context.
    if mode == 'block':
        rank = eligible.cumsum(-1) - 1
        start = (torch.rand((len(valid), 1), generator=generator, device=valid.device)
                 * (available - count + 1)).long()
        return eligible & (rank >= start) & (rank < start + count)
    priority = torch.rand(valid.shape, generator=generator, device=valid.device)
    rank = priority.masked_fill(~eligible, 2).argsort(-1).argsort(-1)
    return eligible & (rank < count)


@torch.inference_mode()
def jepa_features(net, teacher, x, mask, args):
    """Summarize encoder outputs and per-window causal prediction errors."""
    net.to(args.device).eval().requires_grad_(False)
    teacher.to(args.device).eval()
    result = []
    for ids in batches(len(x), args.batch_size):
        a = torch.as_tensor(x[ids], device=args.device)
        m = torch.as_tensor(mask[ids], device=args.device)
        latent = net.latent(a, m)
        valid = m.any(-1)
        eligible = maskable_windows(valid)
        target = teacher(torch.cat((a, m.float()), -1))
        error = torch.zeros_like(valid, dtype=latent.dtype)
        positions = torch.arange(valid.shape[-1], device=args.device)
        # Score each eligible window once under the same fixed masking schedule
        # for every model. The prediction never sees the scored window itself.
        for phase in range(4):
            hidden = eligible & (positions % 4 == phase)
            predicted, _ = net.predictor(latent.masked_fill(hidden[..., None], 0))
            residual = (predicted - target).square().mean(-1)
            error = torch.where(hidden, residual, error)
        pooling = summaries(latent.cpu().numpy(),
                            valid[..., None].expand_as(latent).cpu().numpy())
        errors = error.cpu().numpy()
        scored_windows = eligible.cpu().numpy()
        residuals = np.array([[row[take].mean(), np.quantile(row[take], .95)]
                              for row, take in zip(errors, scored_windows)])
        result.append(np.column_stack((pooling, residuals)))
    return np.concatenate(result)


def forest_scores(x, train, args, seed):
    forest = IsolationForest(n_estimators=args.trees, random_state=seed, n_jobs=args.threads)
    forest.fit(x[train])
    return -forest.score_samples(x)


def gan_arm(name, x, available, normalizer, train, val, args, seed, out, jepa=None):
    print(f'Seed {seed}, {name}: honest-only GAN', flush=True)
    values, valid = x, available
    checkpoint = dict(input_mean=torch.as_tensor(normalizer.mean),
                      input_std=torch.as_tensor(normalizer.std),
                      input_features=normalizer.names, mask_fraction=args.mask_fraction)
    if jepa is not None:
        with torch.inference_mode():
            values = np.concatenate([
                jepa.latent(torch.as_tensor(x[ids], device=args.device),
                            torch.as_tensor(available[ids], device=args.device)).cpu().numpy()
                for ids in batches(len(x), args.batch_size)
            ])
        valid = np.broadcast_to(available.any(-1)[..., None], values.shape)
        latent_names = [f'latent_{i}' for i in range(values.shape[-1])]
        latent_norm = Preprocessor.fit(values[train], valid[train], normalizer.fit_groups,
                                       latent_names)
        values = latent_norm.transform(values, valid)
        checkpoint.update(encoder=jepa.encoder.cpu().state_dict(),
                          latent_mean=torch.as_tensor(latent_norm.mean),
                          latent_std=torch.as_tensor(latent_norm.std))

    def block_mask(valid_windows, generator, fraction):
        return pretraining_mask(valid_windows, 'block', generator, fraction)

    generator, discriminator, history = fit_masked_gan(
        values, valid, available, train, val, args, seed, block_mask)
    scores = gan_scores(generator, values, valid, available, args)
    checkpoint.update(generator=generator.cpu().state_dict(),
                      discriminator=discriminator.state_dict(),
                      output_size=values.shape[-1], condition_size=values.shape[-1] + x.shape[-1] + 1)
    directory = out / 'checkpoints' / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / f'{name}.pt'
    temporary = file.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(file)
    return scores, history


def evaluate(data, ids, score, threshold, family_names):
    labels = data.labels[ids]
    scored = np.isfinite(score)
    alerted = scored & (score > threshold)
    y = (labels[scored] != 0)
    honest = scored & (labels == 0)
    attacked = scored & (labels != 0)
    honest_n, attack_n = int(honest.sum()), int(attacked.sum())
    false_alarms = int(alerted[honest].sum())
    hits = int(alerted[attacked].sum())
    have_both = bool(honest_n and attack_n)
    metrics = dict(test_runs=len(ids), scored_runs=int(scored.sum()),
                   honest_runs=int((labels == 0).sum()), honest_scored=honest_n,
                   attacked_runs=int((labels != 0).sum()), attacked_scored=attack_n,
                   honest_false_alarms=false_alarms, attacks_flagged=hits,
                   honest_false_alarm_rate=false_alarms / honest_n if honest_n else None,
                   attack_recall=hits / attack_n if attack_n else None,
                   macro_f1=float(f1_score(y, alerted[scored], average='macro', labels=[0, 1],
                                           zero_division=0)) if have_both else None,
                   auroc=float(roc_auc_score(y, score[scored])) if have_both else None,
                   average_precision=float(average_precision_score(y, score[scored])) if have_both else None)
    for key, count, total in [('honest_false_alarm', false_alarms, honest_n),
                              ('attack_recall', hits, attack_n)]:
        metrics[key + '_ci95_low'], metrics[key + '_ci95_high'] = binomial_ci(count, total)
    families = []
    for label in np.unique(labels):
        family = labels == label
        n_scored = int((family & scored).sum())
        n_alerted = int((family & alerted).sum())
        low, high = binomial_ci(n_alerted, n_scored)
        families.append(dict(label=int(label), family=family_names.get(label, f'label_{label}'),
                             runs=int(family.sum()), scored_runs=n_scored, alerts=n_alerted,
                             alert_rate=n_alerted / n_scored if n_scored else None,
                             ci95_low=low, ci95_high=high))
    return metrics, families, alerted


def run(args):
    data = load_runs(args.data_root, args.protocol)
    raw, available, names = features(data, args.schema)
    qber, qber_available, _ = features(data, 'qber')
    # Compare detectors on the same cohort and keep excluded runs in the export.
    eligible = (available.any(-1).sum(-1) >= 2) & qber_available.any(axis=(1, 2))
    ids = np.flatnonzero(eligible)
    index = np.full(len(data.labels), -1)
    index[ids] = np.arange(len(ids))

    honest = {}
    for split in ('train', 'val', 'cal_B'):
        rows = data.splits[split]
        honest[split] = rows[(data.labels[rows] == 0) & eligible[rows]]
        if not len(honest[split]):
            raise ValueError(f'No eligible honest runs in {split}')
    train, val, cal = (index[honest[split]] for split in ('train', 'val', 'cal_B'))
    selected_splits = [split for split in ('test', 'stress') if len(data.splits.get(split, []))]
    if not any(eligible[data.splits['test']]):
        raise ValueError('No eligible test runs')

    out = Path(args.out).resolve()
    source = Path(args.data_root).resolve()
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('Choose a separate output directory outside the dataset')
    out.mkdir(parents=True, exist_ok=False)
    code = [Path(__file__).resolve(), *sorted((Path(__file__).parent / 'qkd_transfer').glob('*.py'))]
    save_json(out / 'manifest.json', dict(options=vars(args), provenance=data.provenance,
              code_sha256={str(p.relative_to(Path(__file__).parent.resolve())): sha256(p) for p in code},
              features=names, honest_groups={k: data.groups[v] for k, v in honest.items()},
              excluded_runs=int((~eligible).sum()), evaluated_splits=selected_splits))
    torch.set_num_threads(args.threads)
    raw, available = raw[ids], available[ids]
    normalizer = Preprocessor.fit(raw[train], available[train], data.groups[honest['train']], names)
    x = normalizer.transform(raw, available)
    raw_summaries = summaries(raw, available)
    qber_score = qber[ids].sum(axis=(1, 2)) / qber_available[ids].sum(axis=(1, 2))
    cfg = data.provenance.get('config', {})
    holdout = cfg.get('holdout_attack')
    family_names = dict(enumerate(n for n in cfg.get('classes', {}).get(args.protocol, [])
                                  if n != holdout))
    family_names[0] = 'honest'
    family_names[-1] = holdout or 'unknown_attack'
    results, families, predictions, histories, calibrations = [], [], [], {}, []

    for seed in args.seeds:
        scores = {'qber': qber_score, 'raw_isolation_forest': forest_scores(raw_summaries, train, args, seed)}
        if args.gan:
            name = 'gan_raw_inpainting'
            scores[name], histories[f'{seed}/{name}'] = gan_arm(
                name, x, available, normalizer, train, val, args, seed, out)
        for mode in args.masking:
            print(f'Seed {seed}, {mode} masking: honest-only JEPA', flush=True)
            seed_all(seed)
            net = Network(len(names), 'jepa_lstm', 'latent')
            rng = torch.Generator(device=args.device).manual_seed(seed)

            def masking(valid, training):
                if training:
                    return pretraining_mask(valid, mode, rng, args.mask_fraction)
                # Use an identical deterministic validation scheme for both models.
                val_rng = torch.Generator(device=args.device).manual_seed(seed)
                return pretraining_mask(valid, 'random', val_rng, args.mask_fraction)

            history, teacher = pretrain(net, x[train], available[train], x[val], available[val],
                                        args, seed, window_mask=masking, return_teacher=True)
            histories[f'{seed}/{mode}'] = history
            embedding = jepa_features(net, teacher, x, available, args)
            scores[f'jepa_{mode}_prediction_error'] = embedding[:, -1]  # Session's 95th percentile.
            scores[f'jepa_{mode}_isolation_forest'] = forest_scores(embedding, train, args, seed)
            if args.gan:
                name = f'gan_jepa_{mode}_inpainting'
                scores[name], histories[f'{seed}/{name}'] = gan_arm(
                    name, x, available, normalizer, train, val, args, seed, out, jepa=net)

        for detector, score in scores.items():
            if not np.isfinite(score).all():
                raise ValueError(f'{detector} returned non-finite scores')
            calibration = honest_threshold(score[cal], args.alpha, upper_bound=np.inf)
            threshold = calibration['threshold']
            calibrations.append(dict(seed=seed, detector=detector, **calibration))
            for split in selected_splits:
                rows = data.splits[split]
                values = np.full(len(rows), np.nan)
                keep = eligible[rows]
                values[keep] = score[index[rows[keep]]]
                context = dict(seed=seed, detector=detector, split=split)
                metrics, by_family, alerts = evaluate(data, rows, values, threshold, family_names)
                results.append(dict(**context, nominal_honest_far=args.alpha, threshold=threshold,
                                    insufficient_resolution=calibration['insufficient_resolution'], **metrics))
                families.extend(dict(**context, **row) for row in by_family)
                predictions.extend(dict(**context, group=group, label=int(label), score=value,
                                        alerted=bool(alert) if usable else None)
                                   for group, label, value, alert, usable in
                                   zip(data.groups[rows], data.labels[rows], values, alerts, keep))

    pd.DataFrame(results).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(families).to_csv(out / 'per_attack.csv', index=False)
    pd.DataFrame(predictions).to_csv(out / 'predictions.csv', index=False)
    save_json(out / 'calibration.json', calibrations)
    save_json(out / 'training_history.json', histories)
    print(f'Finished. Results: {out / "metrics.csv"}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True, help='New output directory')
    parser.add_argument('--protocol', choices=['bb84', 'bkm07', 'e91'], default='e91')
    parser.add_argument('--schema', choices=['common', 'common_support', 'full'], default='full')
    parser.add_argument('--masking', nargs='+', choices=['random', 'block'], default=['random', 'block'])
    parser.add_argument('--mask-fraction', type=float, default=.25)
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--gan', action='store_true', help='Also fit GANs on raw and frozen JEPA windows')
    parser.add_argument('--gan-epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--trees', type=int, default=200)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    if min(args.epochs, args.gan_epochs, args.patience, args.batch_size, args.threads, args.trees) < 1:
        parser.error('epoch limits, patience, batch size, threads and trees must be positive')
    if not (0 < args.alpha < 1 and 0 < args.mask_fraction < 1 and np.isfinite(args.lr) and args.lr > 0):
        parser.error('invalid alpha, mask fraction or learning rate')
    if len(set(args.masking)) != len(args.masking) or len(set(args.seeds)) != len(args.seeds):
        parser.error('masking modes and seeds must be unique')
    if any(not 0 <= seed <= 2**32 - 1 for seed in args.seeds):
        parser.error('seeds must be between 0 and 2**32 - 1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable in this Python environment')
    run(args)


if __name__ == '__main__':
    main()
