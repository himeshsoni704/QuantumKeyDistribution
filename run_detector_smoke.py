"""Protocol-specific, frozen-source transfer and pooled binary attack detection."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.covariance import LedoitWolf
from xgboost import XGBClassifier

from qkd_transfer.data import load_runs
from qkd_transfer.detector_smoke import classifier, fit_adversary, timegan_features
from qkd_transfer.evaluation import honest_threshold, save_json
from qkd_transfer.features import features, Preprocessor
from qkd_transfer.models import Network, pretrain, seed_all
from run_jepa_anomaly import evaluate

PROTOCOLS = ('bb84', 'bkm07', 'e91')


def training_ids(d, budget):
    # Round robin over original classes with a fixed draw, shared by model seeds.
    rng = np.random.default_rng(183)
    ids = d.splits['train']
    bins = [list(rng.permutation(ids[d.labels[ids] == label])) for label in np.unique(d.labels[ids])]
    if sum(map(len, bins)) < budget or budget < len(bins):
        raise ValueError(f'{d.protocol}: insufficient training capacity or class coverage')
    chosen = []
    while len(chosen) < budget:
        for group in bins:
            if group and len(chosen) < budget:
                chosen.append(group.pop())
    return np.array(chosen)


def detectors(a, mask, train, val, binary, drift, args, seed):
    x = torch.tensor(np.concatenate([a, mask], -1), dtype=torch.float32)
    t = x[train]
    y = torch.tensor(binary[train], dtype=torch.float32)
    zero = torch.zeros(len(x))
    settings = SimpleNamespace(device='cpu', epochs=args.epochs, lr=.001,
                               batch_size=32, patience=3)
    seed_all(seed)
    net = Network(a.shape[-1], 'jepa_lstm', 'latent')
    honest = train[binary[train] == 0]
    pretrain(net, a[honest], mask[honest], a[val], mask[val], settings, seed)
    with torch.no_grad():
        z = net.latent(torch.tensor(a), torch.tensor(mask)).detach()
    valid = torch.tensor(mask.any(-1))
    pooled = ((z * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)).numpy()
    covariance = LedoitWolf().fit(pooled[honest])
    yield 'jepa_mahalanobis', covariance.mahalanobis(pooled)

    def supervised(name, representation, arch):
        seed_all(seed)
        head = classifier(representation[train], y, arch, args.epochs)
        with torch.no_grad():
            return name, head(representation).numpy()

    yield supervised('jepa_transformer', z, 'transformer')
    seed_all(seed)
    tg = timegan_features(t, args.epochs)
    yield supervised('timegan_classifier', tg(x).detach(), 'mlp')
    for arch in ('dcgan', 'sagan', 'gru'):
        seed_all(seed)
        gan = fit_adversary(t, y, arch, args.epochs)
        with torch.no_grad():
            yield arch + '_discriminator_classifier', gan.judge(x, zero)[1].numpy()
    h = gan.encoder(x).detach()
    yield supervised('gan_cnn_lstm', h, 'cnn_lstm')
    yield supervised('gan_jepa_fusion', torch.cat([h, z], -1), 'mlp')
    latent_input = torch.cat([z * valid[..., None], valid[..., None].expand_as(z)], -1)
    latent_gan = fit_adversary(latent_input[train], y, 'gru', args.epochs)
    yield supervised('gan_on_jepa_classifier', latent_gan.encoder(latent_input).detach(), 'mlp')

    seed_all(seed)
    conditional = fit_adversary(t, y, 'gru', args.epochs, conditional=True, supervised=False)
    with torch.no_grad():
        # Test labels never enter the conditional discriminator.
        yield 'cgan_conditional_discriminator', (conditional.judge(x, zero+1)[0] -
                                                 conditional.judge(x, zero)[0]).numpy()
    hc = conditional.encoder(x).detach()
    yield supervised('cgan_mlp', hc, 'mlp')
    seed_all(seed)
    acgan = fit_adversary(t, y, 'gru', args.epochs, conditional=True, auxiliary=True)
    with torch.no_grad():
        yield 'acgan_aux_classifier', acgan.judge(x, zero)[1].numpy()
    yield supervised('acgan_transformer', acgan.encoder(x).detach(), 'transformer')

    seed_all(seed)
    wgan = fit_adversary(t, y, 'gru', args.epochs, wasserstein=True, supervised=False)
    hw = wgan.encoder(x).detach().mean(1).numpy()
    tree = XGBClassifier(n_estimators=12, max_depth=2, n_jobs=1, random_state=seed)
    tree.fit(hw[train], y.numpy())
    yield 'wgan_xgboost', tree.predict_proba(hw)[:, 1]

    # Separate honest generators for stationary and drifting links. Metadata selects
    # training rows only. The shared discriminator never receives the regime tag.
    stationary = honest[drift[honest] == 0]
    drifting = honest[drift[honest] > 0]
    if len(stationary) and len(drifting):
        honest_models = []
        for subset in (stationary, drifting):
            noise_gan = fit_adversary(x[subset], zero[subset], 'gru', args.epochs, supervised=False)
            honest_models.append(noise_gan)
        from qkd_transfer.detector_smoke import Adversary
        joint = Adversary(x.shape[-1], 'gru', False)
        opt = torch.optim.Adam([*joint.encoder.parameters(), *joint.real.parameters()], lr=.001)
        for _ in range(args.epochs):
            losses = []
            for generator, subset in zip(honest_models, (stationary, drifting)):
                real = x[subset]
                values, observed = real.chunk(2, -1)
                with torch.no_grad():
                    generated = generator.generator(torch.randn(*real.shape[:2], 8))
                    fake = torch.cat([generated[..., :values.shape[-1]] * observed, observed], -1)
                losses.append(F.softplus(-joint.judge(real, zero[subset])[0]).mean() +
                              F.softplus(joint.judge(fake, zero[subset])[0]).mean())
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            opt.step()
        with torch.no_grad():
            yield 'dual_honest_noise_joint_discriminator', -joint.judge(x, zero)[0].numpy()
    else:
        print('Skipping dual honest/noise discriminator: missing labelled drift regime in training sample', flush=True)

    embeddings = []
    for label in (0, 1):
        seed_all(seed)
        chosen = y == label
        model = fit_adversary(t[chosen], y[chosen], 'gru', args.epochs, supervised=False)
        with torch.no_grad():
            logits = model.judge(x, zero)[0]
            if label == 0:
                yield 'honest_noise_gan_anomaly', -logits.numpy()
            embeddings.append(torch.cat([model.encoder(x), logits[:, None, None].expand(-1, x.shape[1], 1)], -1))
    yield supervised('dual_gan_joint_discriminator', torch.cat(embeddings, -1), 'mlp')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--e91-root', help='Optional separate saved E91 dataset')
    p.add_argument('--out', required=True)
    p.add_argument('--runs', type=int, default=25)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    p.add_argument('--epochs', type=int, default=3)
    args = p.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('Use positive epochs and distinct seeds')
    torch.set_num_threads(1)
    datasets = {s:load_runs(args.e91_root if s=='e91' and args.e91_root else args.data_root, s)
                for s in PROTOCOLS}
    raw, masks, labels, groups, split = [], [], [], [], {}
    drift = []
    offset = 0
    for s,d in datasets.items():
        root = Path(args.e91_root if s == 'e91' and args.e91_root else args.data_root)
        folder = root / 'data' if (root / 'data/feature_schema.json').exists() else root
        meta_path = folder / s / 'eval_meta.json'
        records = json.loads(meta_path.read_text()) if meta_path.exists() else []
        settings = {str(r.get('group_id', r.get('run_id'))): r.get('simulator_noise_settings', {}).get('drift_amp', np.nan)
                    for r in records}
        drift.extend(settings.get(g.split(':', 1)[1], np.nan) for g in d.groups)
        x,m,names = features(d,'common')
        raw.append(x)
        masks.append(m)
        labels.extend(d.labels)
        groups.extend(d.groups)
        split[s] = {k:offset+ids for k,ids in d.splits.items()}
        split[s]['train'] = offset+training_ids(d,args.runs)
        offset += len(x)
    raw, masks = np.concatenate(raw), np.concatenate(masks)
    labels, groups = np.asarray(labels), np.asarray(groups)
    binary = (labels != 0).astype(int)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'manifest.json', dict(options=vars(args),datasets={s:d.provenance for s,d in datasets.items()},
              train_groups={s:groups[v['train']] for s,v in split.items()}, schema=names))
    drift = np.asarray(drift, dtype=float)
    results, predictions = [], []
    for sources in [(s,) for s in PROTOCOLS]+[PROTOCOLS]:
        def ids(part):
            return np.concatenate([split[s][part] for s in sources])
        train, cal, val = ids('train'), ids('cal_B'), ids('val')
        cal, val = cal[labels[cal]==0], val[labels[val]==0]
        ref = train[labels[train]==0]
        honest_scaler = Preprocessor.fit(raw[ref],masks[ref],groups[ref],names)
        x = honest_scaler.transform(raw,masks)
        for seed in args.seeds:
            print(f'Fitting {sources} seed {seed}', flush=True)
            for model,score in detectors(x,masks,train,val,binary,drift,args,seed):
                if not np.isfinite(score).all():
                    raise ValueError(f'{model}: nonfinite scores')
                calibration = honest_threshold(score[cal],.05,upper_bound=np.inf)
                for target in PROTOCOLS:
                    regime = 'pooled' if len(sources)>1 else 'within' if target in sources else 'zero_shot'
                    for part in ('test','stress'):
                        test = split[target].get(part,[])
                        if not len(test):
                            continue
                        meta = dict(regime=regime, source='+'.join(sources),target=target,
                                    split=part,seed=seed,model=model,threshold=calibration['threshold'],
                                    calibration_n=len(cal),insufficient_resolution=calibration['insufficient_resolution'])
                        metrics,_,alert = evaluate(datasets[target],datasets[target].splits[part],
                                                   score[test],calibration['threshold'],{})
                        results.append(dict(**meta, **metrics))
                        predictions.append(pd.DataFrame(dict(**meta,group=groups[test],original_label=labels[test],
                                                             score=score[test],alert=alert)))
    pd.DataFrame(results).to_csv(out/'metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'predictions.csv.gz',index=False)
    print(f'Completed {len(results)} evaluation rows in {out}')


if __name__ == '__main__':
    main()
