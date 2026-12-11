"""Read-only v4 versus v5 comparison; does not select hyperparameters on test."""
from pathlib import Path
import argparse
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--v4',default='out_physics_v4/lambda_sweep_full/results.csv')
    p.add_argument('--v5',default='out_physics_v5/lambda_sweep_full/results.csv')
    args=p.parse_args()
    a=pd.read_csv(args.v4)
    b=pd.read_csv(args.v5)
    keys=['protocol','seed','physics_weight','split','target_fpr']
    metrics=['auroc','macro_f1','attack_recall','observed_fpr','brier']
    if len(a)!=len(b):
        print(f'NOTICE: v4 {len(a)} rows, v5 {len(b)} rows: only matched jobs will compare.')
    c=a[keys+metrics].merge(b[keys+metrics],on=keys,suffixes=('_v4','_v5'),validate='one_to_one')
    if c.empty:
        raise SystemExit('No common evaluation rows')
    for metric in metrics:
        c['delta_'+metric]=c[metric+'_v5']-c[metric+'_v4']
    keys2=['protocol','physics_weight','split','target_fpr']
    f=c.groupby(keys2,as_index=False).agg(
        paired_seeds=('seed','nunique'),
        auroc_v4=('auroc_v4','mean'),
        auroc_v5=('auroc_v5','mean'),
        auroc_change=('delta_auroc','mean'),
        recall_change=('delta_attack_recall','mean'),
        fpr_change=('delta_observed_fpr','mean'))
    print('\n========== MATCHED V5 - V4, SAME DATA/SEED ==========')
    print(f[f.target_fpr==0.01].round(4).to_string(index=False))
    print('\nAll numbers descriptive. Compare significance files inside each run.')
    print('Normal and stress test splits are already examined; do not tune on these.')
    out=Path(args.v5).parent/'comparison_to_v4.csv'
    f.to_csv(out,index=False)
    print('Saved',out)


if __name__=='__main__':
    main()
