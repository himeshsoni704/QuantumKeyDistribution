"""Generate reproducible figures from numerical tables, no invented results."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results='results/fast_classic',out='figures'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(Path(results)/'summary.csv')
    d=df[(df.split=='test')&(df.target_fpr==.05)]
    winners=d[d.model.isin(['logistic','rf','svm'])].groupby(['protocol','feature_group'],as_index=False)['auroc_mean'].max()
    fig,ax=plt.subplots(figsize=(8.5,4.7))
    protocols=['bb84','bkm07','e91'];x=np.arange(3)
    for i,f in enumerate(['qber_only','all_measured']):
        values=[float(winners[(winners.protocol==p)&(winners.feature_group==f)].auroc_mean.iloc[0]) for p in protocols]
        ax.bar(x+(-.19 if i==0 else .19),values,width=.36,label=f.replace('_',' '))
    ax.set_xticks(x, ['BB84','BKM07','E91'])
    ax.set_ylim(0,1.02);ax.set_ylabel('Mean held-out AUROC (3 synthetic data seeds)')
    ax.axhline(.5,linestyle='--',linewidth=.8)
    ax.legend()
    fig.suptitle('Pilot diagnostic: protocol-specific measured counters vs QBER-focused features')
    fig.text(.07,.01,'Descriptive best-of-model pilot; tiny test cohorts; not comparable to historical QKD results.',fontsize=8)
    fig.tight_layout(rect=(0,.03,1,.96))
    fig.savefig(out/'pilot_feature_auroc.png',dpi=180)
    plt.close(fig)

    ref=Path(results).parent/'independent_reference'/'reference_summary.csv'
    if ref.exists():
        df=pd.read_csv(ref)
        fig,ax=plt.subplots(figsize=(8,4.5))
        d=df.copy();d['key']=d.protocol+' / '+d.observable
        ax.barh(d['key'],d.mean_absolute_error)
        ax.set_xlabel('Mean absolute deviation from analytical expectation')
        ax.set_title('Independent honest-only Monte Carlo numerical checks')
        fig.tight_layout();fig.savefig(out/'independent_reference_errors.png',dpi=180);plt.close(fig)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();main(a.results,a.out)
