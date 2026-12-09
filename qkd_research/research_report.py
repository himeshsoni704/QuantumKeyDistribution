"""Read-only research-results consolidation across completed stages.

No fitting, no dataset generation, no changes to historical result roots.
Does not select models for deployment based on held-out test scores.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np


def completed_matrix_stages(matrix):
    records=[]
    for f in sorted((matrix/'stages').glob('*/results.csv')):
        stage=f.parent
        marker=stage/'completion.json'
        # Architectures/recalibration use completion.json; baseline stages use CSV.
        if marker.exists():
            try:
                if not json.loads(marker.read_text()).get('completed',False):continue
            except (json.JSONDecodeError, OSError):continue
        data=pd.read_csv(f)
        if not len(data):continue
        data['stage']=stage.name
        data['phase']=('individual' if stage.name.startswith('individual_') else
                       'pairwise' if stage.name.startswith('pairwise_') else
                       'threeway' if stage.name.startswith('threeway_') else 'unknown')
        if 'model' not in data:data['model']='unknown'
        if 'source' not in data:data['source']=pd.NA
        if 'target' not in data:data['target']=pd.NA
        records.append(data)
    return pd.concat(records,ignore_index=True) if records else pd.DataFrame()


def summarize(df):
    if df.empty:return pd.DataFrame()
    # Original recorded metrics may not have all optional columns.
    need={'stage','phase','model','schema','target','seed','regime'}
    if not need.issubset(df.columns):
        raise ValueError(f'Missing expected original result fields: {need-set(df.columns)}')
    if 'split' in df:df=df[df['split']=='test'].copy()
    if df.empty:return pd.DataFrame()
    if 'representation' not in df:df['representation']='N/A'
    if 'normalization' not in df:df['normalization']='N/A'
    if 'source' not in df:df['source']='N/A'
    for key in ('representation','normalization','source'):
        df[key]=df[key].fillna('N/A').astype(str)
    grouping=['stage','phase','regime','schema','source','target','model','representation','normalization']
    nums=[x for x in ('macro_f1','auroc','accuracy','attack_recall','honest_false_alarm_rate') if x in df]
    agg={m:(m,'mean') for m in nums};agg['seeds']=('seed','nunique');agg['evaluations']=('seed','size')
    return df.groupby(grouping,dropna=False).agg(**agg).reset_index()


def parse_extension(physics):
    tables={}
    for rel in ('diagnostics/bb84/baseline_metrics.csv',
                'diagnostics/bkm07/baseline_metrics.csv',
                'diagnostics/e91/baseline_metrics.csv',
                'diagnostics/bb84/observability.csv',
                'diagnostics/bkm07/observability.csv',
                'diagnostics/e91/observability.csv',
                'pooling/results.csv','predictive/results.csv',
                'multibranch_pilot/results.csv','multibranch_complete/results.csv',
                'multibranch_native/results.csv'):
        path=physics/rel
        if path.exists():
            try: tables[rel]=pd.read_csv(path)
            except (pd.errors.EmptyDataError,ValueError):continue
    return tables


def write_summary(out,matrix,physics,chart=False):
    out.mkdir(parents=True,exist_ok=True)
    original=completed_matrix_stages(matrix)
    summary=summarize(original)
    if not original.empty:
        original.to_csv(out/'original_completed_evaluations.csv',index=False)
        summary.to_csv(out/'original_grouped_means.csv',index=False)
    tables=parse_extension(physics)
    diagnostics=[]
    for path,frame in tables.items():
        diagnostics.append({'path':path,'rows':len(frame)})
    status={
      'original_completed_result_stages':int(original.stage.nunique()) if not original.empty else 0,
      'original_evaluation_rows':int(len(original)),
      'extension_result_tables':diagnostics,
      'limitations':[ 'Only present CSVs were analyzed.',
          'Five model seeds on the same held-out sessions are not five independent datasets.',
          'Best-test rankings are descriptive; tune and preregister selection with validation.',
          'Observed zero false alarms is not proof of zero deployment false alarms.',
          'No publication-grade physical security certification is implied.'],
    }
    (out/'report_manifest.json').write_text(json.dumps(status,indent=2))
    lines=['# QKD completed-stage snapshot','',
           'Generated from extant result CSVs. No experiment was launched by this report.','',
           f"- Original completed result stages: **{status['original_completed_result_stages']}**", 
           f"- Original evaluation rows: **{status['original_evaluation_rows']}**", '',
           '## Per-protocol descriptive winners',
           '', 'Test-set rankings are descriptive and **not** a prospective architecture-selection claim.','']
    if not summary.empty:
        frame=summary[(summary['regime']=='within') & (summary['seeds']>=1)].copy()
        if len(frame) and 'macro_f1' in frame:
            top=(frame.sort_values('macro_f1',ascending=False)
                 .groupby('target',group_keys=False).head(4))
            columns=['target','model','schema','stage','seeds','macro_f1']
            for key in ('auroc','attack_recall','honest_false_alarm_rate'):
                if key in top.columns:columns.append(key)
            lines.append(top[columns].to_markdown(index=False,floatfmt='.4f'))
        else:lines.append('No within-protocol rows available yet.')
    else:lines.append('No completed original result stages were found.')
    lines+=['','## Extension tables', '']
    if diagnostics:
        for row in diagnostics:lines.append(f"- `{row['path']}`: {row['rows']} rows")
    else:lines.append('No extension result tables found yet.')
    lines+=['','## Evidence limits','']
    lines+=['- '+x for x in status['limitations']]
    (out/'RESULTS_SNAPSHOT.md').write_text('\n'.join(lines)+'\n')
    if chart and not summary.empty:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        use=summary[(summary.regime=='within')&(summary.seeds>=1)]
        if 'macro_f1' in use and len(use):
            best=use.groupby('target')['macro_f1'].max().sort_index()
            fig,ax=plt.subplots(figsize=(6,4))
            ax.bar(best.index,best.values)
            ax.set(ylim=(0,1),ylabel='Best descriptive mean macro-F1',
                   title='Within-protocol observed winners (different models)')
            fig.tight_layout()
            fig.savefig(out/'within_protocol_snapshot.png',dpi=170)
            plt.close(fig)
    print(json.dumps(status,indent=2))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',default='out_qkd_exhaustive_full')
    p.add_argument('--physics',default='out_qkd_physics_v2')
    p.add_argument('--out',default='out_qkd_physics_v2/report')
    p.add_argument('--chart',action='store_true')
    a=p.parse_args(argv)
    out=Path(a.out).resolve();mat=Path(a.matrix).resolve();phy=Path(a.physics).resolve()
    if out==mat or out in mat.parents or out==phy or out in (phy/'diagnostics').parents:
        raise ValueError('Report output must not overwrite source roots')
    write_summary(out,mat,phy,a.chart)

if __name__=='__main__':main()
