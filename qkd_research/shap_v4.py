"""Validation-set SHAP diagnostics for physical-count features (synthetic).

On small data, individual feature ranking is exploratory and collinearity
can make attribution unstable. This is NOT a causal physics explanation.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from .pilot_v4 import summaries
from .dataset_v4 import ATTACKS


def run(dataset,out,seed):
    import shap
    output=[]
    for protocol in ATTACKS:
        directory=Path(dataset)/f'seed{seed:02d}'/protocol
        rows=pd.read_csv(directory/'runs.csv')
        names=json.loads((directory/'feature_names.json').read_text())
        with np.load(directory/'observations.npz') as a:
            x,fields=summaries(a['numerators'],a['denominators'],names,protocol,'all_measured')
        train=rows.split.to_numpy()=='train';val=rows.split.to_numpy()=='val'
        y=rows.label.to_numpy()
        model=RandomForestClassifier(n_estimators=45,max_depth=5,min_samples_leaf=3,
                                     random_state=seed,n_jobs=1)
        model.fit(x[train],y[train]);
        values=shap.TreeExplainer(model).shap_values(x[val])
        if isinstance(values,list):values=values[-1]
        values=np.asarray(values)
        if values.ndim==3:values=values[:,:,1]
        means=np.abs(values).mean(0)
        for j in np.argsort(-means)[:20]:
            output.append(dict(protocol=protocol,seed=seed,feature=fields[j],
                               mean_abs_shap=float(means[j]),validation_sessions=int(val.sum()),
                               warning='Exploratory synthetic small-sample attribution, not causal evidence'))
        print('SHAP',protocol,'top feature:',fields[np.argmax(means)],flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(output).to_csv(out/'shap_validation.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True)
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();run(a.data,a.out,a.seed)
if __name__=='__main__':main()
