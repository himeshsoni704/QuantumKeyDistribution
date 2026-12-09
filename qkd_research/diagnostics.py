"""Read-only, split-aware QKD feature observability and classical baseline audit.

Uses the original qkd_transfer feature extractors. This is *not* a simulator
correction, a hardware validation, or a substitute for the full model matrix.

Usage:
 python -m qkd_research.diagnostics --data-root out_full_new --out out_qkd_physics_v1/diagnostics
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix
from scipy.stats import ks_2samp
from qkd_transfer.data import load_runs, sha256
from qkd_transfer.features import features, summaries, summary_names, Preprocessor

PROTOCOLS = ('bb84', 'bkm07', 'e91')
SCHEMAS = ('common', 'specific', 'full')


def safe_float(value):
    if value is None or not np.isfinite(value): return None
    return float(value)


def honest_cutoff(scores, fpr):
    """Conservative order-statistic cutoff; alarm iff score > cutoff.

    A finite calibration set does not guarantee the nominal future FPR.
    """
    a = np.asarray(scores, dtype=float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Nonempty finite honest calibration scores required')
    if not 0 < fpr < 1:
        raise ValueError('FPR target must be strictly between 0 and 1')
    a = np.sort(a)
    # Split-conformal rank cutoff under exchangeability: finite-sample
    # marginal control when the calibration scores are i.i.d. honest scores.
    k = int(np.ceil((len(a) + 1) * (1 - fpr)))
    if k > len(a):
        return float('inf')  # insufficient calibration support for this alpha
    return float(a[max(0, k - 1)])


def stats_at_threshold(y, scores, threshold):
    y = np.asarray(y).astype(int)
    s = np.asarray(scores).astype(float)
    pred = (s > threshold).astype(int)
    mask_h, mask_a = y==0, y==1
    return dict(n=int(len(y)), honest=int(mask_h.sum()), attacked=int(mask_a.sum()),
                macro_f1=safe_float(f1_score(y, pred, labels=[0,1],average='macro',zero_division=0)),
                accuracy=float(np.mean(pred==y)),
                attack_recall=safe_float(pred[mask_a].mean()) if mask_a.any() else None,
                honest_false_alarm_rate=safe_float(pred[mask_h].mean()) if mask_h.any() else None,
                auroc=safe_float(roc_auc_score(y,s)) if mask_h.any() and mask_a.any() else None,
                average_precision=safe_float(average_precision_score(y,s)) if mask_a.any() else None,
                tn=int(((pred==0)&mask_h).sum()), fp=int(((pred==1)&mask_h).sum()),
                fn=int(((pred==0)&mask_a).sum()), tp=int(((pred==1)&mask_a).sum()))


def safe_model(name, seed):
    return {
        'logistic':lambda:LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed),
        'decision_tree':lambda:DecisionTreeClassifier(max_depth=8,min_samples_leaf=3,
                              class_weight='balanced',random_state=seed),
        'rf':lambda:RandomForestClassifier(n_estimators=200,min_samples_leaf=3,
                             class_weight='balanced',random_state=seed,n_jobs=2),
        'boosting':lambda:HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,
                             random_state=seed),
        'svm':lambda:SVC(C=1.0,gamma='scale',kernel='rbf',probability=True,
                             class_weight='balanced',random_state=seed),
        'isolation_forest':lambda:IsolationForest(n_estimators=200,contamination='auto',random_state=seed,n_jobs=2),
    }[name]()


def model_scores(name, model, X):
    if name == 'isolation_forest':
        return -model.score_samples(X)
    return model.predict_proba(X)[:,1]


def read_classes(data):
    # Do not invent attack names; datasets may encode labels differently.
    return sorted(int(x) for x in np.unique(data.labels) if x!=0)


def feature_coverage(data, schema):
    x,m,names = features(data,schema)
    return x,m,names


def descriptive_observability(data, schema, x, m, names):
    """Raw feature mean, per-attack one-dimensional discrimination on held-out test.

    Descriptive only: no model or feature is selected using these test AUROCs.
    """
    test = data.splits['test']
    labels = data.labels[test]
    honest = labels==0
    rows=[]
    values = np.divide(np.where(m[test],x[test],0).sum(axis=1),
                       m[test].sum(axis=1).clip(1))
    for j,name in enumerate(names):
        for attack in read_classes(data):
            attacked=labels==attack
            if not honest.any() or not attacked.any(): continue
            a,b = values[honest,j], values[attacked,j]
            score=np.r_[a,b]
            target=np.r_[np.zeros(len(a)),np.ones(len(b))]
            try: auc=roc_auc_score(target,score)
            except ValueError: auc=np.nan
            d=(np.mean(b)-np.mean(a))/max(np.std(score,ddof=0),1e-8)
            rows.append(dict(protocol=data.protocol,schema=schema,feature=name,
                attack_label=int(attack),honest_n=int(len(a)),attack_n=int(len(b)),
                honest_mean=float(np.mean(a)),attack_mean=float(np.mean(b)),
                standardized_difference=float(d),ks_statistic=float(ks_2samp(a,b).statistic),
                auc_forward=safe_float(auc),auc_best_direction=safe_float(max(auc,1-auc)),
                valid_test_fraction=float(m[test,:,j].mean())))
    return rows


def binomial_residuals(data, schema):
    """Unconditional honest-train binomial deviance proxy, NOT an oracle channel model.

    Only channels satisfying 0<=numerator<=denominator in observed arrays are
    eligible. Original transformed features do not always retain raw count meaning;
    therefore this proxy operates directly on raw `num` and `den` arrays and keeps
    the original name to prevent unjustified physical interpretation.
    """
    train=data.splits['train']
    honest=train[data.binary[train]==0]
    if not len(honest): return []
    test=data.splits['test']
    y=data.binary[test]
    classes=data.labels[test]
    results=[]
    for j,name in enumerate(data.names):
        numerator=data.num[:,:,j].astype('float64')
        support=data.den[:,:,j].astype('float64')
        if (numerator < 0).any() or (numerator>support+1e-8).any(): continue
        valid=support>0
        if not valid[honest].any() or not valid[test].any(): continue
        p=(numerator[honest].sum()+.5)/(support[honest].sum()+1.0)
        if not (1e-10 < p < 1-1e-10): continue
        t=support[test]
        k=numerator[test]
        q=np.divide(k,t,out=np.zeros_like(k),where=t>0)
        eps=1e-12
        # Generalised likelihood-ratio deviance for binomial count channels.
        inner=q*np.log(np.maximum(q,eps)/p)+(1-q)*np.log(np.maximum(1-q,eps)/(1-p))
        dev=2*t*inner
        score=np.divide(np.where(t>0,dev,0).sum(axis=1),(t>0).sum(axis=1).clip(1))
        for attack in read_classes(data):
            chosen=(classes==0)|(classes==attack)
            if (classes[chosen]==0).sum()==0 or (classes[chosen]==attack).sum()==0:continue
            a=roc_auc_score((classes[chosen]!=0).astype(int), score[chosen])
            results.append(dict(protocol=data.protocol,schema=schema,feature=name,
                   attack_label=int(attack),honest_rate_estimate=float(p),
                   count_deviance_auroc=float(a),valid_fraction=float(valid[test].mean()),
                   note='Unconditional honest reference; not channel-conditioned or oracle'))
    return results


def run_protocol(data, output, schemas, seed, n_repeats=3, shap=False):
    output.mkdir(parents=True,exist_ok=True)
    all_metrics,all_observability,all_permutation,all_counts,all_shap=[],[],[],[],[]
    for schema in schemas:
        x,m,names=feature_coverage(data,schema)
        all_observability.extend(descriptive_observability(data,schema,x,m,names))
        if schema == schemas[0]:
            all_counts.extend(binomial_residuals(data,"raw_counts"))
        train,val,cal,test=(data.splits[k] for k in ('train','val','cal_B','test'))
        # Fit normalizer on TRAIN ONLY; different schemas use original existing features.
        norm=Preprocessor.fit(x[train],m[train],data.groups[train],names)
        xx=norm.transform(x,m)
        X=summaries(xx,m)
        Y=data.binary
        if len(np.unique(Y[train]))<2:
            raise ValueError('Both classes needed in training set')
        hcal=cal[Y[cal]==0]
        if len(hcal)<10:
            raise ValueError('Too few independent honest cal_B runs for alarm control')
        for modelname in ('logistic','decision_tree','rf','boosting','svm','isolation_forest','xgboost'):
            if modelname=='xgboost':
                try:
                    from xgboost import XGBClassifier
                except ImportError:
                    warnings.warn('xgboost unavailable; recording unsupported model instead of inventing results')
                    (output/'xgboost_unavailable.json').write_text(json.dumps(
                        {'model':'xgboost','status':'unavailable','reason':'Optional xgboost dependency missing'}))
                    continue
                model=XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.03,
                    subsample=.8,random_state=seed,n_jobs=2,eval_metric='logloss')
            else:
                model=safe_model(modelname,seed)
            if modelname=='isolation_forest':
                model.fit(X[train[Y[train]==0]])
            else:
                model.fit(X[train],Y[train])
            test_scores=model_scores(modelname,model,X[test])
            cal_scores=model_scores(modelname,model,X[hcal])
            for alpha in (.01,.05):
                threshold=honest_cutoff(cal_scores,alpha)
                summary=stats_at_threshold(Y[test],test_scores,threshold)
                all_metrics.append(dict(protocol=data.protocol,schema=schema,model=modelname,
                    seed=seed,fpr_target=alpha,threshold=safe_float(threshold),
                    calibration_honest_n=int(len(hcal)),
                    calibration_nontrivial=bool(np.isfinite(threshold)),**summary))
                for attack in read_classes(data):
                    selected=(data.labels[test]==0)|(data.labels[test]==attack)
                    if selected.any():
                        sub=stats_at_threshold(Y[test][selected],test_scores[selected],threshold)
                        all_metrics.append(dict(protocol=data.protocol,schema=schema,model=modelname,
                            seed=seed,fpr_target=alpha,threshold=safe_float(threshold),attack_label=attack,
                            calibration_honest_n=int(len(hcal)),
                            calibration_nontrivial=bool(np.isfinite(threshold)),**sub))
            # Permutation is validation-only; test is never used for feature selection.
            if modelname in ('logistic','decision_tree','rf','boosting','svm','xgboost') and len(np.unique(Y[val]))==2:
                pi=permutation_importance(model,X[val],Y[val],scoring='roc_auc',
                       n_repeats=n_repeats,random_state=seed,n_jobs=1)
                for j,n in enumerate(summary_names(names)):
                    all_permutation.append(dict(protocol=data.protocol,schema=schema,model=modelname,
                        feature=n,validation_auc_drop=float(pi.importances_mean[j]),
                        permutation_std=float(pi.importances_std[j])))
            if shap and modelname=='rf':
                try:
                    import shap as shaplib
                    # Controlled validation-only exploratory attribution; no test selection.
                    subset=X[val][:min(24,len(val))]
                    explainer=shaplib.TreeExplainer(model)
                    result=explainer.shap_values(subset)
                    z=np.asarray(result)
                    z=z[1] if isinstance(result,list) else (z[:,:,1] if z.ndim==3 else z)
                    imp=np.abs(z).mean(axis=0)
                    for j,n in enumerate(summary_names(names)):
                        all_shap.append(dict(protocol=data.protocol,schema=schema,model='rf',
                            feature=n,mean_abs_shap=float(imp[j]),validation_runs=int(len(subset))))
                except Exception as error:
                    warnings.warn('SHAP skipped: '+str(error),stacklevel=1)
    tables={'baseline_metrics':all_metrics,'observability':all_observability,
            'permutation_validation':all_permutation,'count_deviance_proxy':all_counts,
            'shap_importance':all_shap}
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)
    if all_shap:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        df=pd.DataFrame(all_shap)
        for schema,part in df.groupby('schema'):
            top=part.sort_values('mean_abs_shap',ascending=False).head(15).iloc[::-1]
            fig,ax=plt.subplots(figsize=(8,5))
            ax.barh(top['feature'],top['mean_abs_shap'])
            ax.set(xlabel='Mean absolute SHAP value (validation)',
                   title=f'{data.protocol.upper()} / {schema}: RF validation importance')
            fig.tight_layout()
            fig.savefig(output/f'shap_{schema}.png',dpi=170)
            plt.close(fig)
    return {name:len(rows) for name,rows in tables.items()}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--schemas',nargs='+',choices=SCHEMAS,default=SCHEMAS)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--shap',action='store_true',help='Optional small validation-only RF SHAP analysis')
    args=p.parse_args(argv)
    root=Path(args.out).resolve()
    source=Path(args.data_root).resolve()
    if root==source or root in source.parents or source in root.parents:
        raise SystemExit('Output must not be nested in source or vice versa')
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'manifest.json'
    settings=dict(data_root=str(source),schemas=args.schemas,seed=args.seed,
        source_hashes={p:sha256(source/p/'arrays.npz') for p in PROTOCOLS})
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise SystemExit('Existing output config/data differ; use another output root')
    else:
        manifest.write_text(json.dumps(settings,indent=2))
    report={}
    for protocol in PROTOCOLS:
        folder=root/protocol
        completed=folder/'completion.json'
        if completed.exists():
            report[protocol]=json.loads(completed.read_text());continue
        data=load_runs(source,protocol)
        result=run_protocol(data,folder,args.schemas,args.seed,shap=args.shap)
        result.update(done=True,attack_labels=read_classes(data),
            note='Synthetic saved-data diagnostics only; no simulator corrections or oracle measurements')
        completed.write_text(json.dumps(result,indent=2))
        report[protocol]=result
        print(protocol,'DONE',result,flush=True)
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    print('Completed observability and classical diagnostics. All data were read-only.')

if __name__=='__main__':
    main()
