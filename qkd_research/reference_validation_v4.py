"""Independent honest-channel Monte Carlo reference checks (synthetic).

This reference implementation does NOT import dataset_v4 or reuse its outcome
samplers. It independently simulates physical events from analytical models.
It is NOT a hardware dataset nor an independent security proof.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd


def one(seed,n=120_000):
    rng=np.random.default_rng(987650+seed)
    # BB84: independent photon-by-photon WCP sampling, not the dataset generator's
    # Poisson-yield summation. Nominal independent detector/background events.
    mu,eta,y0,ed=.5,.065,.0002,.028
    photons=rng.poisson(mu,n)
    detected_optical=rng.binomial(photons,eta)>0
    click_dark=rng.random(n)<y0
    click=detected_optical | click_dark
    errors=(rng.random(n)<ed)&detected_optical
    errors|=((~detected_optical)&click_dark&(rng.random(n)<.5))
    q_theory=1-(1-y0)*np.exp(-mu*eta)
    e_theory=(ed*(1-np.exp(-mu*eta))+.5*y0*np.exp(-mu*eta))/q_theory
    bb=dict(seed=seed,protocol='bb84',observable='signal_click_prob',
            measured=float(click.mean()),expected=float(q_theory),N=n)
    bb_err=dict(seed=seed,protocol='bb84',observable='signal_qber',
                measured=float(errors.sum()/max(1,click.sum())),expected=float(e_theory),N=int(click.sum()))
    # BKM07: independent forward and return binary errors on *the same* public
    # matched test rounds, retaining correlation of derived roundtrip statistic.
    pf,pr=.03,.04
    f=rng.random(n)<pf
    r=rng.random(n)<pr
    bkm=[dict(seed=seed,protocol='bkm07',observable=k,measured=float(x),expected=float(z),N=n)
         for k,x,z in [('forward_error',f.mean(),pf),('return_error',r.mean(),pr),
                       ('roundtrip_error',np.logical_xor(f,r).mean(),pf+pr-2*pf*pr)]]
    # E91: sample explicit 4-outcome probabilities from singlet correlator -V a.b,
    # not from the rho/A-projector code used by primary generator.
    v=.9
    correlations=(-v/np.sqrt(2),-v/np.sqrt(2),-v/np.sqrt(2),v/np.sqrt(2))
    measured=[]
    for k,c in enumerate(correlations):
        # Four settings are equally likely; zero local polarization.
        probs=np.array([(1+c),(1-c),(1-c),(1+c)])/4
        outcomes=rng.choice(4,size=n//4,p=probs)
        signs=np.array([1,-1,-1,1])
        measured.append(float(signs[outcomes].mean()))
    s=float(measured[0]+measured[1]+measured[2]-measured[3])
    e91=[dict(seed=seed,protocol='e91',observable='CHSH_signed',measured=s,
              expected=float(-2*np.sqrt(2)*v),N=n),
         dict(seed=seed,protocol='e91',observable='key_QBER',
              measured=float((rng.random(n)<(1-v)/2).mean()),
              expected=float((1-v)/2),N=n)]
    return [bb,bb_err,*bkm,*e91]


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--trials',type=int,default=120000)
    a=p.parse_args(argv)
    if a.trials<1000:raise ValueError('Expected at least 1000 trials')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame([r for seed in a.seeds for r in one(seed,a.trials)])
    table['absolute_difference']=(table['measured']-table['expected']).abs()
    table.to_csv(out/'independent_reference.csv',index=False)
    stats=table.groupby(['protocol','observable'],as_index=False).agg(
        seeds=('seed','nunique'),mean_absolute_error=('absolute_difference','mean'),
        max_absolute_error=('absolute_difference','max'))
    stats.to_csv(out/'reference_summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({
      'version':'independently implemented honest-event Monte Carlo v4',
      'trial_count_per_seed':a.trials,'seeds':a.seeds,'source':'synthetic; no public experimental data',
      'no_main_generator_import':True,'validation_scope':'analytic honest-channel moments only'
    },indent=2))
    print(stats.to_string(index=False))

if __name__=='__main__':main()
