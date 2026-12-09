"""Analytical identifiability references, NOT a substitute for measured QKD data.

Examples model independent binomial comparison counts under specified p0/p1.
A simulator may violate independent-trial assumptions (drift, bursts, clustering).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import math
import numpy as np
from scipy.stats import binom


def poiss(n,mu):
    if n<0 or mu<0:raise ValueError('nonnegative photon count/intensity required')
    return math.exp(-mu+n*math.log(mu)-math.lgamma(n+1)) if mu>0 else float(n==0)


def optical_transmission(distance_km,attenuation_db_km=.21):
    if distance_km<0 or attenuation_db_km<0:raise ValueError('nonnegative link parameters')
    return 10**(-attenuation_db_km*distance_km/10)


def werner_qber(visibility):
    if not 0<=visibility<=1:raise ValueError('Visibility must be in [0,1]')
    return .5*(1-visibility)


def werner_chsh(visibility):
    return 2*math.sqrt(2)*(1-2*werner_qber(visibility))


def depolarized_visibility(visibility,fraction):
    if not 0<=visibility<=1 or not 0<=fraction<=1:raise ValueError('probabilities only')
    return visibility*(1-fraction)


def qber_intercept_resend(fraction,honest_qber=0):
    """Simplified conventional BB84 random-basis IR; symmetric BSC composition.

    Assumes independent bit-flip noise, fraction f of transmitted sifted
    states attacked, and no detector-efficiency or basis-dependent side effects.
    """
    if not 0<=fraction<=1 or not 0<=honest_qber<=.5:raise ValueError('Invalid probability')
    q=fraction/4
    return honest_qber+q*(1-2*honest_qber)


def bernoulli_kl(p,q):
    if not 0<=p<=1 or not 0<=q<=1:raise ValueError('Probabilities outside [0,1]')
    if p==q:return 0.0
    if q==0 and p>0 or q==1 and p<1:return math.inf
    a=p*math.log(p/q) if p>0 else 0.0
    b=(1-p)*math.log((1-p)/(1-q)) if p<1 else 0.0
    return a+b


def best_nonrandomized_binomial_alarm(n,p_honest,p_attack,fpr=.01):
    """Optimal *one-sided* count alarm at or below target FAR.

    Direction selected from the prespecified p_attack vs p_honest hypothesis,
    not from held-out samples. Returns exact binomial power under i.i.d. bits.
    If equal distributions, a deterministic strict threshold may alarm never.
    """
    if n<1 or int(n)!=n or not 0<=p_honest<=1 or not 0<=p_attack<=1 or not 0<fpr<1:
        raise ValueError('Invalid binomial experiment')
    n=int(n)
    if p_attack>=p_honest:
        # Alarm for count >= k; if no feasible nonempty tail, k=n+1.
        k=next((i for i in range(n+1) if binom.sf(i-1,n,p_honest)<=fpr),n+1)
        false_alarm=float(binom.sf(k-1,n,p_honest))
        detection=float(binom.sf(k-1,n,p_attack))
        direction='upper'
    else:
        # Alarm for count <= k; if no feasible tail, k=-1.
        k=next((i for i in range(n-1,-1,-1) if binom.cdf(i,n,p_honest)<=fpr),-1)
        false_alarm=float(binom.cdf(k,n,p_honest)) if k>=0 else 0.0
        detection=float(binom.cdf(k,n,p_attack)) if k>=0 else 0.0
        direction='lower'
    return dict(count_comparisons=n,honest_qber=p_honest,attack_qber=p_attack,
                fpr_target=fpr,threshold_count=k,direction=direction,
                actual_false_alarm=false_alarm,attack_recall=detection,
                kl_per_comparison=bernoulli_kl(p_attack,p_honest),
                information_bound_tv=min(1.,math.sqrt(n*bernoulli_kl(p_attack,p_honest)/2))
                                     if math.isfinite(bernoulli_kl(p_attack,p_honest)) else 1.)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='out_qkd_physics_v2/theoretical')
    p.add_argument('--samples',type=int,default=2000)
    p.add_argument('--honest-qber',type=float,default=.035)
    p.add_argument('--attack-qber',type=float,default=.04)
    args=p.parse_args(argv)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    comparison={str(fpr):best_nonrandomized_binomial_alarm(args.samples,
                   args.honest_qber,args.attack_qber,fpr) for fpr in (.01,.05)}
    comparison['caveat']='Ideal independent comparison counts. Not measured QKD performance; does not identify source of bit errors.'
    (out/'binomial_power_example.json').write_text(json.dumps(comparison,indent=2))
    print(json.dumps(comparison,indent=2))

if __name__=='__main__':main()
