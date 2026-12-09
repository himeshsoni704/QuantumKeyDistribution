"""Independent, versioned *synthetic* QKD count-observation generator.

Scientific scope: physically motivated measurement/count models, not an optical
security proof, device simulator or independently validated QKD implementation.
The historical data and labels are never touched. Oracle parameters are saved
in a separate restricted audit directory, excluded from all inference inputs.

Per-protocol arrays contain numerator, denominator and measurement availability
for fixed *emission opportunity* windows. All numbers seen by models are
observable counters or public settings. E91 retains raw four-outcome counts.
"""
from __future__ import annotations
import argparse
import hashlib
import shutil
import os
import json
from math import factorial, sqrt
from pathlib import Path
import numpy as np
import pandas as pd

DATA_VERSION = 'qkd-physics-v4.0-synthetic'
SIGMAS = ('signal', 'decoy', 'vacuum')
MUS = (0.5, 0.12, 0.0) # public, calibrated nominal intensities

PAULI_X = np.array([[0,1],[1,0]], dtype=np.complex128)
PAULI_Z = np.diag([1.,-1.]).astype(np.complex128)
PAULI_Y = np.array([[0,-1j],[1j,0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)
Z_BOB = np.kron(I2, PAULI_Z)
psi = np.array([0,1,-1,0],dtype=np.complex128)/sqrt(2)
SINGLET = np.outer(psi,psi.conj())
IDENTITY4 = np.eye(4,dtype=np.complex128)
AXES = (PAULI_Z,PAULI_X)
B_AXES = ((PAULI_Z+PAULI_X)/sqrt(2),(PAULI_Z-PAULI_X)/sqrt(2))
SETTINGS = ('a0b0','a0b1','a1b0','a1b1','key_zz')


def hashlib_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def werner(v):
    if not 0 <= v <= 1:raise ValueError('visibility outside [0,1]')
    return v*SINGLET+(1-v)*IDENTITY4/4


def e91_projectors():
    result=[]
    for a,b in [ (AXES[0],B_AXES[0]),(AXES[0],B_AXES[1]),
                (AXES[1],B_AXES[0]),(AXES[1],B_AXES[1]),(PAULI_Z,PAULI_Z) ]:
        result.append([np.kron((I2+i*a)/2,(I2+j*b)/2)
                       for i,j in [(1,1),(1,-1),(-1,1),(-1,-1)]])
    return np.asarray(result)

PROJECTORS=e91_projectors()


def born_prob(rho):
    """p(setting, ++,+-,-+,--) for a two-qubit density matrix."""
    if not np.allclose(rho,rho.conj().T,atol=1e-9) or not np.isclose(np.trace(rho),1):
        raise ValueError('invalid density matrix')
    if np.linalg.eigvalsh(rho).min() < -1e-9:raise ValueError('not PSD')
    p=np.real(np.einsum('ab,skba->sk',rho,PROJECTORS))
    if np.any(p < -1e-9):raise ValueError('negative Born probability')
    return np.maximum(p,0)/np.maximum(p,0).sum(axis=-1,keepdims=True)


def poisson_photon_yields(mu, eta, y0, suppress_single=0., booster=1.):
    """Restricted WCP single-photon blocking/multiphoton forwarding model.

    The source is phase-randomised coherent with Poisson n. Y_n is altered
    using a *restricted* attack family; not a general optimal PNS model.
    Eavesdropper-only photon number never becomes a classifier input.
    """
    p=np.exp(-mu)
    missed=0.
    for n in range(0,24):
        if n:
            p*=mu/n
        eta_n=1-(1-eta)**n
        if n==1:eta_n*=1-suppress_single
        if n>=2:eta_n=min(1.,eta_n*booster)
        missed+=p*(1-eta_n)
    return np.clip(1-(1-y0)*missed, 0, 1)


def pns_booster(eta,y0,mu=MUS[0]):
    target=1-(1-y0)*np.exp(-eta*mu)
    lo,hi=1.,1000.
    for _ in range(40):
        mid=(lo+hi)/2
        if poisson_photon_yields(mu,eta,y0,1.,mid)<target:lo=mid
        else:hi=mid
    return (lo+hi)/2


def record(name,num,den,store):
    if np.any(np.asarray(num)>np.asarray(den)):
        raise ValueError(f'invalid counts for {name}')
    if np.any(np.asarray(num)<0) or np.any(np.asarray(den)<0):
        raise ValueError('negative count')
    store[name]=(int(num),int(den))


def bb84_window(rng,base,attack,activity,opportunities):
    """One fixed emission-opportunity window, with public intensity choices."""
    attenuation=.21
    eta=(10**(-attenuation*base['distance']/10))*base['eta_detector']
    eta*=base['drift']
    y0=base['dark_yield'];e_d=base['misalignment']
    if attack in ('blocking','loss_manipulation'):
        eta*=max(.01,1-activity*(.7 if attack=='blocking' else .35))
    store={}
    booster=pns_booster(eta,y0) if attack=='pns' and activity else 1.
    emitted_by_intensity=rng.multinomial(opportunities,[.68,.22,.10])
    for name,mu,N in zip(SIGMAS,MUS,emitted_by_intensity):
        N=int(N)
        if attack=='pns' and activity:
            q0=poisson_photon_yields(mu,eta,y0)
            q1=poisson_photon_yields(mu,eta,y0,1.,booster)
            q=(1-activity)*q0+activity*q1
        else:
            q=1-(1-y0)*np.exp(-eta*mu)
        d=int(rng.binomial(N,q))
        optical=1-np.exp(-eta*mu)
        errgain=.5*y0+e_d*optical
        p_e=np.clip(errgain/max(q,1e-12),0,.5)
        if attack=='intercept_resend':p_e=p_e+activity*.25*(1-2*p_e)
        err=int(rng.binomial(d,np.clip(p_e,0,1)))
        record('n_'+name,N,N,store)
        record('det_'+name,d,N,store)
        record('err_'+name,err,d,store)
    return store


def bkm07_window(rng,base,attack,activity,opportunities):
    t=lambda distance:10**(-.21*distance/10)
    forward=t(base['distance'])*base['eta_forward']*base['drift']
    ret=t(base['distance'])*base['eta_return']*base['drift']
    bob=base['eta_bob']
    alice=base['eta_alice']
    dark=base['dark_yield']
    # Bob SIFT entails an intercept-detect + reprepare operation, not pure reflection.
    n_sift=int(rng.binomial(opportunities,.55))
    n_ctrl=opportunities-n_sift
    bob_d=int(rng.binomial(n_sift,np.clip(forward*bob+dark,0,1)))
    sift_d=int(rng.binomial(bob_d,np.clip(ret*alice+dark,0,1)))
    ctrl_d=int(rng.binomial(n_ctrl,np.clip(forward*ret*base['reflectivity']*alice+dark,0,1)))
    pf=base['pf'];pr=base['pr']
    if attack in ('forward_intercept','symmetric_intercept'):pf=pf+activity*.25*(1-2*pf)
    if attack in ('return_intercept','symmetric_intercept'):pr=pr+activity*.25*(1-2*pr)
    joint=rng.multinomial(sift_d,[(1-pf)*(1-pr),pf*(1-pr),(1-pf)*pr,pf*pr])
    # 00: no error, 10: forward error, 01: return error, 11: both errors.
    record('sift_test_n',sift_d,sift_d,store:={})
    record('sift_bob_det',bob_d,n_sift,store)
    record('sift_alice_det',sift_d,bob_d,store)
    record('ctrl_alice_det',ctrl_d,n_ctrl,store)
    for label,c in zip(('joint_00','joint_10','joint_01','joint_11'),joint):
        record(label,int(c),sift_d,store)
    record('sift_forward_err',int(joint[1]+joint[3]),sift_d,store)
    record('sift_return_err',int(joint[2]+joint[3]),sift_d,store)
    record('sift_key_err',int(joint[1]+joint[2]),sift_d,store)
    # CTRL is reflected, so x-basis dephasing is more pronounced under interception.
    qxor=pf+pr-2*pf*pr
    n_zctrl=int(rng.binomial(ctrl_d,.48));n_xctrl=ctrl_d-n_zctrl
    record('ctrl_z_err',int(rng.binomial(n_zctrl,qxor)),n_zctrl,store)
    xextra=.4*activity if attack != 'honest' else 0.
    px=min(.5, qxor+xextra*(1-2*qxor))
    record('ctrl_x_err',int(rng.binomial(n_xctrl,px)),n_xctrl,store)
    return store


def e91_window(rng,base,attack,activity,opportunities):
    rho=werner(base['visibility'])
    if attack=='extra_depolarisation':
        rho=(1-activity)*rho+activity*IDENTITY4/4
    elif attack=='phase_flip':
        rho=(1-activity)*rho+activity*(Z_BOB@rho@Z_BOB)
    elif attack=='entanglement_break':
        # Z dephasing of Bob is a CPTP channel (not a general attack representation).
        p0=np.kron(I2,(I2+PAULI_Z)/2);p1=np.kron(I2,(I2-PAULI_Z)/2)
        deph=p0@rho@p0+p1@rho@p1
        rho=(1-activity)*rho+activity*deph
    # Honest optical-analyser misalignment: a small calibrated Bob-side rotation.
    angle=3.0*base['misalignment']
    u=np.cos(angle/2)*I2-1j*np.sin(angle/2)*PAULI_Y
    unitary=np.kron(I2,u)
    rho=unitary@rho@unitary.conj().T
    outcomes=born_prob(rho)
    store={}
    emitted_by_setting=rng.multinomial(opportunities,[.2]*5)
    for j, setting in enumerate(SETTINGS):
        N=int(emitted_by_setting[j])
        # A and B singles and true coincidences from ONE detection table.
        # Two independent optical arms each traverse half the configured link.
        arm_loss=10**(-.21*(base['distance']/2)/10)
        pa=np.clip(base['det_a']*arm_loss*base['drift'],0,1)
        pb=np.clip(base['det_b']*arm_loss*base['drift'],0,1)
        detection=rng.multinomial(N,[pa*pb,pa*(1-pb),(1-pa)*pb,(1-pa)*(1-pb)])
        true_coinc=int(detection[0])
        a_singles=true_coinc+int(detection[1]);b_singles=true_coinc+int(detection[2])
        accidental=int(min(rng.poisson(base['accidental_rate']*N),
                           max(0,min(a_singles,b_singles)-true_coinc)))
        measured=rng.multinomial(true_coinc,outcomes[j])+rng.multinomial(accidental,[.25]*4)
        coincide=int(measured.sum())
        record('emitted_'+setting,N,N,store)
        record('singles_a_'+setting,a_singles,N,store)
        record('singles_b_'+setting,b_singles,N,store)
        record('coinc_'+setting,coincide,N,store)
        record('sideband_'+setting,int(rng.poisson(base['accidental_rate']*N)),N,store)
        for suffix,val in zip(('pp','pm','mp','mm'),measured):
            record('out_'+setting+'_'+suffix,int(val),coincide,store)
    return store


ATTACKS={'bb84':['intercept_resend','pns','blocking','loss_manipulation'],
         'bkm07':['forward_intercept','return_intercept','symmetric_intercept'],
         'e91':['phase_flip','entanglement_break','extra_depolarisation']}
GENERATORS={'bb84':bb84_window,'bkm07':bkm07_window,'e91':e91_window}


def choose_channel(protocol,rng,regime):
    harder=regime=='heldout_noise'
    if protocol=='bb84':distance=float(rng.uniform(15,70) if not harder else rng.uniform(70,105))
    elif protocol=='bkm07':distance=float(rng.uniform(0,15) if not harder else rng.uniform(15,30))
    else:distance=float(rng.uniform(0,20) if not harder else rng.uniform(20,50))
    return dict(
      distance=distance,
      eta_detector=float(rng.uniform(.1,.3)),
      drift=float(rng.uniform(.8,1.1) if not harder else rng.uniform(.55,.8)),
      dark_yield=float(rng.uniform(1e-6,5e-5) if not harder else rng.uniform(5e-5,3e-4)),
      misalignment=float(rng.uniform(.008,.025) if not harder else rng.uniform(.025,.06)),
      eta_forward=float(rng.uniform(.45,.75)),eta_return=float(rng.uniform(.45,.8)),
      eta_bob=float(rng.uniform(.45,.8)),eta_alice=float(rng.uniform(.55,.8)),
      reflectivity=float(rng.uniform(.8,.99)),pf=float(rng.uniform(.005,.025)),
      pr=float(rng.uniform(.005,.025)),
      visibility=float(rng.uniform(.91,.99) if not harder else rng.uniform(.74,.89)),
      det_a=float(rng.uniform(.56,.85)),det_b=float(rng.uniform(.55,.82)),
      accidental_rate=float(rng.uniform(1e-5,5e-4) if not harder else rng.uniform(.0005,.004)))


def _split_from_group(i,n):
    # Balanced by complete nuisance-matched PAIRS, not by window or individual run.
    f=i/n
    return ('train' if f<.55 else 'val' if f<.67 else 'cal_A' if f<.77
            else 'cal_B' if f<.85 else 'test' if f<.94 else 'stress')


def make_protocol(protocol, root, seed=0, pairs=120, windows=24, opportunities=700):
    if protocol not in ATTACKS:raise ValueError(protocol)
    if pairs<24 or windows<2 or opportunities<20:raise ValueError('pilot must have sufficient support')
    final=Path(root)/protocol
    if final.exists():
        previous=json.loads((final/'manifest.json').read_text())
        if any((previous['seed']!=seed,previous['pairs']!=pairs,
                previous['windows']!=windows,
                previous['emission_opportunities_per_setting_window']!=opportunities)):
            raise FileExistsError('Previously completed configuration differs: '+str(final))
        verify_protocol(final)
        return final
    out=final.with_name(final.name+'.tmp_gen')
    if out.exists():
        # This .tmp_gen directory is exclusively owned by THIS generator.
        # Preserve all complete sibling datasets, silently regenerate only
        # this incomplete work-in-progress directory.
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rng=np.random.default_rng(np.random.SeedSequence([20261209,seed,('bb84','bkm07','e91').index(protocol)]))
    rows=[];oracle=[]
    if protocol=='bb84':
        names=sorted([f'{kind}_{name}' for name in SIGMAS for kind in ('n','det','err')])
    elif protocol=='bkm07':
        names=sorted(['sift_test_n','sift_bob_det','sift_alice_det','ctrl_alice_det',
                      'joint_00','joint_10','joint_01','joint_11',
                      'sift_forward_err','sift_return_err','sift_key_err',
                      'ctrl_z_err','ctrl_x_err'])
    else:
        names=sorted([f'{kind}_{setting}' for setting in SETTINGS
                      for kind in ('emitted','singles_a','singles_b','coinc','sideband')] +
                     [f'out_{setting}_{outcome}' for setting in SETTINGS
                      for outcome in ('pp','pm','mp','mm')])
    n=2*pairs
    indices={name:i for i,name in enumerate(names)}
    num=np.zeros((n,windows,len(names)),dtype=np.int32)
    den=np.zeros_like(num)
    for pair in range(pairs):
        split=_split_from_group(pair,pairs)
        if split=='stress':regime='heldout_noise'
        else:regime='ordinary'
        base=choose_channel(protocol,rng,regime)
        attack=ATTACKS[protocol][pair%len(ATTACKS[protocol])]
        strength=float(rng.uniform(.05,.65))
        duty=float(rng.choice([.08,.2,.5,1.]))
        start=int(rng.integers(0,windows-max(1,round(duty*windows))+1))
        length=max(1,round(duty*windows))
        for label,name in [(0,'honest'),(1,attack)]:
            i=2*pair+label
            for t in range(windows):
                # Baseline drift is stochastic, with seed shared by neither label's shot draws.
                local=dict(base)
                local['drift']=float(np.clip(base['drift']*(1+.03*np.sin(t/5)),.1,1.2))
                active=strength if (label==1 and start<=t<start+length) else 0.
                observed=GENERATORS[protocol](rng,local,name,active,opportunities)
                for key,(nval,dval) in observed.items():
                    j=indices[key]
                    num[i,t,j]=nval;den[i,t,j]=dval
            rows.append(dict(protocol=protocol,seed=seed,group_id=f'{seed}:{pair}:{label}',
                        pair_id=f'{seed}:{pair}',label=int(label),attack_family=name,
                        split=split,noise_regime=regime))
            oracle.append(dict(group_id=f'{seed}:{pair}:{label}',channel=base,
                      attack_strength=strength if label else 0.,attack_start=start,
                      attack_length=length,attack_family=name))
    assert np.all(num<=den) and np.all(num>=0)
    # Integer window boundaries are public emission-opportunity indices, not Eve times.
    window_starts=np.broadcast_to(np.arange(windows,dtype=np.int32)*opportunities,(n,windows)).copy()
    np.savez_compressed(out/'observations.npz',numerators=num,denominators=den,window_start=window_starts)
    (out/'feature_names.json').write_text(json.dumps(names,indent=2))
    pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
    private=out/'PRIVATE_ORACLE_NOT_INPUT'
    private.mkdir()
    with (private/'metadata.jsonl').open('w') as f:
        for r in oracle:f.write(json.dumps(r)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(
      version=DATA_VERSION,protocol=protocol,seed=seed,pairs=pairs,sessions=n,
      windows=windows,emission_opportunities_per_setting_window=opportunities,
      public_settings={'mu':MUS,'e91_settings':SETTINGS},
      representations='observed numerators and denominators, no oracle in model input',
      warning='Synthetic physics-inspired generator: NOT experimental QKD or security proof',
      sha256={x:hashlib_file(out/x) for x in ('observations.npz','feature_names.json','runs.csv')}
    ),indent=2))
    os.replace(out,final) # all files complete before publishing this cohort
    return final


def verify_protocol(path):
    path=Path(path)
    manifest=json.loads((path/'manifest.json').read_text())
    for f,h in manifest['sha256'].items():
        if hashlib_file(path/f)!=h:raise ValueError('checksum mismatch: '+f)
    with np.load(path/'observations.npz',allow_pickle=False) as z:
        n=z['numerators'];d=z['denominators']
    names=json.loads((path/'feature_names.json').read_text())
    rows=pd.read_csv(path/'runs.csv')
    if not np.all((n>=0)&(n<=d)) or n.shape!=d.shape or len(names)!=n.shape[-1]:raise ValueError('Invalid count tensor')
    if not len(rows)==len(n):raise ValueError('Incorrect run labels')
    if rows.groupby('pair_id').split.nunique().max()>1:raise ValueError('Pair leakage across splits')
    if manifest['protocol']=='e91':
        for setting in SETTINGS:
            ids=[names.index('out_'+setting+'_'+k) for k in ('pp','pm','mp','mm')]
            target=names.index('coinc_'+setting)
            if not np.array_equal(n[:,:,ids].sum(-1),n[:,:,target]):raise ValueError('Invalid E91 outcome counts')
            if not np.array_equal(d[:,:,ids],np.repeat(n[:,:,target,None],4,axis=2)):
                raise ValueError('E91 counts denominators wrong')
    if manifest['protocol']=='bkm07':
        indices=[names.index('joint_'+k) for k in ('00','10','01','11')]
        target=names.index('sift_test_n')
        if not np.array_equal(n[:,:,indices].sum(-1),n[:,:,target]):raise ValueError('Invalid correlated BKM07 joint outcomes')
    return {'protocol':manifest['protocol'],'runs':len(rows),'windows':n.shape[1],
            'features':n.shape[2],'splits':rows.split.value_counts().to_dict(),
            'oracle_separation':not any(x in names for x in ('visibility','distance','attack_strength','eta_detector'))}


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--pairs',type=int,default=120)
    p.add_argument('--windows',type=int,default=24);p.add_argument('--opportunities',type=int,default=700)
    p.add_argument('--seeds',type=int,nargs='+',default=[0]);p.add_argument('--verify-only',action='store_true')
    args=p.parse_args(argv)
    for s in args.seeds:
        target=Path(args.out)/('seed%02d'%s)
        for protocol in ATTACKS:
            path=target/protocol
            if not args.verify_only:
                make_protocol(protocol,target,s,args.pairs,args.windows,args.opportunities)
            print(json.dumps(verify_protocol(path)),flush=True)

if __name__=='__main__':main()
