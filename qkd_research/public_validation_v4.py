"""Reproduce external *honest* QKD QBER/SKR characterization from Zenodo.

The published CSV is an experimental network characterization cohort, not an
attack-labelled benchmark. It should not be treated as BB84/BKM07/E91 Eve labels.
Never fabricate photon denominators from its aggregate QBER/SKR observations.
"""
from pathlib import Path
import argparse
import hashlib
import json
from urllib.request import urlopen
import pandas as pd
import numpy as np

SOURCE='https://zenodo.org/records/21792844/files/baseline_no_signal_50km_added_fibre_full_sweep.csv?download=1'
MD5='e171850d7b319e3361a345ac6008e99a'

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--local-file',default=None,help='Manually downloaded published CSV; does not require internet')
    a=p.parse_args(argv)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    dst=out/'published_50km_0noise.csv'
    if a.local_file:dst.write_bytes(Path(a.local_file).read_bytes())
    else:
        with urlopen(SOURCE,timeout=30) as connection:dst.write_bytes(connection.read())
    md5=hashlib.md5(dst.read_bytes()).hexdigest()
    if md5!=MD5:raise ValueError('Zenodo published file checksum does not match: '+md5)
    df=pd.read_csv(dst)
    required={'Noise_dBm','Sweep_km','VOA_dB','QBER','SecureKeyRate_bps'}
    if set(df.columns)!=required:raise ValueError('Unexpected published CSV columns')
    df['QBER']=pd.to_numeric(df.QBER,errors='raise')
    df['VOA_dB']=pd.to_numeric(df.VOA_dB,errors='raise')
    if not np.all(df.QBER.between(0,.5)):raise ValueError('Observed QBER outside range')
    if not np.all(df.SecureKeyRate_bps>=0):raise ValueError('Negative secure key rate')
    result=df.groupby(['Sweep_km','VOA_dB'],as_index=False).agg(
        samples=('QBER','size'),qber_mean=('QBER','mean'),qber_std=('QBER','std'),
        skr_median=('SecureKeyRate_bps','median'))
    result.to_csv(out/'public_qber_skr_summary.csv',index=False)
    (out/'public_data_manifest.json').write_text(json.dumps({
        'type':'REAL EXPERIMENTAL QKD NETWORK CHARACTERISATION',
        'source':SOURCE,'doi':'10.5281/zenodo.21792844',
        'md5':md5,'rows':int(len(df)),
        'validation_scope':'Recorded QBER/SKR vs fibre attenuation; no attack labels, no E91 Bell setting counts',
        'important':'Do not infer attack detection accuracy or simulate optical counts from these aggregate columns.'
    },indent=2))
    print(result.to_string(index=False))

if __name__=='__main__':main()
