"""Use the existing resumable 90-fit ablation runner with v5 physical likelihoods.

The original lambda_sweep_v4.py remains unchanged; outputs go in a fresh root.
The additional source identity manifest records v5 modules not listed in v4.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from . import lambda_sweep_v4 as baseline_runner
from .count_likelihoods_v5 import DualHeadMonitorV5


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    args=sys.argv[1:] if argv is None else list(argv)
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--out',default='out_physics_v5/lambda_sweep_full')
    known,_=p.parse_known_args(args)
    out=Path(known.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parent.parent
    files=('qkd_research/count_likelihoods_v5.py',
           'qkd_research/run_physics_v5.py',
           'qkd_research/lambda_sweep_v4.py',
           'qkd_research/count_likelihoods_v4.py',
           'qkd_research/dataset_v4.py')
    audit=dict(objective='v5 BKM07 CTRL and E91 detector/accidental likelihoods',
               research_data='unchanged synthetic physics v0.4 measurement cohorts',
               code_hashes={path:sha(root/path) for path in files})
    identity=out/'v5_implementation_manifest.json'
    if identity.exists() and json.loads(identity.read_text())!=audit:
        raise RuntimeError('Physics v5 code changed; resume in a new --out folder')
    if not identity.exists():
        tmp=identity.with_name(identity.name+'.tmp')
        tmp.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
        os.replace(tmp,identity)
    baseline_runner.DualHeadMonitor=DualHeadMonitorV5
    if '--out' not in args:
        args+=['--out',str(out)]
    baseline_runner.main(args)


if __name__=='__main__':
    main()
