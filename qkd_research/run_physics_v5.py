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
    p.add_argument('--ctrl-weight',type=float,default=1.0)
    p.add_argument('--detection-weight',type=float,default=1.0)
    p.add_argument('--accidentals-weight',type=float,default=1.0)
    known,remaining=p.parse_known_args(args)
    if min(known.ctrl_weight,known.detection_weight,known.accidentals_weight)<0:
        p.error('Physics group weights must be nonnegative')
    out=Path(known.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parent.parent
    files=('qkd_research/count_likelihoods_v5.py',
           'qkd_research/run_physics_v5.py',
           'qkd_research/lambda_sweep_v4.py',
           'qkd_research/count_likelihoods_v4.py',
           'qkd_research/dataset_v4.py')
    audit=dict(objective='v5 BKM07 CTRL and E91 detector/accidental likelihoods',
               group_weights=dict(ctrl=known.ctrl_weight,
                                  detection=known.detection_weight,
                                  accidentals=known.accidentals_weight),
               research_data='unchanged synthetic physics v0.4 measurement cohorts',
               code_hashes={path:sha(root/path) for path in files})
    identity=out/'v5_implementation_manifest.json'
    if identity.exists() and json.loads(identity.read_text())!=audit:
        raise RuntimeError('Physics v5 code changed; resume in a new --out folder')
    if not identity.exists():
        tmp=identity.with_name(identity.name+'.tmp')
        tmp.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
        os.replace(tmp,identity)
    def configured_monitor(protocol,n_features,hidden=24):
        return DualHeadMonitorV5(protocol,n_features,hidden,
                                 ctrl_weight=known.ctrl_weight,
                                 detection_weight=known.detection_weight,
                                 accidentals_weight=known.accidentals_weight)
    baseline_runner.DualHeadMonitor=configured_monitor
    baseline_runner.main(remaining+['--out',str(out)])


if __name__=='__main__':
    main()
