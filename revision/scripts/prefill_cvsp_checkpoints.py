"""Reuse bitwise-identical CVSP fits while retaining all geometry/budget slots."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision'

def fill():
    validation=json.loads((R/'docs/cvsp_geometry_reuse_validation.json').read_text())
    assert validation['passed'] and validation['maximum_embedding_difference']==0
    rows=[];geos=['zs','zu','ru','auto']
    for dest in sorted((R/'raw/cvsp_matched_budgets').iterdir()):
        if not dest.is_dir() or (dest/'summary.json').exists():continue
        audit=R/'raw/mechanisms'/f'{dest.name}_s10_o0.json'
        if not audit.exists():audit=R/'raw/input_duplicates'/(dest.name+'.json')
        if not audit.exists():continue
        mapping=json.loads(audit.read_text())['exact_duplicate_map'];v=len(mapping)//4
        for budget in [1,5]:
            for j in range(1,4):
                earlier=next((i for i in range(j) if mapping[i*v:(i+1)*v]==mapping[j*v:(j+1)*v]),None)
                if earlier is None:continue
                sources=[dest/f'b{budget}_{geos[earlier]}_s{s}.npz' for s in range(10)]
                if not all(p.exists() and time.time()-p.stat().st_mtime>5 for p in sources):continue
                missing=[s for s in range(10) if not (dest/f'b{budget}_{geos[j]}_s{s}.npz').exists()]
                for seed in missing[1:]:
                    source=sources[seed];target=dest/f'b{budget}_{geos[j]}_s{seed}.npz'
                    with np.load(source) as z:
                        payload={k:z[k] for k in ['U','L']}
                        seconds=float(z['original_fit_seconds']) if 'original_fit_seconds' in z else float(z['elapsed'])
                    temporary=target.with_name(target.stem+f'.{os.getpid()}.tmp.npz')
                    np.savez_compressed(temporary,**payload,elapsed=0.,original_fit_seconds=seconds,
                                        reused_from=source.name,
                                        exact_input_audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest())
                    try:
                        os.link(temporary,target)
                        rows.append(dict(method='cvsp_matched_budgets',dataset=dest.name,source=source.name,checkpoint=target.name))
                    except FileExistsError:pass
                    finally:temporary.unlink()
    if rows:
        with (R/'docs/duplicate_checkpoint_prefill.jsonl').open('a') as f:
            f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),checkpoints=rows,
                                   policy='Bitwise-identical U and labels verified on independently fitted exact-input seed pairs; retain all 120 embedding blocks.'))+'\n')
        print('Prepared exact-duplicate CVSP future checkpoints:',len(rows),flush=True)
    return len(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch-pid',type=int);args=ap.parse_args()
    process=psutil.Process(args.watch_pid) if args.watch_pid else None
    while True:
        fill()
        if process is None or not process.is_running() or process.status()==psutil.STATUS_ZOMBIE:break
        time.sleep(10)
