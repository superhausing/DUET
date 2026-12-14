"""Populate future deterministic duplicate fits without interrupting active workers.

Only exact post-smoothing equality already measured in the mechanism audit is
eligible. Keep the first missing seed for the running worker, and publish later
seeds atomically without ever replacing an existing checkpoint.
"""
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'revision'
rows = []
geos = ['zs', 'zu', 'ru', 'auto']
for method in ['fastmice', 'scmvc']:
    validation = json.loads((R/'docs'/f'{method}_geometry_reuse_validation.json').read_text())
    assert validation['passed'] and validation['maximum_label_mismatches'] == 0
    for dest in sorted((R/'raw/pipeline'/method).iterdir()):
        audit = R/'raw/mechanisms'/f'{dest.name}_s10_o0.json'
        if not audit.exists():audit=R/'raw/input_duplicates'/(dest.name+'.json')
        if not dest.is_dir() or (dest/'summary.json').exists() or not audit.exists():
            continue
        info = json.loads(audit.read_text())
        mapping = info['exact_duplicate_map'];v = len(mapping)//4
        for j in range(1, 4):
            earlier = next((i for i in range(j) if mapping[i*v:(i+1)*v] == mapping[j*v:(j+1)*v]), None)
            if earlier is None:
                continue
            sources = [dest/f'{geos[earlier]}_s{s}.npz' for s in range(10)]
            if not all(p.exists() and time.time()-p.stat().st_mtime > 5 for p in sources):
                continue
            missing = [s for s in range(10) if not (dest/f'{geos[j]}_s{s}.npz').exists()]
            for seed in missing[1:]:
                source = sources[seed];target = dest/f'{geos[j]}_s{seed}.npz'
                with np.load(source) as z:
                    labels = z['L'];elapsed = float(z['elapsed'])
                    original = float(z['original_fit_seconds']) if 'original_fit_seconds' in z else elapsed
                temporary = target.with_name(target.stem+f'.{os.getpid()}.tmp.npz')
                np.savez_compressed(temporary, L=labels, elapsed=0., reused_from=source.name,
                                    original_fit_seconds=original,
                                    exact_input_audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest())
                try:
                    os.link(temporary, target)
                    rows.append(dict(method=method, dataset=dest.name,
                                     source=source.name, checkpoint=target.name))
                except FileExistsError:
                    pass
                finally:
                    temporary.unlink()
if rows:
    log = R/'docs/duplicate_checkpoint_prefill.jsonl'
    with log.open('a') as f:
        f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                               checkpoints=rows,
                               policy='Exact audited post-smoothing inputs and identical fit seeds; original four-geometry multiplicity retained; first missing seed left for active worker.'))+'\n')
print('Prepared exact-duplicate future checkpoints:', len(rows))
