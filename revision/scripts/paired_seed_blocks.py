"""Extend the registered full-pipeline seed study to two same-input comparators."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
from queue_dependency import wait_for_process

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'revision'
NAMES = ['BBCSport', 'Cora', 'Wikipedia', 'Dermatology', 'CCV', 'MSRCv1']
METHODS = ['coem', 'cvsp']
OUT = R/'raw/paired_seed_blocks'
OUT.mkdir(exist_ok=True)
registry = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                datasets=NAMES, methods=METHODS, offsets=[0, 100, 200],
                reason='Pair the existing six-domain DUET full-pipeline seed study with its main shared-input comparisons.',
                protocol='Same four smoothed geometries and fixed settings as the primary shared-input controls; ten fits per geometry. Reuse block 0 unchanged. Refit blocks 100 and 200; final consensus seed stays 4242. DUET retains its three anchor budgets and five final readouts in every block.',
                analysis='Report paired block differences within each task. Aggregate by averaging blocks within each task before the task bootstrap; also report a hierarchical task/paired-block bootstrap. No seed or task selection by accuracy.')
p = OUT/'REGISTERED.json'
if not p.exists():
    p.write_text(json.dumps(registry, indent=2)+'\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--after-pid', type=int)
    a = ap.parse_args()
    wait_for_process(a.after_pid, 'sensitivity_complete.py')
    for offset in [100, 200]:
        for method in METHODS:
            env = dict(os.environ, DUET_REVISION_PIPELINE_OUT=str(OUT/f'block_{offset}'))
            for name in NAMES:
                with (R/'logs'/f'paired_seed_{method}_{name}_{offset}.log').open('a') as log:
                    result = subprocess.run([sys.executable, str(Path(__file__).with_name('pipeline_controls.py')),
                                             '--data', name, '--method', method, '--offset', str(offset)],
                                            env=env, stdout=log, stderr=subprocess.STDOUT)
                print(offset, method, name, result.returncode, flush=True)
