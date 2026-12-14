"""Rebuild released summaries from a relocated snapshot with source access denied.

Immutable numerical arrays are hardlinked; text and generated outputs are copied.
An audit hook rejects Python reads of the original workspace. Fitting is excluded.
"""
from pathlib import Path
import os, sys, tempfile, shutil, subprocess, json, time
from release_files import ROOT, files

def main():
    start = time.time()
    parent = Path(tempfile.mkdtemp(prefix='duet-release-smoke-'))
    target = parent / ROOT.name
    logs = ROOT / 'revision/logs'
    hook = parent / 'audit'
    hook.mkdir()
    # Keep the source tree available to ongoing workers but inaccessible to the
    # relocated Python processes, including any accidentally absolute cache path.
    (hook/'sitecustomize.py').write_text('''import sys, os
blocked = os.environ['DUET_SMOKE_BLOCKED'] + os.sep
def audit(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes)):
        p = os.path.abspath(os.fsdecode(args[0]))
        if p.startswith(blocked):
            raise RuntimeError('Portable release attempted original-workspace access: ' + p)
sys.addaudithook(audit)
''')
    copied = linked = 0
    try:
        for source in files():
            rel = source.relative_to(ROOT)
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix in {'.npz', '.npy', '.mat'}:
                try:
                    os.link(source, dest)
                    linked += 1
                    continue
                except OSError:
                    pass
            shutil.copy2(source, dest)
            copied += 1
        env = dict(os.environ, PYTHONPATH=str(hook), DUET_SMOKE_BLOCKED=str(ROOT.parent),
                   DUET_DATA=str(target/'data/npz'), DUET_RAW=str(target/'DUET_results/raw'),
                   CUDA_VISIBLE_DEVICES='')
        checks = []
        for task in ['summaries', 'verify']:
            with open(logs/f'portable_{task}.log', 'w') as log:
                p = subprocess.run([sys.executable, str(target/'run_revision.py'), task],
                                   cwd=target, env=env, stdout=log, stderr=subprocess.STDOUT)
            checks.append(dict(task=task, returncode=p.returncode))
            if p.returncode:
                break
        result = dict(passed=all(x['returncode']==0 for x in checks) and len(checks)==2,
                      checks=checks, relocated_directory=str(target), copied_files=copied,
                      hardlinked_readonly_arrays=linked, seconds=time.time()-start,
                      source_access='Python audit hook blocks the entire original workspace',
                      scope='Summary/figure/LaTeX-source generation and prediction verification; no refitting',
                      checked_metric_vectors=json.loads((target/'revision/VALIDATION.json').read_text()).get('checked_metric_vectors') if (target/'revision/VALIDATION.json').exists() else None)
        (ROOT/'revision/PORTABILITY.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        if not result['passed']:
            raise SystemExit(1)
    finally:
        shutil.rmtree(parent)

if __name__ == '__main__':
    main()
