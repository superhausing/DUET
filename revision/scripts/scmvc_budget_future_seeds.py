"""Fit distant geometry/seed slots of the SCMVC resource-completion control.

One helper shares the GPU with the normal worker. The same training function and
1,800-second cap apply; atomic publication never replaces an existing slot or
publishes into the normal worker's current/next missing slots.
"""
from pathlib import Path
import argparse, hashlib, json, os, signal, time
from queue_dependency import wait_for_process

ap=argparse.ArgumentParser()
ap.add_argument('--geometry',choices=['zu','ru'],default='ru')
ap.add_argument('--seeds',nargs='+',type=int,default=list(range(10)))
ap.add_argument('--after-pid',type=int)
a=ap.parse_args()
assert all(0<=s<10 for s in a.seeds)
wait_for_process(a.after_pid,'scmvc_budget_future_seeds.py')
import pipeline_controls as core
from gpu_memory_guard import wait_for_memory, preprocessing_budget

np, torch = core.np, core.torch
R = core.ROOT/'revision'
dest = R/'raw/scmvc_budget_completion/CIFAR10'
records = R/'raw/scmvc_budget_completion/future_seeds'/a.geometry
records.mkdir(parents=True, exist_ok=True)
source_hash = hashlib.sha256((R/'scripts/pipeline_controls.py').read_bytes()).hexdigest()
views, y = core.load('CIFAR10')
wait_for_memory(preprocessing_budget(views), 'CIFAR10 SCMVC future '+a.geometry+' seeds, extended cap')
model = core.DUET()
pv, _ = model.pseudo_views(views)
v, k = len(views), int(y.max()+1)
gi = model.geometries.index(a.geometry)
xs = pv[gi*v:(gi+1)*v]
order = [dest/f'{g}_s{s}.npz' for g in model.geometries for s in range(10)]

def timeout(signum, frame):
    raise TimeoutError('1800 second supplementary future-fit budget exceeded')

for seed in a.seeds:
    target = dest/f'{a.geometry}_s{seed}.npz'
    if target.exists():
        continue
    first = next((i for i,p in enumerate(order) if not p.exists()),len(order))
    if order.index(target)<first+2:
        print('Reserved for the normal worker:',target.name,flush=True)
        continue
    start = time.time()
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(1800)
    try:
        labels, _ = core.deep_mvc.run_scmvc(xs, k, seed, dict(core.deep_mvc.DEFAULTS['scmvc']))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time()-start
    except Exception as exc:
        (records/f's{seed}.error.json').write_text(json.dumps(dict(error=repr(exc), elapsed=time.time()-start),indent=2))
        raise
    finally:
        signal.alarm(0)
    staged = records/f's{seed}.npz'
    np.savez_compressed(staged, L=np.asarray(labels,dtype='int16'), elapsed=elapsed,
                        budget_seconds_per_fit=1800, source_sha256=source_hash,
                        execution='Independent future-slot worker; unchanged SCMVC function, inputs, constants and seed.')
    first = next((i for i,p in enumerate(order) if not p.exists()),len(order))
    record = dict(dataset='CIFAR10',geometry=a.geometry,seed=seed,seconds=elapsed,
                  source_sha256=source_hash,settings=dict(core.deep_mvc.DEFAULTS['scmvc']),
                  budget_seconds_per_fit=1800,first_unfilled_slot=first,
                  target_slot=order.index(target),published=False)
    if order.index(target)>=first+2:
        try:
            os.link(staged,target)
            record['published']=True
        except FileExistsError:
            pass
    (records/f's{seed}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)
