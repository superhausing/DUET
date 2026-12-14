"""Fit future SCMVC seeds in a separate process without replacing existing fits.

The normal dataset worker remains authoritative. A fitted checkpoint is published
only at least two unfilled slots beyond its current position. Otherwise the extra
fit remains in a separate execution record and is not used to choose a score.
"""
from pathlib import Path
import argparse, hashlib, json, os, signal, time
from queue_dependency import wait_for_process

ap=argparse.ArgumentParser()
ap.add_argument('--data',required=True)
ap.add_argument('--geometry',choices=['zs','zu','ru'],required=True)
ap.add_argument('--seeds',nargs='+',type=int,required=True)
ap.add_argument('--after-pid',type=int)
ap.add_argument('--validate-existing',action='store_true')
a=ap.parse_args()
assert all(0<=s<10 for s in a.seeds)
wait_for_process(a.after_pid,'mechanisms.py')
import pipeline_controls as core
from gpu_memory_guard import wait_for_memory,preprocessing_budget
np,torch=core.np,core.torch
root=core.ROOT;dest=core.OUT/'scmvc'/a.data
record_dir=root/'revision/raw/parallel_scmvc_seeds'/a.data/a.geometry
record_dir.mkdir(parents=True,exist_ok=True)
source_hash=hashlib.sha256((root/'revision/scripts/pipeline_controls.py').read_bytes()).hexdigest()
views,y=core.load(a.data)
wait_for_memory(preprocessing_budget(views),a.data+' SCMVC future seeds')
model=core.DUET();pv,_=model.pseudo_views(views);v=len(views)
gi=model.geometries.index(a.geometry);xs=pv[gi*v:(gi+1)*v];k=int(y.max()+1)
order=[dest/f'{g}_s{s}.npz' for g in model.geometries for s in range(10)]
for seed in a.seeds:
    target=dest/f'{a.geometry}_s{seed}.npz'
    if target.exists() and not a.validate_existing:continue
    start=time.time();signal.signal(signal.SIGALRM,core.timeout);signal.alarm(900)
    try:
        labels,_=core.deep_mvc.run_scmvc(xs,k,seed,dict(core.deep_mvc.DEFAULTS['scmvc']))
        if torch.cuda.is_available():torch.cuda.synchronize()
        elapsed=time.time()-start
    except Exception as exc:
        (record_dir/f's{seed}.error.json').write_text(json.dumps(dict(error=repr(exc),elapsed=time.time()-start),indent=2))
        raise
    finally:signal.alarm(0)
    labels=np.asarray(labels,dtype='int16')
    report=dict(dataset=a.data,geometry=a.geometry,seed=seed,seconds=elapsed,
                source_sha256=source_hash,settings=dict(core.deep_mvc.DEFAULTS['scmvc']))
    staged=record_dir/f's{seed}.npz'
    np.savez_compressed(staged,L=labels,elapsed=elapsed,source_sha256=source_hash,
                        execution='Independent future-seed worker; same original SCMVC function and inputs.')
    if a.validate_existing:
        with np.load(target) as original:mismatches=int(np.sum(labels!=original['L']))
        report.update(validation_mismatches=mismatches,published=False)
        assert mismatches==0,report
    else:
        first=next((i for i,p in enumerate(order) if not p.exists()),len(order))
        report.update(first_unfilled_slot=first,target_slot=order.index(target),published=False)
        if order.index(target)>=first+2:
            try:
                os.link(staged,target);report['published']=True
            except FileExistsError:pass
    (record_dir/f's{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
