"""Exact post-smoothing input equality, without fitting or using outcomes."""
from pathlib import Path
import argparse
import hashlib
import json
import time
from pipeline_controls import ROOT, DUET, load, torch
from gpu_memory_guard import wait_for_memory, preprocessing_budget

OUT = ROOT/'revision/raw/input_duplicates'
OUT.mkdir(exist_ok=True)
parser = argparse.ArgumentParser();parser.add_argument('--data', nargs='+', required=True)
args = parser.parse_args()
for name in args.data:
    p = OUT/(name+'.json')
    if p.exists():continue
    t = time.time();views, _ = load(name)
    wait_for_memory(preprocessing_budget(views), name+' exact input equality')
    pv, _ = DUET().pseudo_views(views)
    unique=[];mapping=[]
    for i, x in enumerate(pv):
        match=next((j for j,previous in enumerate(unique)
                    if x.shape == pv[previous].shape and torch.equal(x,pv[previous])),None)
        if match is None:match=len(unique);unique.append(i)
        mapping.append(match)
    result=dict(dataset=name,exact_duplicate_map=mapping,total_pseudoviews=len(pv),
                unique_pseudoviews=len(unique),seconds=time.time()-t,
                input_sha256=hashlib.sha256((ROOT/'data/npz'/(name+'.npz')).read_bytes()).hexdigest(),
                source_sha256={s:hashlib.sha256((ROOT/'DUET/duet'/s).read_bytes()).hexdigest()
                               for s in ['model.py','graph.py','ops.py','data.py']},
                criterion='Exact tensor equality after unchanged DUET preprocessing; no fitting and no label-dependent decision.')
    p.write_text(json.dumps(result,indent=2)+'\n')
    print(name,'exact groups',mapping,'seconds',result['seconds'],flush=True)
    del views,pv
    if torch.cuda.is_available():torch.cuda.empty_cache()
