"""Check cached pairwise distances against direct silhouette evaluation."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import json,sys
import numpy as np
from sklearn.metrics import pairwise_distances,silhouette_score
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'))
os.environ['DUET_DATA']=str(ROOT/'data/npz')
from duet import load
rows=[]
for name in ['MSRCv1','Dermatology','BBCSport']:
    views,y=load(name)
    X=np.concatenate(views,axis=1).astype('float32')
    sub=np.sort(np.random.default_rng(20261129).choice(len(y),min(512,len(y)),replace=False))
    X=X[sub];X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    distances=pairwise_distances(X,metric='euclidean')
    labels=np.load(ROOT/'revision/raw/mechanisms'/f'{name}_s10_o0.npz')['teachers_base']
    for geometry in range(4):
        for teacher in range(2):
            lab=labels[0,geometry,teacher,sub]
            direct=silhouette_score(X,lab)
            cached=silhouette_score(distances,lab,metric='precomputed')
            rows.append(dict(dataset=name,geometry=geometry,teacher=teacher,
                             direct=float(direct),cached=float(cached),difference=float(abs(direct-cached))))
assert max(r['difference'] for r in rows)==0
out=dict(passed=True,checks=rows,maximum_absolute_difference=0.,
         operation='Compute the identical common feature-distance matrix once per task, retaining all label-free silhouette scores and fusion weights.')
(ROOT/'revision/docs/silhouette_cache_validation.json').write_text(json.dumps(out,indent=2)+'\n')
print('Cached silhouette:',len(rows),'real-partition checks; maximum difference 0')
