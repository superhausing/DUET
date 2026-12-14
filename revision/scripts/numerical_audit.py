import os
for x in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[x]='1'
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'DUET'))
import torch,numpy as np
from duet.graph import local_prior
from duet import ops
# Keep historical experiment semantics unchanged; test and supply corrected utility separately.
from duet.robust_prior import local_prior as safe_local_prior
if __name__=='__main__':
 cases=[]
 for m in [1,2,4,10,11]:
  X=ops.T(np.zeros((3,6)));A=ops.T(np.zeros((m,6)))
  try:
   old_sums=local_prior(X,A,10).sum(0).tolist();error=None
  except Exception as e:
   old_sums=None;error=repr(e)
  new=safe_local_prior(X,A,10)
  assert torch.isfinite(new).all() and torch.allclose(new.sum(0),torch.ones(3,device=ops.DEV)) and (new>=0).all()
  cases.append(dict(m=m,historical_column_sums=old_sums,historical_error=error,corrected_column_sums=new.sum(0).tolist()))
 # Strong convexity requires a nonzero dictionary scale, not merely dimensionless lambda>0.
 out=dict(equal_distance_prior=cases,historical_issue='All-equal distances yield zero prior columns, not simplex columns. m=1 yields no selected neighbours.',correction='Uniform weights on selected s=min(10,m-1) neighbours; sole anchor receives one.',historical_results_changed=False,strong_convexity_condition='lambda_g>0; zero dictionaries give lambda_g=0 and need separate treatment')
 p=ROOT/'revision/raw/numerical_audit.json';p.write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
