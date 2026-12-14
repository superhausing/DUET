"""Use exactly the pipeline's GPU co-association readout on native FastMICE labels.
The CPU-only fitting queue does not need to keep a CUDA context throughout Octave fits.
"""
from pathlib import Path
import sys,json,shutil,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).parent))
from pipeline_controls import coassoc,metrics
import numpy as np,torch
for p in (ROOT/'revision/raw/fastmice_native_openblas').glob('*/summary.json'):
 r=json.loads(p.read_text())
 if r.get('readout_backend')=='same pipeline GPU coassoc, seed 4242':continue
 if not torch.cuda.is_available():raise RuntimeError('The registered matched readout requires CUDA; completed GPU predictions remain usable on CPU.')
 q=p.parent/'predictions.npz';z=np.load(q);L=z['L'];y=z['y'];z.close();dest=ROOT/'revision/raw/implementation_history/native_fastmice_cpu_readout'/p.parent.name;dest.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest/p.name);shutil.copy2(q,dest/q.name)
 pred=coassoc(L,int(y.max()+1));r['consensus']=metrics(y,pred);r['readout_backend']='same pipeline GPU coassoc, seed 4242';tmp=q.with_name('predictions.tmp.npz');np.savez_compressed(tmp,L=L,y=y,consensus=pred.astype('int16'));tmp.replace(q);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(r,indent=1));temp.replace(p);print(r['dataset'],r['consensus'],flush=True)
 if torch.cuda.is_available():torch.cuda.empty_cache()
