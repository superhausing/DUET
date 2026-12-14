"""Known-k readout of official COMIC representations, alongside its native output.

This is an explicit readout control, not a relabeling of the published algorithm.
"""
from comic_control import *
import torch
torch.set_num_threads(2)
OUT=ROOT/'revision/raw/comic_known_k'
OUT.mkdir(exist_ok=True)
NAMES=['MSRCv1','Dermatology','BBCSport','Yale','3Sources','Handwritten','Caltech101-20','Wikipedia']
registry=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),datasets=NAMES,
              source='revision/external/COMIC/COMIC-release/code/comic_py3.py',
              reason='The completed native outputs infer cluster counts far from supplied k. This follow-up isolates the effect of the final cluster-number/readout convention.',
              fit='Unchanged official COMIC, author demo constants, L2-normalized raw views, numpy seed 0; 900 seconds per fit.',
              readout='Normalize each learned Z_list view by row; concatenate and normalize rows. Supplied k, DUET kmeans routine with ten restarts and five readout seeds 777–781, CPU execution. No tuning of fit or readout.',
              scope='COMIC plus known-k readout control. The native vote output from the identical fit is retained and compared with the earlier native run.')
p=OUT/'REGISTERED.json'
if not p.exists():p.write_text(json.dumps(registry,indent=2)+'\n')

def run_control(name):
    p=OUT/(name+'.json')
    if p.exists():return
    X,y=load(name);k=int(y.max()+1);t=time.time();np.random.seed(0)
    signal.signal(signal.SIGALRM,alarm);signal.alarm(900)
    try:
        model=COMIC(view_size=len(X),data_size=len(y),measure='cosine',pair_rate=.9,
                    gamma=1,max_iter=1000,verbose=False)
        with (OUT/(name+'.log')).open('w') as f,contextlib.redirect_stdout(f):
            native=model.fit([normalize(x,norm='l2') for x in X])['vote']
        fit_seconds=time.time()-t
        signal.alarm(0)
        E=ops.rownorm(torch.cat([ops.rownorm(torch.as_tensor(z,dtype=torch.float32))
                                for z in model.Z_list],dim=1))
        t=time.time()
        L=np.asarray([ops.kmeans(E,k,n_init=10,gen=torch.Generator(device='cpu').manual_seed(s)).numpy()
                      for s in range(777,782)],dtype='int16')
        scores=100*np.asarray([ops.metrics(y,l) for l in L])
        old=np.load(ROOT/'revision/raw/comic'/(name+'.npz'))['L']
        np.savez_compressed(p.with_suffix('.npz'),y=y,native=native,L=L,E=E.numpy())
        result=dict(status='complete',dataset=name,method='COMIC plus known-k readout',
                    k=k,native_clusters=int(len(np.unique(native))),
                    native_metrics=(100*np.asarray(ops.metrics(y,native))).tolist(),
                    known_k_metrics=dict(mean=scores.mean(0).tolist(),std=scores.std(0).tolist()),
                    native_repeat_matched_agreement=float(ops.acc(old,native)),
                    native_repeat_NMI=float(ops.nmi(old,native)),
                    fit_seconds=fit_seconds,readout_seconds=time.time()-t,
                    fit_seed=0,readout_seeds=list(range(777,782)))
    except Exception as e:
        result=dict(status='failed',dataset=name,error=repr(e),elapsed=time.time()-t)
    finally:signal.alarm(0)
    p.write_text(json.dumps(result,indent=2)+'\n')
    print(name,result,flush=True)

if __name__=='__main__':
    for name in NAMES:run_control(name)
