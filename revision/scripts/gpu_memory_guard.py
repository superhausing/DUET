"""Admission control for shared GPU experiments; never changes numerical settings."""
import subprocess,time,os

def wait_for_memory(required_mb,tag):
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '':return
    last=0
    while True:
        try:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        except (FileNotFoundError,subprocess.CalledProcessError,ValueError):return
        if free>=required_mb:return
        if time.time()-last>=60:
            print(f'{tag}: waiting for GPU memory ({free} MiB free; {required_mb} MiB required)',flush=True);last=time.time()
        time.sleep(10)

def preprocessing_budget(views):
    sizes=[x.size*4 for x in views]
    return min(22000,max(1500,int((6*sum(sizes)+11*max(sizes))/2**20)+1024))
