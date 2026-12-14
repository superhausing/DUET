"""Export original per-seed predictions and metadata without duplicating large embeddings."""
import os
for x in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[x]='1'
from pathlib import Path
import json,hashlib,subprocess,platform,sys,tarfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT.parent;R=ROOT/'revision';dest=R/'raw/baseline_predictions';dest.mkdir(exist_ok=True)
names={p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json')};manifest=[]
for folder in sorted((BASE/'cache/baselines').iterdir()):
 if not folder.is_dir() or folder.name.startswith('_'):continue
 for source in sorted(folder.glob('*.npz')):
  n=source.stem.removesuffix('_O')
  if n not in names:continue
  target=dest/folder.name/source.name;target.parent.mkdir(exist_ok=True)
  with np.load(source,allow_pickle=False) as z:
   kept={key:z[key] for key in z.files if key in ['L','seeds','configs','default_config','T','IT','NC','time','times']}
   if not target.exists():np.savez_compressed(target,**kept)
   extra={key:list(z[key].shape) for key in z.files if key not in kept}
  manifest.append(dict(method=folder.name,dataset=n,source=str(source.relative_to(BASE)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),export=str(target.relative_to(ROOT)),export_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),keys=list(kept),omitted_shapes=extra))
(R/'docs/baseline_cache_manifest.json').write_text(json.dumps(manifest,indent=1))
# Preserve numerical and publication-calibration evidence already present in the archive.
archive=BASE/'archive/legacy_code_and_notes.tar.gz';evidence=R/'docs/legacy_validation';evidence.mkdir(exist_ok=True)
selected=['FINAL_REPORT.md','FROZEN.md','results/E0/E0_report.md','results/E0/crosscheck.json','results/E0/octave_seeds.log','baselines/py/calib_deep.py','baselines/py/calib_table.py']
with tarfile.open(archive) as tf:
 for name in selected:
  try:content=tf.extractfile(name).read()
  except KeyError:continue
  p=evidence/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
existing_path=R/'docs/external_sources.json'
commits=json.loads(existing_path.read_text()) if existing_path.exists() else []
commits_by_name={r['name']:r for r in commits}
for p in (R/'external').iterdir():
 if (p/'.git').exists():
  def git(*a):return subprocess.check_output(['git','-C',str(p),*a],text=True).strip()
  commits_by_name[p.name]=dict(name=p.name,commit=git('rev-parse','HEAD'),remote=git('remote','get-url','origin'))
(R/'docs/external_sources.json').write_text(json.dumps(list(commits_by_name.values()),indent=1))
versions={}
for m in ['numpy','scipy','sklearn','torch','faiss','pandas','skimage','pyarrow']:
 module=__import__(m);versions[m]=getattr(module,'__version__','unknown')
hardware=dict(python=sys.version,platform=platform.platform(),packages=versions,nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True),cpu=platform.processor(),cpu_count=os.cpu_count(),octave=subprocess.check_output(['octave','--version'],text=True,stderr=subprocess.DEVNULL).splitlines()[0])
quota=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');period=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
memory=Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')
if quota.exists() and period.exists():
 hardware['container_cpu_quota_cores']=int(quota.read_text())/int(period.read_text())
if memory.exists():hardware['container_memory_limit_bytes']=int(memory.read_text())
(R/'docs/environment.json').write_text(json.dumps(hardware,indent=1))
(R/'docs/environment-pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
print('exported',len(manifest),'source caches')
