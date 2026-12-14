"""Stage exact input data and official source dependencies for a relocatable archive."""
from pathlib import Path
import os,shutil,json,hashlib
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT.parent
names={p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json')}|{'QMNIST-120k'}
dest=ROOT/'data/npz';dest.mkdir(parents=True,exist_ok=True);manifest=[]
for n in sorted(names):
 src=BASE/'data/npz'/(n+'.npz');out=dest/src.name
 if not src.exists():continue
 if not out.exists():
  try:os.link(src,out)
  except OSError:shutil.copy2(src,out)
 manifest.append(dict(dataset=n,archive_path=str(out.relative_to(ROOT)),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
(ROOT/'revision/docs/data_manifest.json').write_text(json.dumps(manifest,indent=1))
# Revision controls require this official code and the included Octave adaptation.
src=BASE/'ext/huangdonghere_FastMICE';out=ROOT/'revision/external/FastMICE'
if not out.exists():shutil.copytree(src,out,ignore=shutil.ignore_patterns('.git','*.mat','*.zip','*.rar'))
# Dataset-source description and downloaded-source manifest, unchanged.
for relative in ['data/raw/fresh/MANIFEST.md']:
 p=BASE/relative
 if p.exists():
  q=ROOT/'revision/docs'/(p.parent.name+'_'+p.name);shutil.copy2(p,q)
print('staged data',len(manifest),'files',sum(r['bytes'] for r in manifest),'bytes')
