import os
for _thread_key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[_thread_key]='2'
from pathlib import Path
import json,urllib.request,hashlib,subprocess,sys,os
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'revision/heldout_data';raw=D/'agnews_test.parquet';url='https://huggingface.co/datasets/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet'
if not raw.exists():urllib.request.urlretrieve(url,raw)
frame=pd.read_parquet(raw);texts=frame['text'].tolist();y=frame['label'].to_numpy(dtype='int64');assert len(y)==7600
cfg=[dict(analyzer='word',ngram_range=(1,1),stop_words='english'),dict(analyzer='char',ngram_range=(3,5))];Xs=[];vocab=[]
for spec in cfg:
 vectorizer=TfidfVectorizer(max_features=2000,min_df=2,dtype=np.float32,**spec);Xs.append(vectorizer.fit_transform(texts).toarray());vocab.append(vectorizer.get_feature_names_out().tolist())
p=D/'AGNews-test.npz';np.savez_compressed(p,V=2,y=y,X0=Xs[0],X1=Xs[1])
(D/'AGNews_manifest.json').write_text(json.dumps(dict(source=url,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),npz_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),views=cfg,features=2000,min_df=2,vocabulary=vocab,selection='complete official test split, fixed before download; labels only supply k and evaluation',prior_use_search='no AGNews matches in current project or archived FINAL_REPORT; not proof of sample disjointness across news corpora'),indent=1))
env=dict(os.environ,DUET_DATA=str(D),DUET_REVISION_MECHANISM_OUT=str(ROOT/'revision/raw/heldout/mechanisms'),DUET_REVISION_PIPELINE_OUT=str(ROOT/'revision/raw/heldout/pipeline'))
for script,args in [('mechanisms.py',['--data','AGNews-test','--modes','base']),('pipeline_controls.py',['--data','AGNews-test','--method','coem']),('pipeline_controls.py',['--data','AGNews-test','--method','cvsp'])]:
 with open(ROOT/'revision/logs'/f'heldout_AGNews_{script}.log','w') as f:subprocess.run([sys.executable,str(Path(__file__).with_name(script))]+args,env=env,stdout=f,stderr=subprocess.STDOUT)
# Correct the cosine-input normalization in the earlier heldout coEM runs too.
for name in ['Wine-split','BreastCancer-split','FashionMNIST-test','WikiCS']:
 with open(ROOT/'revision/logs'/f'heldout_corrected_coem_{name}.log','w') as f:subprocess.run([sys.executable,str(Path(__file__).with_name('pipeline_controls.py')),'--data',name,'--method','coem'],env=env,stdout=f,stderr=subprocess.STDOUT)
