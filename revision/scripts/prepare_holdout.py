"""External transfer tests: feature partitions are disclosed, not native MVC claims."""
from pathlib import Path
import hashlib,json,gzip,urllib.request
import numpy as np
from sklearn.datasets import load_wine,load_breast_cancer
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'revision/heldout_data';OUT.mkdir(exist_ok=True)
def save(name,Xs,y,provenance):
 p=OUT/(name+'.npz');np.savez_compressed(p,V=len(Xs),y=np.asarray(y,dtype='int64'),**{f'X{i}':np.asarray(x,dtype='float32') for i,x in enumerate(Xs)})
 return dict(name=name,n=len(y),dims=[x.shape[1] for x in Xs],k=len(np.unique(y)),provenance=provenance,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
rows=[]
for name,loader in [('Wine-split',load_wine),('BreastCancer-split',load_breast_cancer)]:
 d=loader();rows.append(save(name,[d.data[:,::2],d.data[:,1::2]],d.target,'scikit-learn bundled UCI dataset; deterministic even/odd feature split; constructed multiview'))
# Official Fashion-MNIST test split, no image selection or labels in features.
base='https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
for f in ['t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']:
 p=OUT/f
 if not p.exists():urllib.request.urlretrieve(base+f,p)
X=np.frombuffer(gzip.decompress((OUT/'t10k-images-idx3-ubyte.gz').read_bytes()),dtype='uint8',offset=16).reshape(-1,28,28)/255.
y=np.frombuffer(gzip.decompress((OUT/'t10k-labels-idx1-ubyte.gz').read_bytes()),dtype='uint8',offset=8)
from skimage.feature import hog
H=np.array([hog(x,orientations=9,pixels_per_cell=(7,7),cells_per_block=(1,1)) for x in X])
P=np.concatenate([X.mean(1),X.mean(2)],1)
rows.append(save('FashionMNIST-test',[X.reshape(-1,784),H,P],y,'Official test 10000 images; pixel/HOG/row-column mean constructed views. No supervised extractor.'))
url='https://raw.githubusercontent.com/pmernyei/wiki-cs-dataset/master/dataset/data.json'
p=OUT/'wikics_data.json'
if not p.exists():urllib.request.urlretrieve(url,p)
d=json.loads(p.read_text());n=len(d['labels']);A=np.zeros((n,n),dtype='float32')
for i,links in enumerate(d['links']):A[i,links]=1
rows.append(save('WikiCS',[np.array(d['features']),A],d['labels'],'Official WikiCS features and directed adjacency; all nodes; train/test masks unused.'))
(OUT/'manifest.json').write_text(json.dumps(rows,indent=1))
print(json.dumps(rows,indent=1))
