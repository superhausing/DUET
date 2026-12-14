"""Official-vs-port forward, loss, gradient and optimizer-step checks.
This validates numerical components, separately from full training/data protocols.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,shutil,json,hashlib,importlib.util,ast,types,time,subprocess
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';EXT=R/'external';OUT=R/'raw/deep_validation';OUT.mkdir(exist_ok=True)
sources={'MFLVC':'SubmissionsIn_MFLVC','GCFAgg':'new_baselines/GCFAggMVC/repo','SCMVC':'new_baselines/SCMVC/repo'}
for name,src in sources.items():
 dest=EXT/name
 if not dest.exists():shutil.copytree(ROOT.parent/'ext'/src,dest,ignore=shutil.ignore_patterns('.git','data','models','*.mat','*.pth','*.npz','*.zip','*.rar'))
 p=dest/'SOURCE_COMMIT'
 if not p.exists():p.write_text(subprocess.check_output(['git','-C',str(ROOT.parent/'ext'/src),'rev-parse','HEAD'],text=True))
sys.path[:0]=[str(ROOT/'DUET'),str(ROOT/'DUET/baselines/py')]
import torch,numpy as np
from duet import ops,data
sys.modules['data']=data;sys.modules['core']=ops
import deep_mvc as port
torch.set_num_threads(2);DEV=ops.DEV

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def extract(path,name):
 tree=ast.parse(path.read_text());f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);scope=dict(torch=torch,np=np);exec(compile(ast.Module(body=[f],type_ignores=[]),str(path),'exec'),scope);return scope[name]

def flatten(x):
 if isinstance(x,torch.Tensor):return [x]
 return [t for a in x for t in flatten(a)]
def maxdiff(a,b):return max(float((x-y).abs().max()) for x,y in zip(flatten(a),flatten(b)))

def attention_patch(model):
 # Preserve the built-in TransformerEncoderLayer forward; request and expose S
 # using public attention hooks, as required by the author's Obtain -S.docx.
 layer=model.TransformerEncoderLayer;old=layer.forward;captured={}
 def before(mod,args,kwargs):return args,dict(kwargs,need_weights=True,average_attn_weights=True)
 def after(mod,args,kwargs,result):captured['S']=result[1]
 layer.self_attn.register_forward_pre_hook(before,with_kwargs=True)
 layer.self_attn.register_forward_hook(after,with_kwargs=True)
 def forward(self,x,*args,**kwargs):return old(x,*args,**kwargs),captured['S']
 layer.forward=types.MethodType(forward,layer)
rows=[]
for name in sources:
 net=module('official_'+name+'_network',EXT/name/'network.py');lossmod=module('official_'+name+'_loss',EXT/name/'loss.py')
 for seed,n,V in [(0,8,2),(17,13,3)]:
  dims=[11+2*v for v in range(V)];k=3;f=16;h=8;torch.manual_seed(seed);xs=[torch.randn(n,d,device=DEV) for d in dims]
  if name=='MFLVC':a=net.Network(V,dims,f,h,k,DEV).to(DEV);b=port.MFLVCNet(V,dims,f,h,k).to(DEV);la=lossmod.Loss(n,k,.5,1.,DEV);lb=port.MFLVCLoss(n,k,.5,1.)
  elif name=='SCMVC':a=net.Network(V,dims,f,h,DEV).to(DEV);b=port.SCMVCNet(V,dims,f,h).to(DEV);la=lossmod.ContrastiveLoss(n,.5,DEV);lb=port.SCMVCLoss(n,.5);native_weights=extract(EXT/name/'train.py','compute_view_value')
  else:a=net.GCFAggMVC(V,dims,f,h,DEV).to(DEV);b=port.GCFAggNet(V,dims,f,h).to(DEV);la=lossmod.Loss(n,.5,DEV);lb=port.GCFAggLoss(n,.5);attention_patch(a)
  sd={key:value for key,value in a.state_dict().items() if key in b.state_dict()};b.load_state_dict(sd,strict=True);assert len(sd)==len(b.state_dict())
  losses=[];outputs=[];weights=[]
  for model,loss,native in [(a,la,True),(b,lb,False)]:
   torch.manual_seed(seed+2000);out=model(xs);outputs.append(out)
   if name=='MFLVC':
    hs,qs,xrs,zs=out;L=sum(torch.nn.functional.mse_loss(xs[v],xrs[v]) for v in range(V))
    for v in range(V):
     for w in range(v+1,V):L=L+loss.forward_feature(hs[v],hs[w])+loss.forward_label(qs[v],qs[w])
   elif name=='SCMVC':
    xrs,zs,rs,H=out
    with torch.no_grad():w=(native_weights if native else port.compute_view_value)(rs,H,V)
    weights.append(w);L=sum(loss(H,rs[v],w[v])+torch.nn.functional.mse_loss(xs[v],xrs[v]) for v in range(V))
   else:
    xrs,zs,hs=out;common,S=model.GCFAgg(xs);outputs[-1]=(out,common,S);L=sum(torch.nn.functional.mse_loss(xs[v],xrs[v]) for v in range(V))
    for v in range(V):L=L+loss.Structure_guided_Contrastive_Loss(hs[v],common,S)
   losses.append(L);L.backward()
  pa=dict(a.named_parameters());pb=dict(b.named_parameters());gradkeys=[key for key in pb if pb[key].grad is not None]
  gd=max(float((pa[key].grad-pb[key].grad).abs().max()) for key in gradkeys)
  oa=torch.optim.Adam(a.parameters(),lr=.0003);ob=torch.optim.Adam(b.parameters(),lr=.0003);oa.step();ob.step();step=max(float((pa[key]-pb[key]).abs().max()) for key in pb)
  row=dict(method=name,seed=seed,batch=n,views=V,forward_max_abs=maxdiff(*outputs),loss_abs=float(abs(losses[0].item()-losses[1].item())),gradient_max_abs=gd,optimizer_step_max_abs=step,gradient_parameter_tensors=len(gradkeys),weight_max_abs=maxdiff(weights[:1],weights[1:]) if weights else None)
  row['passed']=all(row[key]<2e-5 for key in ['forward_max_abs','loss_abs','gradient_max_abs','optimizer_step_max_abs']);rows.append(row);print(row,flush=True)
  del a,b,oa,ob,xs,outputs,losses,pa,pb
  if torch.cuda.is_available():torch.cuda.empty_cache()
manifest=[]
for name in sources:
 for p in (EXT/name).glob('*.py'):manifest.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
result=dict(scope='identical weights and fixed input batches; official forward/loss functions versus local port, including gradients and one Adam step; does not assert full training-sequence equivalence',GCFAgg_patch='public attention hooks expose S using the built-in TransformerEncoderLayer forward; unused cloned TransformerEncoder parameters are excluded from weight matching',device=str(DEV),dtype='float32',checks=rows,source_files=manifest)
(OUT/'validation.json').write_text(json.dumps(result,indent=2));assert all(r['passed'] for r in rows)
