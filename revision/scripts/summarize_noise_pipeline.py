"""Matched clean/noisy task triplets for the new shared-input baseline controls."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';T=R/'tables'
NAMES=['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia']
rows=[]
for method in ['coem','cvsp']:
 for name in NAMES:
  paths=[R/'raw/pipeline'/method/name/'summary.json',*[R/'raw/noise_pipeline'/method/f'{name}_noise{c}'/'summary.json' for c in [1,2]]]
  if not all(p.exists() for p in paths):continue
  for count,p in enumerate(paths):
   reference=R/'raw/mechanisms'/f'{name}_s10_o0.json' if count==0 else R/'raw/noise_weighting'/f'{name}_noise{count}_s10_o0.json'
   d=json.loads(reference.read_text())['metrics']['base']['mean'];b=json.loads(p.read_text())['uniform_consensus']
   for i,metric in enumerate(['ACC','NMI','ARI']):
    rows.append(dict(dataset=name,method=method,noise_views=count,metric=metric,
                     DUET=d[i],baseline=b[i],delta=d[i]-b[i]))
df=pd.DataFrame(rows,columns=['dataset','method','noise_views','metric','DUET','baseline','delta'])
df.to_csv(T/'noise_same_pipeline_tasks.csv',index=False)
summary=[]
if rows:
 for (method,count,metric),q in df.groupby(['method','noise_views','metric']):
  delta=q.delta.to_numpy();draws=np.random.default_rng(20261129).choice(delta,(10000,len(delta))).mean(1)
  summary.append(dict(method=method,noise_views=count,metric=metric,n=len(q),DUET=q.DUET.mean(),baseline=q.baseline.mean(),
    delta=delta.mean(),ci_low=np.quantile(draws,.025),ci_high=np.quantile(draws,.975),
    p=wilcoxon(delta).pvalue if np.any(delta) else 1.,wins=sum(delta>.05),ties=sum(abs(delta)<=.05),losses=sum(delta<-.05)))
 out=pd.DataFrame(summary)
 for metric in ['ACC','NMI','ARI']:
  order=out[out.metric==metric].sort_values('p')
  # Fixed six-comparison family: two methods by three noise levels.
  out.loc[order.index,'p_holm']=np.minimum(1,np.maximum.accumulate(order.p.to_numpy()*np.arange(6,6-len(order),-1)))
 out.to_csv(T/'noise_same_pipeline_summary.csv',index=False)
 if len(out)==18 and (out['n']==6).all():
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
  fig,axes=plt.subplots(1,3,figsize=(9,2.6))
  for ax,metric in zip(axes,['ACC','NMI','ARI']):
   q=out[out.metric==metric]
   duet=q[q.method=='coem'].sort_values('noise_views')
   ax.plot(duet.noise_views,duet.DUET,'o-',color='#1764A0',label='DUET',lw=2)
   for method,label,color,marker in [('coem','co-EM + shared inputs','#E38428','s'),('cvsp','CVSP + shared inputs','#319875','^')]:
    b=q[q.method==method].sort_values('noise_views')
    ax.plot(b.noise_views,b.baseline,marker=marker,color=color,label=label,lw=1.7)
   ax.set(xticks=[0,1,2],xlabel='Added Gaussian-noise views',ylabel='Mean '+metric+' (%)')
  handles,labels=axes[0].get_legend_handles_labels()
  fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.08))
  fig.tight_layout(rect=(0,0,1,.94))
  for extension in ['pdf','png']:fig.savefig(R/'figures'/('revision_noise_same_pipeline.'+extension),dpi=180,bbox_inches='tight')
  plt.close(fig)
else:
 pd.DataFrame(columns=['method','noise_views','metric','n','DUET','baseline','delta','ci_low','ci_high','p','p_holm']).to_csv(T/'noise_same_pipeline_summary.csv',index=False)
print('Noise shared-input complete-triplet records:',len(rows))
