"""Publication figures from the released CSV tables; no hand-entered outcomes."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';T=R/'tables';F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
BLUE='#1264A3';ORANGE='#D87828';GRAY='#586471'
def read(n):
 p=T/(n+'.csv');return pd.read_csv(p) if p.exists() else pd.DataFrame()
def save(fig,name):
 fig.savefig(F/(name+'.pdf'));fig.savefig(F/(name+'.png'),dpi=180);plt.close(fig)
n=read('noise_six_dataset_summary');g=read('graph_filter');f,ax=plt.subplots(1,2,figsize=(8.2,3.0))
shared=read('noise_same_pipeline_summary')
shared=shared[shared.metric=='ACC'] if len(shared) else shared
if len(shared)==6 and (shared['n']==6).all():
 q=shared[shared.method=='coem'].sort_values('noise_views')
 ax[0].plot(q.noise_views,q.DUET,'o-',label='DUET',color=BLUE,lw=2)
 for method,label,color,marker in [('coem','co-EM + shared inputs',ORANGE,'s'),('cvsp','CVSP + shared inputs','#319875','^')]:
  q=shared[shared.method==method].sort_values('noise_views')
  ax[0].plot(q.noise_views,q.baseline,marker=marker,label=label,color=color,lw=1.8)
 title='(a) Six tasks, shared input pipeline'
else:
 for m,c in [('DUET',BLUE),('coem',ORANGE)]:
  q=n[n.method==m];ax[0].plot(q.noise_views,q.ACC,'o-',label=m,color=c,lw=2)
 title='(a) Six tasks, matched consensus'
ax[0].set(xlabel='Added noise views',ylabel='Mean ACC (%)',title=title,xticks=[0,1,2],ylim=(45,90));ax[0].legend(frameon=False,fontsize=8)
if len(g):
 q=g.pivot(index='dataset',columns='method',values='ACC');du=g.groupby('dataset').DUET_ACC.first().reindex(q.index);x=np.arange(len(q))
 for off,m,c in [(-.25,'MvAGC',GRAY),(0,'SMC',ORANGE),(.25,'DUET',BLUE)]:ax[1].bar(x+off,du if m=='DUET' else q[m],width=.24,label=m,color=c)
 ax[1].set(xticks=x,xticklabels=q.index,ylabel='ACC (%)',title='(b) All eight graph tasks',ylim=(0,105));ax[1].tick_params(axis='x',rotation=60);ax[1].legend(frameon=False,ncol=3,fontsize=7)
f.tight_layout();save(f,'revision_robustness')
# Replace the historical unmatched noise plot with the registered consensus comparison.
per=read('noise_matched_consensus');fig,a=plt.subplots(figsize=(3.5,2.65))
noise_names=['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia']
for method,color,label in [('DUET',BLUE,'DUET'),('coem',ORANGE,'co-EM (10-seed consensus)')]:
 q=per[(per.method==method)&per.dataset.isin(noise_names)]
 for _,v in q.groupby('dataset'):
  v=v.sort_values('noise_views');a.plot(v.noise_views,v.ACC,color=color,alpha=.16,lw=.8)
 v=q.groupby('noise_views').ACC.mean();a.plot(v.index,v.values,'o-',color=color,label=label,lw=2)
a.set(xlabel='Added Gaussian-noise views',ylabel='ACC (%)',xticks=[0,1,2],ylim=(20,103));a.legend(frameon=False,fontsize=7);fig.tight_layout();save(fig,'revision_noise_matched')
m=read('mechanisms_summary')
if len(m):
 labels={'uniform':'Uniform weights','hard':'Hard selection','seed_stability':'Seed stability','fused_centrality':'Fused centrality','silhouette':'Silhouette','lite':'DUET-lite','partition_consensus':'Partition consensus','other_view':'Exclude original view','dedup':'Deduplicate','ridge':'Initial ridge'}
 q=m[m.variant.isin(labels)].copy();x=-q.delta.to_numpy();lo=-q.ci_high.to_numpy();hi=-q.ci_low.to_numpy();fig,a=plt.subplots(figsize=(6.1,3.7));yy=np.arange(len(q));a.errorbar(x,yy,xerr=np.stack([x-lo,hi-x]),fmt='o',color=BLUE,capsize=3);a.axvline(0,color=GRAY,lw=.8);a.set(yticks=yy,yticklabels=[labels[t] for t in q.variant],xlabel='DUET − control ACC (percentage points)',title=f'Paired mechanism controls ({int(q.n.min())} completed tasks)');a.invert_yaxis();fig.tight_layout();save(fig,'revision_mechanisms')
p=read('fair_pipeline_summary')
if len(p):
 fig,a=plt.subplots(figsize=(6.2,2.8));x=np.arange(len(p));a.bar(x-.17,p.DUET_ACC,width=.32,label='DUET',color=BLUE);a.bar(x+.17,p.pipeline_ACC,width=.32,label='Same-input competitor',color=ORANGE);a.set(xticks=x,xticklabels=[f'{r.method}\n(n={r.n})' for r in p.itertuples()],ylabel='Mean ACC (%)',ylim=(0,105),title='Identical smoothed geometries and ten seeds per geometry');a.legend(frameon=False,ncol=2);fig.tight_layout();save(fig,'revision_same_pipeline')
s=read('sensitivity_coverage')
if len(s):
 fig,a=plt.subplots(figsize=(7.0,2.8));a.bar(np.arange(len(s)),s.delta_ACC,color=BLUE);a.axhline(0,color=GRAY,lw=.8);a.set(xticks=np.arange(len(s)),xticklabels=[f'{r.variant}\nn={r.n}' for r in s.itertuples()],ylabel='Change in ACC (points)',title='Sensitivity relative to matching dataset defaults');a.tick_params(axis='x',rotation=50,labelsize=8);fig.tight_layout();save(fig,'revision_sensitivity')
t=read('theory_bound_per_dataset')
if len(t):
 fig,a=plt.subplots(figsize=(6.3,2.7));a.scatter(t.regret,t.bound,s=21,color=BLUE);lim=max(t.regret.max(),t.bound.max())+1;a.plot([0,lim],[0,lim],'--',color=GRAY,lw=.8);a.set(xlabel='Actual weighted-teacher regret (points)',ylabel='Bound with hidden/proxy terms (points)',title='All 46 tasks: bound and its empirical slack');fig.tight_layout();save(fig,'revision_theory')
print('figures generated',len(list(F.glob('*.pdf'))))

# Promote the sensitivity figure to the main paper only after every registered
# task/setting is present. No changing task mixture enters these means.
s=read('sensitivity_coverage')
if len(s)==9 and (s.n==46).all():
 defaults=[json.loads(p.read_text())['mean'][0] for p in (ROOT/'DUET_results/raw/main').glob('*.json')]
 baseline=float(np.mean(defaults));lookup=s.set_index('variant').ACC.to_dict()
 panels=[(r'Temperature $\tau$', ['tau_0.03',None,'tau_0.3','tau_1.0'],['0.03','0.1','0.3','1']),
         (r'Prior weight $\lambda$', ['lam_0.1',None,'lam_10'],['0.1','1','10']),
         ('Prior neighbors', ['snn_5',None,'snn_20'],['5','10','20']),
         ('Anchor budgets / $k$', ['budgets_1',None,'budgets_1-2-5-10'],['{1}','{1,2,5}','{1,2,5,10}'])]
 fig,axes=plt.subplots(1,4,figsize=(7.1,2.15),sharey=True)
 for ax,(label,tags,ticks) in zip(axes,panels):
  yy=[baseline if tag is None else lookup[tag] for tag in tags];xx=np.arange(len(tags))
  ax.axhline(baseline,color=GRAY,lw=.8,ls='--');ax.plot(xx,yy,'o-',color=BLUE,lw=1.6,ms=4)
  pos=tags.index(None);ax.scatter([pos],[baseline],color=ORANGE,s=31,zorder=4)
  ax.set(xticks=xx,xticklabels=ticks,xlabel=label);ax.tick_params(axis='x',labelsize=7)
 axes[0].set_ylabel('Mean ACC (%)');fig.tight_layout();save(fig,'revision_sensitivity_full')
