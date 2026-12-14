"""Paired clean/noisy mechanism effects and matching modern-baseline subsets."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,pandas as pd,numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'revision';p=pd.read_csv(R/'tables/noise_weighting_per_dataset.csv');names=['MSRCv1','BBCSport','Handwritten','COIL20','NGs','Wikipedia'];rows=[]
for name in names:
 for var,folder in [('base','main'),('uniform','ablation/uniform_weights')]:
  a=json.loads((ROOT/'DUET_results/raw'/folder/(name+'.json')).read_text());rows.append(dict(dataset=name,noise_views=0,variant=var,ACC=a['mean'][0]))
rows+=p[p.variant.isin(['base','uniform'])][['dataset','noise_views','variant','ACC']].to_dict('records');df=pd.DataFrame(rows);df.to_csv(R/'tables/noise_weighting_clean_and_noisy.csv',index=False);effects=[]
for c in [0,1,2]:
 q=df[df.noise_views==c].pivot(index='dataset',columns='variant',values='ACC');v=(q.base-q.uniform).to_numpy();rng=np.random.default_rng(20261129);bs=rng.choice(v,(10000,len(v))).mean(1)
 effects.append(dict(noise_views=c,n=len(v),DUET_ACC=q.base.mean(),uniform_ACC=q.uniform.mean(),delta=v.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),wins=sum(v>.05),ties=sum(abs(v)<=.05),losses=sum(v<-.05),p=wilcoxon(v).pvalue))
pd.DataFrame(effects).to_csv(R/'tables/noise_weighting_summary.csv',index=False)
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(1,2,figsize=(7.8,3.0));e=pd.DataFrame(effects)
for var,label,color in [('base','Agreement weights','#1264A3'),('uniform','Uniform weights','#D87828')]:
 q=df[df.variant==var].groupby('noise_views').ACC.mean();ax[0].plot(q.index,q.values,'o-',label=label,color=color,lw=2)
ax[0].set(xlabel='Added Gaussian-noise views',ylabel='Mean ACC (%)',xticks=[0,1,2],title='Same six tasks and fitted embeddings');ax[0].legend(frameon=False,fontsize=8)
ax[1].bar(e.noise_views,e.delta,color='#1264A3',width=.5);ax[1].errorbar(e.noise_views,e.delta,yerr=np.stack([e.delta-e.ci_low,e.ci_high-e.delta]),fmt='none',ecolor='#344450',capsize=4);ax[1].axhline(0,color='#586471',lw=.8);ax[1].set(xlabel='Added Gaussian-noise views',ylabel='Agreement − uniform ACC (points)',xticks=[0,1,2],title='Paired gain and bootstrap interval');f.tight_layout();f.savefig(R/'figures/revision_noise_weights.pdf',bbox_inches='tight');f.savefig(R/'figures/revision_noise_weights.png',dpi=180,bbox_inches='tight');plt.close(f)
print(pd.DataFrame(effects).round(3).to_string(index=False))
