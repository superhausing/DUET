"""Consistent multiplicity correction for the eight historical ablation variants."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'DUET_supplement/DUET_TPAMI_paper'
sys.path.insert(0,str(P/'scripts'))
os.environ['DUET_RAW']=str(ROOT/'DUET_results/raw')
import duetdata as d
keys=list(d.ABL)+['matched_agreement','hard_selection']
labels=['uniform weights','self-teacher only','cross-teacher only','no local prior',
        'no smoothing',r'no sparse-data rules$^\S$','matched agreement $A$','hard selection']
F=np.array([d.MAIN[n]['mean'] for n in d.NAMES])
V={key:np.array([d.ABL[key][n]['mean'] for n in d.NAMES]) for key in d.ABL}
for key,folder in [('matched_agreement','agreement_diagnostics'),('hard_selection','ablation/hard_selection')]:
    V[key]=np.array([json.loads((ROOT/'DUET_results/raw'/folder/(n+'.json')).read_text())['mean'] for n in d.NAMES])
stats={(key,i):d.compare(F[:,i],V[key][:,i]) for key in keys for i in range(3)}
rows=[]
for i,metric in enumerate(d.METRICS):
    adjusted=d.holm([stats[key,i]['p'] for key in keys])
    for key,adj in zip(keys,adjusted):
        stats[key,i]['p_holm']=float(adj)
        rows.append(dict(variant=key,metric=metric,delta_control_minus_DUET=-stats[key,i]['diff'],
                         p=stats[key,i]['p'],p_holm=float(adj),family_size=8))
with open(ROOT/'revision/tables/historical_ablation_statistics.csv','w') as f:
    writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
def stars(p):
    return r'^{***}' if p<.001 else r'^{**}' if p<.01 else r'^{*}' if p<.05 else ''
def write_table(filename,selection):
    lines=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',r'Variant & ACC & NMI & ARI & W/L \\',r'\midrule',
           'DUET (full) & '+' & '.join(f'{x:.2f}' for x in F.mean(0))+r' & \\',r'\midrule']
    for key in selection:
        cells=[f"${-stats[key,i]['diff']:+.2f}{stars(stats[key,i]['p_holm'])}$" for i in range(3)]
        row=stats[key,0]
        lines.append(labels[keys.index(key)]+' & '+' & '.join(cells)+f" & {row['w']}/{row['l']}"+r' \\')
    lines +=[r'\bottomrule',r'\end{tabular}']
    (P/'tables'/filename).write_text('% Holm over eight historical variants, separately within each metric.\n'+'\n'.join(lines)+'\n')
write_table('tab_ablation.tex',keys[:6])
write_table('S2_ablation_extra.tex',['uniform_weights','matched_agreement','hard_selection'])
correlations=[]
for group,methods in [('17 published methods',[m for m in d.METHODS if m not in ['duet','singleview']]),
                      ('all 19 entries',d.METHODS)]:
    a,_=d.matrix('free',0,methods);b,_=d.matrix('tuned',0,methods)
    correlations.append(dict(group=group,methods=methods,spearman=float(spearmanr(np.nanmean(a,0),np.nanmean(b,0)).statistic)))
(ROOT/'revision/tables/historical_ranking_correlations.json').write_text(json.dumps(correlations,indent=2))
print('Historical ablation: eight-variant Holm family; ranking correlations:',[(r['group'],r['spearman']) for r in correlations])
