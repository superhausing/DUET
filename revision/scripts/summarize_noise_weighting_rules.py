"""All registered fusion controls on the same six clean/noisy task pairs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'revision'
NAMES = ['MSRCv1', 'BBCSport', 'Handwritten', 'COIL20', 'NGs', 'Wikipedia']
VARIANTS = ['base', 'uniform', 'hard', 'seed_stability', 'fused_centrality',
            'silhouette', 'partition_consensus', 'lite']
rows = []
geometry_rows = []
for name in NAMES:
    for count in [0, 1, 2]:
        p = (R/'raw/mechanisms'/f'{name}_s10_o0.json' if count == 0 else
             R/'raw/noise_weighting'/f'{name}_noise{count}_s10_o0.json')
        result = json.loads(p.read_text())
        weight = np.asarray(result['weights']['base'])
        for g, geometry in enumerate(['zs', 'zu', 'ru', 'auto']):
            cert = [r for r in result['cert'] if r['mode'] == 'base' and r['geometry'] == g]
            geometry_rows.append(dict(dataset=name, noise_views=count, geometry=geometry,
                                      mean_weight=weight[:, g].mean(),
                                      mean_teacher_NMI=np.mean([r['NMI'] for r in cert]),
                                      mean_teacher_ACC=100*np.mean([r['R'] for r in cert]),
                                      mean_matched_agreement=np.mean([r['A'] for r in cert])))
        for variant in VARIANTS:
            for j, metric in enumerate(['ACC', 'NMI', 'ARI']):
                value = result['metrics'][variant]['mean'][j]
                rows.append(dict(dataset=name, noise_views=count, variant=variant,
                                 metric=metric, value=value,
                                 DUET=result['metrics']['base']['mean'][j],
                                 delta=result['metrics']['base']['mean'][j]-value))
df = pd.DataFrame(rows)
df.to_csv(R/'tables/noise_all_controls_tasks.csv', index=False)
summary = []
for (count, variant, metric), q in df.groupby(['noise_views', 'variant', 'metric']):
    delta = q.delta.to_numpy()
    rng = np.random.default_rng(20261129)
    bs = rng.choice(delta, (10000, len(delta))).mean(1)
    summary.append(dict(noise_views=count, variant=variant, metric=metric, n=len(q),
                        DUET=q.DUET.mean(), comparator=q.value.mean(), delta=delta.mean(),
                        ci_low=np.quantile(bs, .025), ci_high=np.quantile(bs, .975),
                        wins=sum(delta > .05), ties=sum(abs(delta) <= .05),
                        losses=sum(delta < -.05),
                        p=wilcoxon(delta).pvalue if np.any(delta) else 1.))
out = pd.DataFrame(summary)
out['p_holm'] = np.nan
# Each metric is one family: seven controls across three corruption levels.
for metric in ['ACC', 'NMI', 'ARI']:
    idx = out.index[(out.metric == metric) & (out.variant != 'base')]
    ordered = out.loc[idx].sort_values('p')
    corrected = np.minimum(1, np.maximum.accumulate(
        ordered.p.to_numpy()*np.arange(len(ordered), 0, -1)))
    out.loc[ordered.index, 'p_holm'] = corrected
out.to_csv(R/'tables/noise_all_controls_summary.csv', index=False)
# Paired change in the fusion advantage relative to each task's clean input.
# This descriptive follow-up retains every registered control and metric.
contrasts=[]
for (variant,metric),q in df[df.variant!='base'].groupby(['variant','metric']):
    paired=q.pivot(index='dataset',columns='noise_views',values='delta')
    assert set(paired.index)==set(NAMES) and not paired.isna().any().any()
    for count in [1,2]:
        for name,row in paired.iterrows():
            contrasts.append(dict(dataset=name,variant=variant,metric=metric,noise_views=count,
                                  clean_gain=row[0],noisy_gain=row[count],
                                  change_in_gain=row[count]-row[0]))
contrast=pd.DataFrame(contrasts)
contrast.to_csv(R/'tables/noise_weighting_interaction_tasks.csv',index=False)
interaction=[]
for (variant,metric,count),q in contrast.groupby(['variant','metric','noise_views']):
    values=q.change_in_gain.to_numpy()
    draws=np.random.default_rng(20261129).choice(values,(10000,len(values))).mean(1)
    interaction.append(dict(variant=variant,metric=metric,noise_views=count,n=len(q),
                            clean_gain=q.clean_gain.mean(),noisy_gain=q.noisy_gain.mean(),
                            change_in_gain=values.mean(),ci_low=np.quantile(draws,.025),
                            ci_high=np.quantile(draws,.975),
                            p=wilcoxon(values).pvalue if np.any(values) else 1.))
interaction=pd.DataFrame(interaction)
for metric in ['ACC','NMI','ARI']:
    ordered=interaction[interaction.metric==metric].sort_values('p')
    interaction.loc[ordered.index,'p_holm']=np.minimum(1,np.maximum.accumulate(
        ordered.p.to_numpy()*np.arange(len(ordered),0,-1)))
interaction.to_csv(R/'tables/noise_weighting_interactions.csv',index=False)
geometry = pd.DataFrame(geometry_rows)
geometry.to_csv(R/'tables/noise_geometry_response.csv', index=False)
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 3, figsize=(9, 4.8), sharex=True, sharey=True)
for ax, name in zip(axes.flat, NAMES):
    q = geometry[geometry.dataset == name]
    for g, label, color, marker in [('zs', r'$g_{zs}$', '#1764A0', 'o'),
                                   ('zu', r'$g_{zu}$', '#E38428', 's'),
                                   ('ru', r'$g_{ru}$', '#319875', '^'),
                                   ('auto', r'$g_{auto}$', '#9565AB', 'x')]:
        v = q[q.geometry == g].sort_values('noise_views')
        ax.plot(v.noise_views, v.mean_weight, marker=marker, label=label, color=color,
                lw=1.8, ls='--' if g == 'auto' else '-')
    ax.set(title=name, xticks=[0, 1, 2], ylim=(0, 1))
    ax.axhline(.25, color='#888888', lw=.7, ls=':', zorder=0)
for ax in axes[1]: ax.set_xlabel('Added Gaussian-noise views')
for ax in axes[:, 0]: ax.set_ylabel('Mean geometry weight')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False,
           bbox_to_anchor=(.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, .95))
for ext in ['pdf', 'png']:
    fig.savefig(R/'figures'/('revision_noise_geometry_response.'+ext), dpi=180,
                bbox_inches='tight')
plt.close(fig)
print('Noise fusion controls:', len(NAMES), 'tasks,', len(VARIANTS),
      'variants, three corruption levels; all task-level results retained.')
