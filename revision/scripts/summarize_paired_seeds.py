"""Paired seed-block differences; tasks, not readouts, are the statistical units."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'revision'
RAW = R/'raw'
NAMES = ['BBCSport', 'Cora', 'Wikipedia', 'Dermatology', 'CCV', 'MSRCv1']
offsets = [0, 100, 200]
rows = []
for method in ['coem', 'cvsp']:
    for name in NAMES:
        paths = [(RAW/'mechanisms'/f'{name}_s10_o{o}.json',
                  (RAW/'pipeline' if o == 0 else RAW/'paired_seed_blocks'/f'block_{o}')/method/name/'summary.json')
                 for o in offsets]
        if not all(a.exists() and b.exists() for a, b in paths):
            continue
        for offset, (a, b) in zip(offsets, paths):
            duet = json.loads(a.read_text())['metrics']['base']['mean']
            result = json.loads(b.read_text())
            assert result['seeds'] == list(range(offset, offset+10))
            for j, metric in enumerate(['ACC', 'NMI', 'ARI']):
                value = result['uniform_consensus'][j]
                rows.append(dict(method=method, dataset=name, offset=offset, metric=metric,
                                 DUET=duet[j], competitor=value, delta=duet[j]-value))
if rows:
    df = pd.DataFrame(rows)
    df.to_csv(R/'tables/paired_seed_blocks.csv', index=False)
    per_task = df.groupby(['method', 'dataset', 'metric']).agg(
        blocks=('offset', 'size'), DUET=('DUET', 'mean'), competitor=('competitor', 'mean'),
        delta=('delta', 'mean'), block_difference_std=('delta', 'std'),
        minimum_difference=('delta', 'min'), maximum_difference=('delta', 'max')).reset_index()
    per_task.to_csv(R/'tables/paired_seed_tasks.csv', index=False)
    summary = []
    for (method, metric), q in df.groupby(['method', 'metric']):
        matrix = q.pivot(index='dataset', columns='offset', values='delta')[offsets].to_numpy()
        n = len(matrix)
        rng = np.random.default_rng(20261129)
        task_index = rng.integers(n, size=(10000, n))
        task_bootstrap = matrix.mean(1)[task_index].mean(1)
        block_index = rng.integers(3, size=(10000, n, 3))
        hierarchical = matrix[task_index[..., None], block_index].mean((1, 2))
        summary.append(dict(method=method, metric=metric, n=n, blocks=3,
                            DUET=q.DUET.mean(), competitor=q.competitor.mean(), delta=matrix.mean(),
                            block_mean_difference_std=matrix.mean(0).std(ddof=1),
                            task_ci_low=np.quantile(task_bootstrap, .025),
                            task_ci_high=np.quantile(task_bootstrap, .975),
                            hierarchical_ci_low=np.quantile(hierarchical, .025),
                            hierarchical_ci_high=np.quantile(hierarchical, .975)))
    pd.DataFrame(summary).to_csv(R/'tables/paired_seed_summary.csv', index=False)
print('Paired seed-block metric records:', len(rows))
