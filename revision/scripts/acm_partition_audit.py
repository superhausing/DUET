"""Resolve the repeated ACM score using the archived predictions themselves."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'revision'
y = np.load(ROOT/'data/npz/ACM.npz')['y']
group = {}
for p in sorted((R/'raw/protocol').glob('*__ACM.json')):
    record = json.loads(p.read_text())
    default = record.get('default_index', -1)
    row = next((c for c in record['grid_consensus'] if c['index'] == default), None)
    if row is not None and abs(row['metrics'][0] - 64.82644628099173) < 1e-10:
        group[record['method']] = np.load(p.with_suffix('.npz'))[f'consensus_{default}']

def canonical(labels):
    mapping = {}
    return np.array([mapping.setdefault(int(x), len(mapping)) for x in labels], dtype='<i4')

reference = canonical(next(iter(group.values())))
assert len(group) == 9
assert all(np.array_equal(canonical(v), reference) for v in group.values())
contingency = np.zeros((int(y.max())+1, int(reference.max())+1), dtype=int)
np.add.at(contingency, (y, reference), 1)
rows, cols = linear_sum_assignment(-contingency)
matched = int(contingency[rows, cols].sum())
result = dict(dataset='ACM', samples=len(y), methods=sorted(group),
              identical_partitions_up_to_label_permutation=True,
              canonical_partition_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
              minimum_pairwise_NMI=min(normalized_mutual_info_score(a, b)
                                        for a, b in itertools.combinations(group.values(), 2)),
              cluster_sizes=np.bincount(reference).tolist(),
              true_class_sizes=np.bincount(y).tolist(),
              contingency_rows_true_columns_canonical=contingency.tolist(),
              optimally_matched_samples=matched, ACC=100*matched/len(y),
              majority_percent=100*np.bincount(y).max()/len(y),
              interpretation='Nine default-consensus methods produce exactly the same nontrivial three-cluster partition. The repeated score is not a majority-class collapse. This output audit does not identify a unique causal mechanism for convergence.')
(R/'tables/ACM_partition_diagnosis.json').write_text(json.dumps(result, indent=2)+'\n')
print('ACM:', len(group), 'identical partitions;', matched, '/', len(y), 'matched samples')
