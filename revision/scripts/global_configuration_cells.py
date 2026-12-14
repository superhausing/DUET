"""Choose a common task/configuration matrix using availability, never scores."""
import json

def identity(record,cell):
    config=dict(cell['config'])
    if record['method']=='singleview' and 'm_mult' in config and 'm' in config:
        # m is a derived dimension, not an additional hyperparameter. Keeping it
        # would incorrectly separate the same m=2k rule across class counts.
        assert config['m']==min(config['m_mult']*record['k'],record['n']-1)
        del config['m']
    return json.dumps(config,sort_keys=True)

def comparable(records, field):
    records = [r for r in records if r[field]]
    cells = [{identity(r,c): c for c in r[field]} for r in records]
    assert all(len(cells[i])==len(r[field]) for i,r in enumerate(records)), 'Configuration identity collision'
    if not cells:
        return [], [], set(), 'no available cells'
    common = set.intersection(*(set(c) for c in cells))
    if common:
        return records, cells, common, 'all tasks with any available configuration'
    # ALPC's historical single-fit cache has no identity present on all tasks.
    # Retain the identities with maximal coverage, then compare on their shared
    # tasks. This deterministic fallback consults availability alone.
    universe = set.union(*(set(c) for c in cells))
    counts = {key: sum(key in c for c in cells) for key in universe}
    candidates = {key for key in universe if counts[key] == max(counts.values())}
    retained = [i for i, c in enumerate(cells) if candidates <= c.keys()]
    return ([records[i] for i in retained], [cells[i] for i in retained], candidates,
            'maximal-coverage configuration identities; common task intersection; availability only')
