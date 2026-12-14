"""Complete the CIFAR10 SCMVC control under a separately registered longer cap.

The primary 900-second experiment and its failures remain unchanged. This
follow-up uses the same inputs, training function, settings, seeds and consensus;
only the per-fit resource cap becomes 1,800 seconds. Existing successful primary
fits are reused without selecting by score. No outputs enter the primary table.
"""
from pathlib import Path
import argparse, hashlib, json, os, signal, time
from queue_dependency import wait_for_process

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'revision'
DEST = R / 'raw/scmvc_budget_completion/CIFAR10'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--after-pid', type=int)
    a = ap.parse_args()
    wait_for_process(a.after_pid, 'finalize_after_fits.py')
    import pipeline_controls as core
    from gpu_memory_guard import wait_for_memory, preprocessing_budget
    np, torch = core.np, core.torch
    registry = json.loads((DEST / 'REGISTERED.json').read_text())
    assert registry['budget_seconds_per_fit'] == 1800
    for item in registry['sources']:
        assert sha(ROOT / item['path']) == item['sha256'], item['path']
    if (DEST / 'summary.json').exists():
        return
    primary = R / 'raw/pipeline/scmvc/CIFAR10'
    started = time.time()
    views, y = core.load('CIFAR10')
    wait_for_memory(preprocessing_budget(views), 'CIFAR10 SCMVC extended resource cap')
    model = core.DUET()
    pv, _ = model.pseudo_views(views)
    v, k = len(views), int(y.max() + 1)
    labels, geometries, durations, records = [], [], [], []

    def timeout(signum, frame):
        raise TimeoutError('1800 second supplementary per-fit budget exceeded')

    for gi, geometry in enumerate(model.geometries):
        xs = pv[gi * v:(gi + 1) * v]
        duplicate = next((model.geometries[j] for j in range(gi)
                          if all(torch.equal(x, z) for x, z in
                                 zip(xs, pv[j * v:(j + 1) * v]))), None)
        group = []
        for seed in range(10):
            target = DEST / f'{geometry}_s{seed}.npz'
            source = primary / target.name
            if not target.exists() and source.exists():
                with np.load(source) as z:
                    np.savez_compressed(target, L=z['L'], elapsed=0.,
                                        original_fit_seconds=float(z['elapsed']),
                                        reused_primary=source.name,
                                        source_sha256=sha(source))
            if not target.exists() and duplicate is not None:
                source = DEST / f'{duplicate}_s{seed}.npz'
                with np.load(source) as z:
                    np.savez_compressed(target, L=z['L'], elapsed=0.,
                                        reused_from=source.name,
                                        original_fit_seconds=float(z['elapsed']))
            if not target.exists():
                start = time.time()
                signal.signal(signal.SIGALRM, timeout)
                signal.alarm(1800)
                try:
                    lab, _ = core.deep_mvc.run_scmvc(
                        xs, k, seed, dict(core.deep_mvc.DEFAULTS['scmvc']))
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    elapsed = time.time() - start
                    temporary = target.with_suffix('.partial.npz')
                    np.savez_compressed(temporary, L=np.asarray(lab, dtype='int16'),
                                        elapsed=elapsed, budget_seconds_per_fit=1800)
                    temporary.replace(target)
                except Exception as exc:
                    target.with_suffix('.error.json').write_text(json.dumps(
                        dict(error=repr(exc), elapsed=time.time() - start), indent=2))
                    raise
                finally:
                    signal.alarm(0)
            with np.load(target) as z:
                lab, elapsed = z['L'], float(z['elapsed'])
                reuse = ('primary successful fit' if 'reused_primary' in z else
                         'identical-input geometry' if 'reused_from' in z else 'new fit')
                records.append(dict(geometry=geometry, seed=seed, reuse=reuse,
                                    seconds=elapsed))
            group.append(lab)
            labels.append(lab)
            durations.append(elapsed)
            print('CIFAR10', geometry, seed, reuse, round(elapsed, 2), flush=True)
        pred = core.coassoc(group, k)
        geometries.append(dict(geometry=geometry, consensus=core.metrics(y, pred),
                               single_mean=np.mean([core.metrics(y, q) for q in group], 0).tolist()))
    consensus = core.coassoc(labels, k)
    np.savez_compressed(DEST / 'predictions.npz', L=np.asarray(labels, dtype='int16'),
                        consensus=consensus.astype('int16'), y=y)
    result = dict(dataset='CIFAR10', method='scmvc', seeds=list(range(10)),
                  geometries=geometries, uniform_consensus=core.metrics(y, consensus),
                  seconds=time.time() - started, fit_seconds=durations, execution=records,
                  budget_seconds_per_fit=1800, primary_budget_seconds_per_fit=900,
                  scope='Post hoc resource-completion follow-up; primary 900-second result remains unavailable.',
                  settings=dict(core.deep_mvc.DEFAULTS['scmvc']),
                  input='Identical DUET smoothed pseudo-views; all 40 geometry/seed slots retained.')
    (DEST / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Completed supplementary CIFAR10 control', result['uniform_consensus'], flush=True)

if __name__ == '__main__':
    main()
