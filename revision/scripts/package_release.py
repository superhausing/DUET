"""Freeze a completed revision, hash every payload, build and CRC-check a ZIP64 archive."""
from pathlib import Path
import argparse, hashlib, json, os, time, zipfile
import psutil
from release_files import ROOT, files

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def completion():
    state = json.loads((ROOT/'revision/STATUS.json').read_text())
    missing = []
    pairs = [('mechanism_datasets', 'mechanism_target'),
             ('global_seed_datasets', 'global_seed_target'),
             ('sensitivity_cells', 'sensitivity_target'),
             ('cvsp_oracle_refit_datasets', 'cvsp_refit_target'),
             ('shared_nuisance_conditions', 'shared_nuisance_target'),
             ('noise_weighting_conditions', 'noise_weighting_target'),
             ('ann_conditions', 'ann_target'), ('compression_datasets', 'compression_target'),
             ('mvcan_noise_conditions', 'mvcan_target'),
             ('simplemkkm_datasets', 'simplemkkm_target')]
    pairs.append(('noise_same_pipeline_conditions','noise_same_pipeline_target'))
    pairs.append(('compression_stability_datasets','compression_stability_target'))
    pairs.append(('paired_seed_conditions', 'paired_seed_target'))
    pairs.append(('comic_known_k_datasets', 'comic_known_k_target'))
    for key, target in pairs:
        if state[key] != state[target]:
            missing.append(f'{key}: {state[key]}/{state[target]}')
    names = [p.stem for p in (ROOT/'DUET_results/raw/main').glob('*.json')]
    # A recorded failure is an attempted experiment, never a fabricated score.
    # These must be disclosed by the accompanying coverage table.
    for sub in ['pipeline/coem', 'pipeline/cvsp', 'pipeline/fastmice',
                'pipeline/scmvc', 'cvsp_matched_budgets', 'fastmice_native_openblas']:
        for name in names:
            d = ROOT/'revision/raw'/sub/name
            if not (d/'summary.json').exists() and not list(d.glob('*.error.json')):
                missing.append(f'{sub}/{name}: neither result nor failure record')
    for tag in ['SMVSC', 'FPMVS_author_graph', 'FPMVS_equation_port', 'EMVGC_LG',
                'FastMICE', 'LMVSC', 'UDBGL', 'ALPC', 'RCAGL', 'FMVACC', 'FDAGF_paper_grid']:
        if not (ROOT/'revision/raw/published_calibration'/tag/'summary.json').exists():
            missing.append(f'published_calibration/{tag}')
    for name in ['VALIDATION.json', 'PORTABILITY.json']:
        p = ROOT/'revision'/name
        z = json.loads(p.read_text()) if p.exists() else {}
        if not z or z.get('errors') or z.get('passed') is False:
            missing.append(f'{name}: not successfully verified')
    extension = ROOT/'revision/raw/scmvc_budget_completion/CIFAR10'
    if (extension/'REGISTERED.json').exists() and not (extension/'summary.json').exists():
        missing.append('SCMVC CIFAR10 extended-budget completion: still pending')
    # A final snapshot must not race with queued experiment writers.
    for p in psutil.process_iter(['pid', 'name', 'cmdline']):
        if p.pid == os.getpid() or not (p.info['name'] or '').startswith('python'):
            continue
        args = p.info['cmdline'] or []
        if any('revision/scripts/' in a and not a.endswith('package_release.py') for a in args):
            missing.append(f'worker still active: PID {p.pid}')
    return state, missing

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT.parent/(ROOT.name+'_complete.zip'))
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    state, missing = completion()
    if missing:
        print('\n'.join(missing))
        raise SystemExit(1)
    if a.check_only:
        print('Completion and validation checks passed.')
        return
    output = a.output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError('Archive must be outside the source tree.')
    if output.exists():
        raise FileExistsError(output)
    manifest = ROOT/'revision/ARTIFACT_MANIFEST.json'
    payload = [p for p in files() if p != manifest]
    rows = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=digest(p))
            for p in payload]
    manifest.write_text(json.dumps(dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                       status=state, files=rows,
                                       exclusions='revision/scripts/release_files.py'), indent=1))
    temporary = output.with_suffix(output.suffix+'.partial')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as z:
        for p in [*payload, manifest]:
            # NPZ and PDFs are already compressed.
            kind = zipfile.ZIP_STORED if p.suffix in {'.npz', '.pdf', '.png', '.jpg', '.gz'} else zipfile.ZIP_DEFLATED
            z.write(p, str(Path(ROOT.name)/p.relative_to(ROOT)), compress_type=kind)
    with zipfile.ZipFile(temporary) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError('Archive CRC failed: '+bad)
    temporary.replace(output)
    sha = digest(output)
    output.with_suffix(output.suffix+'.sha256').write_text(sha+'  '+output.name+'\n')
    print(json.dumps(dict(archive=str(output), bytes=output.stat().st_size,
                          sha256=sha, files=len(payload)+1, crc_check='passed'), indent=2))

if __name__ == '__main__':
    main()
