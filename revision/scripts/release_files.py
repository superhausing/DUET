"""Shared, explicit archive exclusions. Scientific predictions remain included."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRANSIENT_SUFFIXES = {'.pyc', '.aux', '.blg', '.fls', '.fdb_latexmk', '.synctex.gz'}

def excluded(relative):
    p = Path(relative)
    if any(x in {'.git', '__pycache__', '.pytest_cache'} for x in p.parts):
        return True
    if p.suffix in TRANSIENT_SUFFIXES or p.name.endswith(('.tmp', '.tmp.npz', '.run.lock')):
        return True
    # Interrupted fitting checkpoints are transient. The three fitted final
    # compression tensors are scientific inputs and remain in the release so
    # projection experiments can be repeated without training the full model.
    if '_fit_checkpoints' in p.parts:
        return True
    if p.name in {'input.mat', 'output.mat'} and any(x in p.parts for x in
            ['pipeline', 'fastmice_native_openblas', 'simplemkkm']):
        return True
    # Author example kernel is unrelated to our registered eight input tasks.
    if p.parts[:3] == ('revision', 'external', 'SimpleMKKMcodes') and p.suffix == '.mat':
        return True
    return False

def files(root=ROOT):
    for p in sorted(root.rglob('*')):
        if p.is_file() and not excluded(p.relative_to(root)):
            yield p
