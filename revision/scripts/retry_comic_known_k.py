"""Retry only incomplete COMIC readouts after the calibration CPU worker exits."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time
import psutil
from queue_dependency import wait_for_process

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'revision/raw/comic_known_k'
parser = argparse.ArgumentParser()
parser.add_argument('--after-pid', type=int)
parser.add_argument('--max-octave-workers',type=int)
args = parser.parse_args()
wait_for_process(args.after_pid, 'fdagf_paper_calibration.py')
if args.max_octave_workers is not None:
    while True:
        active=[p.pid for p in psutil.process_iter(['name','cmdline'])
                if 'octave' in (p.info['name'] or '') and str(ROOT) in ' '.join(p.info['cmdline'] or [])]
        if len(active)<=args.max_octave_workers:break
        time.sleep(15)
for p in OUT.glob('*.json'):
    result = json.loads(p.read_text())
    if result.get('status') != 'failed':
        continue
    dest = ROOT/'implementation_history/comic_known_k'/str(time.time_ns())
    dest.mkdir(parents=True)
    for source in [p, p.with_suffix('.log')]:
        if source.exists():
            shutil.move(str(source), str(dest/source.name))
    (dest/'RETRY.json').write_text(json.dumps(dict(
        reason='Retry after registered CPU contention gate; same seed, inputs, fit constants and 900-second fit limit.',
        max_octave_workers=args.max_octave_workers,
        original_result=result,
        selection='Only recorded failures are retried. Completed scores are never selected or replaced.'), indent=2)+'\n')
subprocess.run([sys.executable, str(Path(__file__).with_name('comic_known_k_control.py'))],
               check=True, cwd=ROOT)
