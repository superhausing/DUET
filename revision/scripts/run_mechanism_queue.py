"""Resume registered mechanism tasks with checkpoint-safe worker adoption."""
from pathlib import Path
import argparse
import concurrent.futures
import fcntl
import json
import subprocess
import sys
import time
import psutil

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/'revision/raw/mechanisms'
SCRIPT = Path(__file__).with_name('mechanisms.py').resolve()

def active_fit(name):
    for p in psutil.process_iter(['pid', 'cmdline']):
        args = p.info['cmdline'] or []
        if not any(str(SCRIPT) == a for a in args) or '--data' not in args:
            continue
        offset = int(args[args.index('--offset')+1]) if '--offset' in args else 0
        start = args.index('--data')+1
        end = next((i for i in range(start, len(args)) if args[i].startswith('--')), len(args))
        if name in args[start:end] and offset == 0:
            return p.pid
    return None

def run(name):
    result = RAW/f'{name}_s10_o0.json'
    if result.exists():
        return name, 'complete'
    locks = RAW/'_queue_locks';locks.mkdir(exist_ok=True)
    with (locks/f'{name}.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = active_fit(name)
        if current is not None:
            print(name, 'adopting running fit', current, flush=True)
        while active_fit(name) is not None:
            time.sleep(10)
        if result.exists():
            print(name, 'reused completed fit', flush=True)
            return name, 'complete'
        with (ROOT/'revision/logs'/f'mechanisms_{name}.log').open('a') as log:
            p = subprocess.run([sys.executable, str(SCRIPT), '--data', name],
                               stdout=log, stderr=subprocess.STDOUT)
        with (ROOT/'revision/logs/queue.jsonl').open('a') as out:
            out.write(json.dumps(dict(task='mechanisms', dataset=name,
                                      returncode=p.returncode, finished=time.time()))+'\n')
        print(name, p.returncode, flush=True)
        return name, p.returncode

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    assert 1 <= args.workers <= 2
    source = ROOT/'DUET_results/raw/main'
    def duration(name):
        r = json.loads((source/(name+'.json')).read_text())
        return r.get('time', r.get('t', 0))
    names = sorted((p.stem for p in source.glob('*.json')), key=duration)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for name, status in pool.map(run, names):
            print('queue', name, status, flush=True)
