"""Run all seeds, a few at a time. Skips seeds that already finished. Usage: python run_all.py"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT, SEEDS, PARALLEL, THREADS = Path('results_v2'), range(20), 5, 3
HERE = Path(__file__).resolve().parent


def run(s):
    if (HERE / OUT / f'seed_{s}' / 'schedule.json').exists():
        return
    (HERE / OUT).mkdir(exist_ok=True)
    with open(HERE / OUT / f'log_{s}.txt', 'w') as log:
        subprocess.run([sys.executable, 'run_seed.py', '--seed', str(s), '--threads', str(THREADS),
                        '--out', str(OUT)], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(run, SEEDS))
    (HERE / OUT / 'ALL_DONE.txt').write_text('done\n')
