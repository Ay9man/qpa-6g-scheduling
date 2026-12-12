"""v2: run 20 seeds for both scenarios, a few at a time. Skips finished runs.
Usage: python run_all_v2.py"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT, SEEDS, SCENARIOS, PARALLEL, THREADS = Path('results_v4'), range(20), ('base', 'drift'), 5, 3
HERE = Path(__file__).resolve().parent


def run(job):
    scen, s = job
    d = HERE / OUT / scen / f'seed_{s}'
    if (d / 'schedule.json').exists():
        return
    (HERE / OUT).mkdir(exist_ok=True)
    with open(HERE / OUT / f'log_{scen}_{s}.txt', 'w') as log:
        subprocess.run([sys.executable, 'run_seed_v2.py', '--seed', str(s), '--scenario', scen,
                        '--threads', str(THREADS), '--out', str(OUT)],
                       cwd=HERE, stdout=log, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(run, [(sc, s) for sc in SCENARIOS for s in SEEDS]))
    (HERE / OUT / 'ALL_DONE.txt').write_text('done\n')
