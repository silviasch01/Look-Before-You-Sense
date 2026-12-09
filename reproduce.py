#!/usr/bin/env python
"""Reproduce every number, table and figure of the paper from the released intermediate results (CPU, about 2 min).
Usage (from the repository root, with the conda environment active):
    python reproduce.py                 # everything
    python reproduce.py law             # one step: law | classifiers | predict | placement | robustness | exports | figures
    python reproduce.py robustness --k  # also recompute the sensitivity to k and N (about 10 min, from the cached per-trajectory energies)
A log goes to log/reproduce.log.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
STEPS = ['law', 'classifiers', 'predict', 'placement', 'robustness', 'exports', 'figures']


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; steps = args or STEPS; k_full = '--k' in sys.argv
    (ROOT / 'log').mkdir(exist_ok=True); t0 = time.time()
    for s in steps:
        print(f'\n=== {s} ===', flush=True); t1 = time.time()
        if s == 'law':
            from law import calibration; calibration.run()
        elif s == 'classifiers':
            from evaluation import classifiers; classifiers.run()
        elif s == 'predict':
            from evaluation import predict; predict.run()
        elif s == 'placement':
            from evaluation import placement; placement.run()
        elif s == 'robustness':
            from evaluation import robustness; robustness.run(k_full=k_full)
        elif s == 'exports':
            from evaluation import exports; exports.run()
        elif s == 'figures':
            import subprocess; subprocess.run([sys.executable, str(ROOT / 'results' / 'make_figures.py')], check=True)
        else:
            raise SystemExit(f'unknown step {s}; choose among {STEPS}')
        print(f'=== {s} done in {(time.time() - t1) / 60:.1f} min', flush=True)
    print(f'\nall done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
