"""(P1) Generalization across rooms: accuracy of the three classifiers at the test positions of each test room and the
recovery ratio rho of eq. (1) (Table III). Inputs: the per-window decisions results/d10/cm_<model>_on_<grid>_lb.json
of f_0 (classifier trained in a single other room), f_G (generated rooms) and f_E* (the room itself)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from evaluation.common import window_decisions, positions_xy, spatial_blocks, N_BOOT  # noqa: E402

# test room -> test grid, f_0 candidates (trained in another single room), f_E* (trained on the room's own training grid)
ROOMS = {'L': dict(grid='pred_lroom_d10test', f0=['rectroom_g10'], same='lroom_d10'),
         'T': dict(grid='pred_troom_d10test', f0=['rectroom_g10'], same='troom_d10'),
         'rectangular': dict(grid='pred_rectroom_d10test', f0=['lroom_d10', 'troom_d10'], same='rectroom_g10')}
LABEL = {'rectroom_g10': 'rectangular room', 'lroom_d10': 'L-shaped room', 'troom_d10': 'T-shaped room', P.CLASSIFIER: 'generated rooms'}


def accuracy(model, grid, rng, n_boot=N_BOOT):
    """accuracy over the windows of the grid, per-class recall, and 95% intervals over positions (i.i.d. and 2x2 m blocks)."""
    t, q, rx, classes = window_decisions(model, grid); ok = (t == q)
    pos = np.unique(rx); hits = np.array([ok[rx == r].sum() for r in pos], float); n = np.array([(rx == r).sum() for r in pos], float)
    draws = rng.integers(0, len(pos), (n_boot, len(pos))); acc_iid = hits[draws].sum(1) / n[draws].sum(1)
    blocks = spatial_blocks(positions_xy(grid)[pos], 2.0); ub = np.unique(blocks); members = [np.where(blocks == b)[0] for b in ub]
    acc_blk = []
    for _ in range(n_boot):
        i = np.concatenate([members[k] for k in rng.integers(0, len(ub), len(ub))]); acc_blk.append(hits[i].sum() / n[i].sum())
    out = dict(model=model, grid=grid, n_positions=int(len(pos)), n_windows=int(len(ok)), acc=100 * float(ok.mean()),
               ci_lo=100 * float(np.percentile(acc_iid, 2.5)), ci_hi=100 * float(np.percentile(acc_iid, 97.5)),
               ci_block_lo=100 * float(np.percentile(acc_blk, 2.5)), ci_block_hi=100 * float(np.percentile(acc_blk, 97.5)), n_blocks=int(len(ub)))
    for i, c in enumerate(classes):
        out[f'recall_{c}'] = 100 * float(ok[t == i].mean())
    return out


def run(seed=0):
    rng = np.random.default_rng(seed); rows, table = [], []
    for room, d in ROOMS.items():
        accs = {m: accuracy(m, d['grid'], rng) for m in d['f0'] + [P.CLASSIFIER, d['same']]}
        for m, a in accs.items():
            rows.append(dict(room=room, role='f_0' if m in d['f0'] else ('f_G' if m == P.CLASSIFIER else 'f_E*'), trained_in=LABEL[m], **a))
        aG, aE = accs[P.CLASSIFIER]['acc'], accs[d['same']]['acc']
        for m in d['f0']:
            a0 = accs[m]['acc']; table.append(dict(room=room, f0_trained_in=LABEL[m], acc_f0=a0, acc_fG=aG, acc_fE=aE, rho=(aG - a0) / (aE - a0)))
    acc = pd.DataFrame(rows); tab = pd.DataFrame(table)
    acc.to_csv(P.D10 / 'p1_accuracy.csv', index=False, float_format='%.4f'); tab.to_csv(P.D10 / 'p1_table.csv', index=False, float_format='%.4f')
    (P.D10 / 'p1_table.json').write_text(json.dumps(dict(accuracy=rows, table=table, n_boot=N_BOOT, block_m=2.0), indent=1))
    print('Table III: accuracy (%) at the test positions and recovery ratio')
    print(tab.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    return acc, tab


if __name__ == '__main__':
    run()
