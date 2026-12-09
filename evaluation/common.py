"""Metrics shared by the evaluation modules."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402

N_BOOT = 2000


def spearman(a, b):
    return float(stats.spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else float('nan')


def metrics(pred, meas, boot=True, n_boot=N_BOOT, seed=0):
    """(P2) metrics of a prediction against the reference, in points: bias, RMSE, within-10 fraction (%), Spearman
    correlation; with 95% bootstrap intervals over positions (i.i.d. resampling)."""
    pred = np.asarray(pred, float); meas = np.asarray(meas, float); e = 100 * (pred - meas)
    r = dict(bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), within10=float(100 * (np.abs(e) <= 10).mean()), spearman=spearman(pred, meas))
    if boot:
        rng = np.random.default_rng(seed); n = len(e); bs = {k: [] for k in ('bias', 'rmse', 'spearman')}
        for _ in range(n_boot):
            i = rng.integers(0, n, n); bs['bias'].append(e[i].mean()); bs['rmse'].append(np.sqrt((e[i] ** 2).mean())); bs['spearman'].append(spearman(pred[i], meas[i]))
        for k, v in bs.items():
            r[k + '_lo'], r[k + '_hi'] = (float(x) for x in np.nanpercentile(v, [2.5, 97.5]))
    return r


def spatial_blocks(xy, size=2.0):
    """block index of each position on a square lattice of `size` metres (for the paired block bootstrap)."""
    xy = np.asarray(xy, float); ij = np.floor((xy - xy.min(0)) / size).astype(int)
    _, blocks = np.unique(ij, axis=0, return_inverse=True)
    return blocks.ravel()


def paired_block_bootstrap(pred_a, pred_b, meas, xy, block=2.0, n_rmse=5000, n_spearman=2000, seed=0):
    """Paired spatial-block bootstrap (Sec. V-C): blocks of positions are resampled with replacement and the RMSE and
    Spearman correlation of both predictors are computed on the same resample. Returns the 95% intervals of
    (baseline - ours) for the RMSE and of (ours - baseline) for the Spearman correlation, and whether each excludes 0,
    i.e. whether the baseline is significantly worse."""
    pa, pb, m = (np.asarray(v, float) for v in (pred_a, pred_b, meas)); blocks = spatial_blocks(xy, block); ub = np.unique(blocks); nb = len(ub)
    members = [np.where(blocks == b)[0] for b in ub]; rng = np.random.default_rng(seed)

    def resample():
        return np.concatenate([members[i] for i in rng.integers(0, nb, nb)])
    d_rmse = []
    for _ in range(n_rmse):
        i = resample(); d_rmse.append(100 * (np.sqrt(np.mean((pb[i] - m[i]) ** 2)) - np.sqrt(np.mean((pa[i] - m[i]) ** 2))))
    d_sp = []
    for _ in range(n_spearman):
        i = resample(); d_sp.append(spearman(pa[i], m[i]) - spearman(pb[i], m[i]))
    lo_r, hi_r = np.percentile(d_rmse, [2.5, 97.5]); lo_s, hi_s = np.nanpercentile(d_sp, [2.5, 97.5])
    return dict(n_blocks=int(nb), rmse_diff_lo=float(lo_r), rmse_diff_hi=float(hi_r), rmse_worse=bool(lo_r > 0),
                spearman_diff_lo=float(lo_s), spearman_diff_hi=float(hi_s), spearman_worse=bool(lo_s > 0))


def variant_order(n):
    """row of each trajectory index in an npz: the windows of a class are stored in lexicographic order of their file
    names (v0, v1, v10, ..., v19, v2, v20, ...). Returns the list of trajectory indices in storage order."""
    return sorted(range(n), key=lambda i: f'H_activity_v{i}.csv')


def window_decisions(model, grid):
    """per-window decisions of a classifier on a grid: arrays true, pred (class indices), rx, and the class list."""
    j = P.load_cm(model, grid); w = j['windows']; classes = j['confusion']['classes']
    t = np.array(w['true']); q = np.array(w['pred'])
    if t.dtype.kind in 'US':
        t = np.array([classes.index(x) for x in t]); q = np.array([classes.index(x) for x in q])
    return t, q, np.array(w['rx']), classes


def positions_xy(grid):
    """(x, y) of the receiver positions of a grid, indexed by rx."""
    return np.array(P.room_spec(grid)['rx'])[:, :2]
