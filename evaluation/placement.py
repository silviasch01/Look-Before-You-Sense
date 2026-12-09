"""(P3) Receiver placement from the predictions of P2 (results/d10/p2_positions_full.csv), Fig. 4.

  R_K   eq. (8)/(18): regret of the best-predicted among K candidates, averaged over all sets of K positions, in closed
        form from the order statistics; ties in the prediction are averaged exactly (each tied position takes the
        mean weight of its rank block).
  R(m)  eq. (9): regret after m verification measurements taken in decreasing order of prediction (ties broken at
        random, 200 draws); the random baseline is the exact expectation of the best of m random positions.
  noisy measurements: each measurement is drawn class by class from binomial distributions with the per-class recalls
        of the position, for sessions of 175, 70 and 35 windows in the class proportions of the reference.
Outputs: results/d10/placement_regret.csv, placement_regret_m.csv, placement_noisy.csv, placement_regret.json.
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from paths import ACTS, N_WINDOWS, N_REF  # noqa: E402

PRED = [('pred_ours', 'ray-traced SSNR (ours)'), ('pred_analytic', 'free-space SSNR'), ('pred_direct', 'direct estimate'), ('pred_link', 'link SNR'), ('random', 'random')]
ROOM_ORDER = ['rectangular', 'L', 'T']


def w_best(n, K):
    """w[j] = probability that the position of rank j (0 = lowest) is the best of a random set of K among n."""
    return np.array([comb(j, K - 1) / comb(n, K) for j in range(n)])


def regret_K(acc, pred, K=10):
    """eq. (18); pred = None gives the random choice."""
    n = len(acc); w = w_best(n, K); best = float(np.sum(w * np.sort(acc)))
    if pred is None:
        return best - float(acc.mean())
    wq = np.zeros(n)
    for v in np.unique(pred):
        idx = np.where(pred == v)[0]; lo = int((pred < v).sum()); wq[idx] = w[lo:lo + len(idx)].mean()
    return best - float(np.sum(acc * wq))


def regret_m(acc, pred, ms, rng, n_tie=200):
    """eq. (9) for every m in ms; pred = None gives the random order (exact expectation)."""
    n = len(acc); top = acc.max()
    if pred is None:
        return [top - float(np.sum(w_best(n, m) * np.sort(acc))) for m in ms]
    out = np.zeros(len(ms))
    for _ in range(n_tie):
        order = np.argsort(-(pred + rng.uniform(0, 1e-9, n))); cm = np.maximum.accumulate(acc[order]); out += np.array([top - cm[m - 1] for m in ms])
    return list(out / n_tie)


def per_class_recall(grid, rxs):
    """recall per class and position of f_G in the reference (for the noisy measurements)."""
    j = P.load_cm(P.CLASSIFIER, grid); w = j['windows']; classes = j['confusion']['classes']
    t = np.array(w['true']); q = np.array(w['pred']); rx = np.array(w['rx']); out = {}
    for r in rxs:
        out[int(r)] = {c: float((q[(rx == r) & (t == i)] == i).mean()) for i, c in enumerate(classes)}
    return out


def noisy_search(pos, sessions=(175, 70, 35), ms=range(1, 11), n_rep=4000, seed=0):
    """R(m) when each measurement is a binomial draw of a session of n windows (class proportions of the reference)."""
    rng = np.random.default_rng(seed); rows = []
    for room, g in pos.groupby('room', sort=False):
        rec = {}
        for grid, gg in g.groupby('grid'):
            rec.update({(grid, r): v for r, v in per_class_recall(grid, gg.rx.values).items()})
        R = np.array([[rec[(grid, r)][c] for c in ACTS] for grid, r in zip(g.grid, g.rx)])   # (n_pos, classes)
        acc = 100 * g.acc_ref.values; top = acc.max(); n_pos = len(acc)
        for n_sess in sessions:
            n_c = np.array([round(n_sess * N_WINDOWS[c] / N_REF) for c in ACTS])
            meas = rng.binomial(n_c[None, None, :], R[None, :, :], size=(n_rep, n_pos, len(ACTS))).sum(2) / n_c.sum()   # (rep, pos)
            for col, name in PRED:
                if col == 'random':
                    orders = np.array([rng.permutation(n_pos) for _ in range(n_rep)])
                else:
                    orders = np.tile(np.argsort(-(g[col].values + rng.uniform(0, 1e-9, n_pos))), (n_rep, 1))
                for m in ms:
                    first = orders[:, :m]; mi = meas[np.arange(n_rep)[:, None], first]
                    chosen = first[np.arange(n_rep), mi.argmax(1)]; rows.append(dict(room=room, predictor=name, session_windows=n_sess, m=m, regret=float((top - acc[chosen]).mean())))
    return pd.DataFrame(rows)


def run(K=10, seed=0):
    d = pd.read_csv(P.D10 / 'p2_positions_full.csv'); rng = np.random.default_rng(seed); ms = list(range(1, 11)); rows, rows_m, out = [], [], {}
    for room in ROOM_ORDER:
        g = d[d.room == room]; acc = 100 * g.acc_ref.values; out[room] = {}
        for col, name in PRED:
            pred = None if col == 'random' else 100 * g[col].values
            rk = regret_K(acc, pred, K); rm = regret_m(acc, pred, ms, rng)
            rows.append(dict(room=room, predictor=name, n=len(g), K=K, regret_K=rk, first=rm[0], second=rm[1], third=rm[2]))
            rows_m += [dict(room=room, predictor=name, m=m, regret=r) for m, r in zip(ms, rm)]
            out[room][name] = dict(regret_K=rk, regret_m=rm)
            print(f'  {room:12s} {name:24s} R_{K} {rk:5.2f}   R(m) ' + ' '.join(f'{r:4.1f}' for r in rm))
    pd.DataFrame(rows).to_csv(P.D10 / 'placement_regret.csv', index=False, float_format='%.4f')
    dm = pd.DataFrame(rows_m); dm.to_csv(P.D10 / 'placement_regret_m.csv', index=False, float_format='%.4f')
    print('  R(m) averaged over the three rooms:'); print(dm.groupby(['predictor', 'm']).regret.mean().unstack().round(2).to_string())
    noisy = noisy_search(d, seed=seed); noisy.to_csv(P.D10 / 'placement_noisy.csv', index=False, float_format='%.4f')
    s = noisy.groupby(['predictor', 'session_windows', 'm']).regret.mean()
    print('  noisy measurements, R(m) averaged over the rooms (ours after 2, random after 10):')
    for n_sess in (175, 70, 35):
        print(f"    session {n_sess:3d} windows: ours m=2 {s[('ray-traced SSNR (ours)', n_sess, 2)]:.1f}, m=10 {s[('ray-traced SSNR (ours)', n_sess, 10)]:.1f}; random m=10 {s[('random', n_sess, 10)]:.1f}")
    json.dump(dict(K=K, tie_breaks=200, rooms=out, noisy=dict(sessions=[175, 70, 35], repetitions=4000)), open(P.D10 / 'placement_regret.json', 'w'), indent=1)


if __name__ == '__main__':
    run()
