#!/usr/bin/env python
"""Posizioni di train e di test per gli esperimenti d10 (EXPERIMENTS.md, 17/11/2026).

train: griglia regolare a passo --pitch (make_grid di predict_accuracy.py: margini 0.3 m dalle pareti, 1.5 m dal
       TX, 0.15 m dall'arredo alto), oppure le 36 RX cablate della training room (--train sim), oppure le RX
       registrate nello spec della stanza (--train spec, stanze dell'insieme).
test:  "stratified random": reticolo di celle di lato --cell sfalsato di mezza cella rispetto alla griglia di
       train; in ogni cella un punto uniforme fra quelli ammissibili (stesso predicato `eligible` della griglia),
       a >= --d-train dal punto di train piu' vicino e >= --d-test dagli altri punti di test; al massimo
       --tries tentativi per cella, poi la cella si scarta. Seme fisso: riproducibile.

Uso:
  python src/sample_positions.py --room lroom --xml indoor_envs/lroom_activity/lroom_activity.xml --tx=-5.85,-2.0,2.5 \
      --train grid --out results/d10/positions_lroom.json --plot figs/d10/positions_lroom.png
  python src/sample_positions.py --room rectroom --xml indoor_envs/rectroom_furnished_sim/rectroom_furnished_sim.xml \
      --tx=-1.0,1.89,1.8 --train sim ...
  python src/sample_positions.py --room ens_030 --spec indoor_envs/ensemble/ens_030/room_spec.json --train spec ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--room', required=True, help='etichetta (lroom, rectroom, ens_030, ...)')
    ap.add_argument('--xml', help='scena con arredo (per --train grid/sim)')
    ap.add_argument('--spec', help='room_spec.json di una stanza registrata (xml, tx, rx, cella da li\')')
    ap.add_argument('--tx', help='x,y,z del gNB (non serve con --spec)')
    ap.add_argument('--train', choices=['grid', 'sim', 'spec'], default='grid')
    ap.add_argument('--pitch', type=float, default=1.0, help='passo della griglia di train [m]')
    ap.add_argument('--cell', type=float, default=1.15, help='lato delle celle dei punti di test [m]')
    ap.add_argument('--d-train', type=float, default=0.2, help='distanza minima test-train [m]')
    ap.add_argument('--d-test', type=float, default=0.5, help='distanza minima test-test [m]')
    ap.add_argument('--tries', type=int, default=200)
    ap.add_argument('--n-test', type=int, default=None,
                    help='se dato e minore dei punti trovati: ne tiene n con la scelta "del piu\' lontano" (greedy max-min, '
                         'partendo dal punto piu\' lontano dai train): copertura mantenuta con un budget fisso (stanze generate)')
    ap.add_argument('--rx-z', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=20261117)
    ap.add_argument('--out', required=True)
    ap.add_argument('--plot', default=None)
    a = ap.parse_args()

    import activity_zones as az
    import predict_accuracy as pa
    spec = json.loads(Path(a.spec).read_text()) if a.spec else None
    xml = a.xml or spec['scene']['default']
    tx = [float(v) for v in a.tx.split(',')] if a.tx else list(spec['tx'])
    obstacles, room = az.obstacles_from_scene(BASE_DIR / xml)
    (rlo, rhi) = room
    cell_act = spec['activity_cell'] if spec else None

    if a.train == 'grid':
        train = pa.make_grid(obstacles, room, tx, cell_act, a.pitch, a.rx_z)
    elif a.train == 'sim':
        import run_acquisition_parallel_v2 as acq
        train = [[float(x), float(y), float(z)] for x, y, z in acq.RX_POSITIONS_SIM_V3]
    else:
        train = [list(map(float, r)) for r in spec['rx']]
    T = np.array(train)[:, :2]

    rng = np.random.default_rng(a.seed)
    x0, y0 = rlo[0] + pa.GRID_MARGIN_WALL + a.cell / 2, rlo[1] + pa.GRID_MARGIN_WALL + a.cell / 2   # sfalsato di mezza cella
    xs = np.arange(x0 - a.cell, rhi[0] + a.cell, a.cell); ys = np.arange(y0 - a.cell, rhi[1] + a.cell, a.cell)
    test, cells, skipped = [], [], 0
    for cx in xs:
        for cy in ys:
            lo = (max(cx - a.cell / 2, rlo[0]), max(cy - a.cell / 2, rlo[1]))
            hi = (min(cx + a.cell / 2, rhi[0]), min(cy + a.cell / 2, rhi[1]))
            if hi[0] <= lo[0] or hi[1] <= lo[1]:
                continue
            ok = None
            for _ in range(a.tries):
                x, y = rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])
                if not pa.eligible(x, y, obstacles, room, tx, a.rx_z):
                    continue
                if np.hypot(T[:, 0] - x, T[:, 1] - y).min() < a.d_train:
                    continue
                if test and np.hypot(np.array(test)[:, 0] - x, np.array(test)[:, 1] - y).min() < a.d_test:
                    continue
                ok = [round(float(x), 3), round(float(y), 3), a.rx_z]; break
            if ok is None:
                skipped += 1
            else:
                test.append(ok); cells.append([round(float(cx), 3), round(float(cy), 3)])
    if a.n_test and len(test) > a.n_test:
        P = np.array(test)[:, :2]
        d0 = np.array([np.hypot(T[:, 0] - x, T[:, 1] - y).min() for x, y in P])
        chosen = [int(np.argmax(d0))]
        dmin = np.hypot(P[:, 0] - P[chosen[0], 0], P[:, 1] - P[chosen[0], 1])
        while len(chosen) < a.n_test:
            j = int(np.argmax(dmin)); chosen.append(j)
            dmin = np.minimum(dmin, np.hypot(P[:, 0] - P[j, 0], P[:, 1] - P[j, 1]))
        n_all = len(test)
        test = [test[j] for j in chosen]; cells = [cells[j] for j in chosen]
        print(f'  {n_all} punti trovati, tenuti {len(test)} con la scelta del piu\' lontano')
    P = np.array(test)[:, :2]
    d_train = [float(np.hypot(T[:, 0] - x, T[:, 1] - y).min()) for x, y in P]
    dd = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]); np.fill_diagonal(dd, np.inf)
    nn = dd.min(1)
    out = dict(room=a.room, xml=str(xml), tx=tx, train_mode=a.train, pitch=a.pitch, cell=a.cell, n_test_requested=a.n_test, d_train=a.d_train,
               d_test=a.d_test, seed=a.seed, room_box=[list(rlo), list(rhi)], n_train=len(train), n_test=len(test),
               cells_skipped=skipped, train=train, test=test, test_cells=cells, dist_to_train=d_train,
               nn_test=dict(mean=float(nn.mean()), min=float(nn.min()), max=float(nn.max())),
               dist_to_train_stats=dict(mean=float(np.mean(d_train)), min=float(np.min(d_train)), max=float(np.max(d_train))),
               rx_arg=';'.join(f'{x},{y}' for x, y, _ in test))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f'{a.room}: train {len(train)} ({a.train}), test {len(test)} (celle di {a.cell} m, {skipped} scartate); '
          f'distanza test-train min {min(d_train):.2f} media {np.mean(d_train):.2f} max {max(d_train):.2f} m; '
          f'vicino piu\' prossimo fra i test min {nn.min():.2f} media {nn.mean():.2f} m -> {a.out}')
    if a.plot:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(figsize=(7, 7 * (rhi[1] - rlo[1]) / (rhi[0] - rlo[0]) + 0.6))
        ax.add_patch(Rectangle((rlo[0], rlo[1]), rhi[0] - rlo[0], rhi[1] - rlo[1], fill=False, lw=1.5))
        for o in obstacles:
            high = o['hi'][2] > a.rx_z - 0.05
            ax.add_patch(Rectangle((o['lo'][0], o['lo'][1]), o['hi'][0] - o['lo'][0], o['hi'][1] - o['lo'][1],
                                   color='0.55' if high else '0.85', alpha=0.9 if high else 0.6, lw=0))
        if cell_act:
            ax.add_patch(Rectangle((cell_act[0], cell_act[2]), cell_act[1] - cell_act[0], cell_act[3] - cell_act[2],
                                   fill=False, ls='--', color='tab:blue', lw=1, label='activity cell (where the person moves)'))
        for cx in xs:
            ax.axvline(cx - a.cell / 2, color='0.9', lw=0.4, zorder=0)
        for cy in ys:
            ax.axhline(cy - a.cell / 2, color='0.9', lw=0.4, zorder=0)
        ax.plot(T[:, 0], T[:, 1], 'o', ms=4, color='0.3', label=f'train ({len(train)})')
        ax.plot(P[:, 0], P[:, 1], 'x', ms=6, mew=1.5, color='tab:red', label=f'test ({len(test)})')
        ax.plot(tx[0], tx[1], '^', ms=9, color='tab:orange', label='gNB')
        ax.set_aspect('equal'); ax.set_xlim(rlo[0] - 0.3, rhi[0] + 0.3); ax.set_ylim(rlo[1] - 0.3, rhi[1] + 0.3)
        ax.set_title(f'{a.room}: train {a.train} ({len(train)}), test 1 per cella di {a.cell} m ({len(test)})', fontsize=9)
        ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.04), ncol=4)
        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(a.plot, dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
