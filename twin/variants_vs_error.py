#!/usr/bin/env python
"""Quante traiettorie per classe servono nel ray tracing ridotto? (12/11/2026, per minimizzare l'errore della predizione)

Dal dataset completo delle stanze dell'insieme (25 traiettorie per classe e posizione) si calcola S con le prime k
traiettorie (k = 1, 2, 3, 5, 8, 12, 25) e lo si confronta con S a 25: errore di gamma in dB e, attraverso la legge,
errore in punti di accuratezza (a parita' di tutto il resto). Media su posizioni e su sottoinsiemi casuali di k.
Uscite: results/revision/variants_vs_error.csv/json. Uso: python src/variants_vs_error.py [--rooms 0-9] [--draws 5]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; BASE_DIR = ROOT; sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository
from accuracy_law import g_eval, snr_body
from project_paths import dataset_path
MOV = ['FALL', 'JUMP', 'RUN', 'STAND', 'WALK']

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='0-9'); ap.add_argument('--draws', type=int, default=5)
    ap.add_argument('--ks', default='1,2,3,5,8,12'); ap.add_argument('--params', default='results/revision/g_params_g10w_lb.json'); a = ap.parse_args()
    lo, hi = [int(x) for x in a.rooms.split('-')]; ks = [int(k) for k in a.ks.split(',')]
    P = json.loads((ROOT / a.params).read_text()); p = P['fits'][P['default']]
    rng = np.random.default_rng(0); rows = []
    for r in range(lo, hi + 1):
        f = dataset_path(f'dataset_ens_{r:03d}_grid_noris_rndmot') / 'dataset_har_activity.npz'
        if not f.exists():
            continue
        z = np.load(f); y, rx = z['y'], z['rx_ids']; X = z['X'][..., :2]
        for q in np.unique(rx):
            mi = (rx == q) & (y == 'IDLE'); HI = X[mi, ..., 0] + 1j * X[mi, ..., 1]
            s2 = np.mean(np.abs(HI - HI.mean(0, keepdims=True)) ** 2)
            per_win = {}   # classe -> array (25,) della varianza temporale per finestra / sigma2
            for act in MOV:
                m = np.where((rx == q) & (y == act))[0]; H = X[m, ..., 0] + 1j * X[m, ..., 1]
                per_win[act] = np.mean(np.abs(H - H.mean(1, keepdims=True)) ** 2, axis=(1, 2)) / s2
            S25 = float(np.exp(np.mean([np.log(v.mean()) for v in per_win.values()])))
            for k in ks:
                for d in range(a.draws if k < 25 else 1):
                    Sk = float(np.exp(np.mean([np.log(v[rng.choice(len(v), k, replace=False)].mean()) for v in per_win.values()])))
                    rows.append(dict(room=f'ens_{r:03d}', rx=int(q), k=k, draw=d, S25=S25, Sk=Sk,
                                     dgamma_db=10 * np.log10(snr_body(Sk) / snr_body(S25)),
                                     dacc_pts=100 * (g_eval(Sk, p) - g_eval(S25, p))))
        print(f'ens_{r:03d}: fatto', flush=True)
    df = pd.DataFrame(rows); out = ROOT / 'results' / 'revision'
    df.to_csv(out / 'variants_vs_error.csv', index=False, float_format='%.5f')
    summ = df.groupby('k').agg(n=('dacc_pts', 'size'), bias_pts=('dacc_pts', 'mean'), rmse_pts=('dacc_pts', lambda e: float(np.sqrt((e ** 2).mean()))),
                               rmse_db=('dgamma_db', lambda e: float(np.sqrt((e ** 2).mean()))), bias_db=('dgamma_db', 'mean')).reset_index()
    summ['frames_rel_truth'] = (summ.k * 5 + 50) / 175
    print(summ.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    (out / 'variants_vs_error.json').write_text(summ.to_json(orient='records', indent=1))
    print('->', out / 'variants_vs_error.csv')

if __name__ == '__main__':
    main()
