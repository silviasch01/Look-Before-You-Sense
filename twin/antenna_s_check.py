#!/usr/bin/env python
"""S (SNR del corpo) sulle due antenne RX, per ogni posizione delle stanze di test (2/12/2026, revisione: frase
"the indicator uses one antenna" in Sez. IV; rende riproducibile la misura a mano del 30/11 su 5 posizioni della L).

Per ogni dataset del twin completo (npz a 8 canali: RE, IM, AMP, PHA dell'antenna 0 e poi dell'antenna 1, 25 finestre
per classe mobile e 50 IDLE per rx) calcola, per antenna, le stesse quantita' dello stadio A (`sp_indicator_analysis.py`,
`predict_accuracy.S_from_csv`):
  sigma2      = media di |H_idle - media sulle 50 finestre|^2           (residuo IDLE)
  Hd2_act     = media sulle k finestre di  mean_t,sc |H - mean_t H|^2   (varianza temporale)
  S_k         = media geometrica sulle 5 classi mobili di Hd2_act / sigma2, in dB
con k = 3 (le prime tre varianti, v0 v1 v2: quelle del twin ridotto) e k = 25 (twin completo). L'npz e' letto in
streaming dallo zip (una finestra alla volta, ~8 MB), senza caricare i 100 GB in RAM. L'antenna 0 a k = 25 e' confrontata
con `results/sp_indicator/<dataset>/energies.csv` (S_gm, sigma2) quando esiste: devono coincidere.
Uscite: results/d10/antenna_s_check_positions.csv (una riga per posizione), antenna_s_check.json (per stanza e totale:
|Delta| medio e massimo, Delta medio, escursione di S fra posizioni, Spearman e Pearson fra S_a0 e S_a1).
Uso: CUDA_VISIBLE_DEVICES= python src/antenna_s_check.py [--datasets a,b,...] [--out-tag x]
"""
import argparse, json, sys, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOVING = ['FALL', 'JUMP', 'RUN', 'STAND', 'WALK']
ROOMS = {'rectangular': ['dataset_v3_noris_rndmot', 'dataset_pred_rectroom_d10test_grid_noris_rndmot'],
         'L-shaped': ['dataset_pred_lroom_d10train_grid_noris_rndmot', 'dataset_pred_lroom_d10test_grid_noris_rndmot'],
         'T-shaped': ['dataset_pred_troom_d10train_grid_noris_rndmot', 'dataset_pred_troom_d10test_grid_noris_rndmot']}
N_STEPS, N_SC, N_CH = 200, 1272, 8
RE_IM = {0: (0, 1), 1: (4, 5)}
# ordine dei file nell'npz: sorted(glob) lessicografico -> v0, v1, v10..v19, v2, v20..v24, v3..v9 (generate_npz_datasets._collect)
SORTED_V = [int(n.split('_v')[1].split('.')[0]) for n in sorted(f'H_activity_v{v}.csv' for v in range(25))]
SORTED_V50 = [int(n.split('_v')[1].split('.')[0]) for n in sorted(f'H_activity_v{v}.csv' for v in range(50))]


def _npy_header(f):
    v = np.lib.format.read_magic(f)
    read = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
    return read(f)


def stream_dataset(ds_dir):
    """Generatore: (idx, label, rx, H0, H1) con H complessi (N_STEPS, N_SC) per antenna, in ordine di riga."""
    z = zipfile.ZipFile(ds_dir / 'dataset_har_activity.npz')
    with z.open('y.npy') as f:
        y = np.load(f)
    with z.open('rx_ids.npy') as f:
        rx = np.load(f)
    f = z.open('X.npy')
    shape, fortran, dtype = _npy_header(f)
    assert shape[1:] == (N_STEPS, N_SC, N_CH) and dtype == np.float32 and not fortran, (shape, dtype)
    assert shape[0] == len(y) == len(rx)
    nb = N_STEPS * N_SC * N_CH * 4
    for i in range(shape[0]):
        buf = f.read(nb)
        if len(buf) < nb:
            raise IOError(f'{ds_dir.name}: finestra {i} troncata ({len(buf)} byte)')
        w = np.frombuffer(buf, dtype=np.float32).reshape(N_STEPS, N_SC, N_CH)
        yield i, str(y[i]), int(rx[i]), w[..., 0] + 1j * w[..., 1], w[..., 4] + 1j * w[..., 5]
    f.close()


def process(ds_name, k_small=3):
    ds_dir = ROOT / 'dataset' / ds_name
    t0 = time.time()
    # accumulatori per (rx, antenna)
    idle_sum = {}      # (rx, a) -> somma di H sulle finestre (N_STEPS, N_SC)
    idle_abs2 = {}     # (rx, a) -> somma di |H|^2 (scalare), n finestre
    hd2 = {}           # (rx, act, a) -> lista delle varianze temporali per finestra, in ordine di riga
    n_rows = 0
    for i, lab, r, H0, H1 in stream_dataset(ds_dir):
        n_rows += 1
        for a, H in ((0, H0), (1, H1)):
            if lab == 'IDLE':
                key = (r, a)
                if key not in idle_sum:
                    idle_sum[key] = np.zeros((N_STEPS, N_SC), np.complex128); idle_abs2[key] = [0.0, 0]
                idle_sum[key] += H; idle_abs2[key][0] += float(np.mean(np.abs(H) ** 2)); idle_abs2[key][1] += 1
            else:
                hd2.setdefault((r, lab, a), []).append(float(np.mean(np.abs(H - H.mean(axis=0, keepdims=True)) ** 2)))
        if i % 2000 == 0:
            print(f'  {ds_name}: finestra {i}  ({time.time() - t0:.0f} s)', flush=True)
    rows = []
    for r in sorted({k[0] for k in idle_sum}):
        row = dict(dataset=ds_name, rx=r)
        for a in (0, 1):
            s_abs2, n = idle_abs2[(r, a)]
            mean_w = idle_sum[(r, a)] / n
            sig2 = s_abs2 / n - float(np.mean(np.abs(mean_w) ** 2))      # media |H - media_w H|^2 = media|H|^2 - |media_w H|^2
            row[f'sigma2_a{a}'] = sig2; row[f'n_idle_a{a}'] = n
            for k, tag in ((k_small, f'k{k_small}'), (25, 'k25')):
                logs = []
                for act in MOVING:
                    v = hd2[(r, act, a)]
                    if len(v) != 25:
                        raise ValueError(f'{ds_name} rx{r} {act}: {len(v)} finestre, attese 25')
                    first = [v[j] for j in range(25) if SORTED_V[j] < k]      # le prime k varianti (v0..v{k-1})
                    assert len(first) == k
                    row[f'Hd2_{act}_{tag}_a{a}'] = float(np.mean(first)); logs.append(np.log(np.mean(first) / sig2))
                row[f'S_{tag}_a{a}_db'] = float(10 * np.mean(logs) / np.log(10))
        for tag in (f'k{k_small}', 'k25'):
            row[f'dS_{tag}_db'] = row[f'S_{tag}_a1_db'] - row[f'S_{tag}_a0_db']
        row['dsigma2_db'] = float(10 * np.log10(row['sigma2_a1'] / row['sigma2_a0']))
        rows.append(row)
    df = pd.DataFrame(rows)
    # verifica contro lo stadio A (antenna 0, k = 25)
    en = ROOT / 'results/sp_indicator' / ds_name / 'energies.csv'
    chk = None
    if en.exists():
        e = pd.read_csv(en).set_index('rx')
        m = df.set_index('rx').join(e[['S_gm', 'sigma2']], how='inner')
        d_s = 10 * np.log10(m.S_gm) - m.S_k25_a0_db; d_sig = 10 * np.log10(m.sigma2 / m.sigma2_a0)
        chk = dict(n=int(len(m)), max_abs_dS_db=float(np.abs(d_s).max()), max_abs_dsigma2_db=float(np.abs(d_sig).max()))
        print(f'  {ds_name}: verifica stadio A su {len(m)} rx: |ΔS_gm| max {chk["max_abs_dS_db"]:.4f} dB, |Δσ²| max {chk["max_abs_dsigma2_db"]:.4f} dB')
    print(f'  {ds_name}: {n_rows} finestre, {len(df)} posizioni in {(time.time() - t0) / 60:.1f} min', flush=True)
    return df, chk


def summarize(df, tag):
    s0, s1 = df[f'S_{tag}_a0_db'].values, df[f'S_{tag}_a1_db'].values; d = s1 - s0
    return dict(n=int(len(df)), mean_abs_delta_db=float(np.abs(d).mean()), max_abs_delta_db=float(np.abs(d).max()),
                mean_delta_db=float(d.mean()), sd_delta_db=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                p95_abs_delta_db=float(np.percentile(np.abs(d), 95)),
                spread_a0_db=float(s0.max() - s0.min()), spread_a0_5_95_db=float(np.percentile(s0, 95) - np.percentile(s0, 5)),
                spearman=float(pd.Series(s0).corr(pd.Series(s1), method='spearman')), pearson=float(np.corrcoef(s0, s1)[0, 1]),
                mean_dsigma2_db=float(df.dsigma2_db.mean()), max_abs_dsigma2_db=float(np.abs(df.dsigma2_db).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(d for v in ROOMS.values() for d in v))
    ap.add_argument('--out-tag', default='')
    a = ap.parse_args()
    out_csv = ROOT / 'results/d10' / f'antenna_s_check_positions{a.out_tag}.csv'
    out_json = ROOT / 'results/d10' / f'antenna_s_check{a.out_tag}.json'
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    checks = json.loads(out_json.read_text()).get('stage_A_check', {}) if out_json.exists() else {}
    for ds in a.datasets.split(','):
        if len(done) and (done.dataset == ds).any():
            print(f'  {ds}: gia\' fatto ({int((done.dataset == ds).sum())} posizioni), salto'); continue
        if not (ROOT / 'dataset' / ds / 'dataset_har_activity.npz').exists():
            print(f'  {ds}: npz mancante, FALLITO'); continue
        df, chk = process(ds)
        done = pd.concat([done, df], ignore_index=True); done.to_csv(out_csv, index=False, float_format='%.6g')
        if chk: checks[ds] = chk
        write_summary(done, checks, out_json)
    write_summary(done, checks, out_json, final=True)


def write_summary(done, checks, out_json, final=False):
    room_of = {d: r for r, v in ROOMS.items() for d in v}
    done = done.copy(); done['room'] = done.dataset.map(room_of)
    out = {'stage_A_check': checks, 'rooms': {}, 'all': {}}
    for tag in ('k3', 'k25'):
        out['all'][tag] = summarize(done, tag)
        for room, g in done.groupby('room'):
            out['rooms'].setdefault(room, {})[tag] = summarize(g, tag)
    out_json.write_text(json.dumps(out, indent=1))
    if final:
        for tag in ('k3', 'k25'):
            print(f'\n== {tag} ==')
            for room, v in out['rooms'].items():
                s = v[tag]
                print(f"  {room:12s} n {s['n']:3d}  |Δ| medio {s['mean_abs_delta_db']:.2f} dB  max {s['max_abs_delta_db']:.2f}  Δ medio {s['mean_delta_db']:+.2f}  "
                      f"escursione S {s['spread_a0_db']:.1f} dB (5–95 % {s['spread_a0_5_95_db']:.1f})  Spearman {s['spearman']:.3f}  Pearson {s['pearson']:.3f}")
            s = out['all'][tag]
            print(f"  {'tutte':12s} n {s['n']:3d}  |Δ| medio {s['mean_abs_delta_db']:.2f} dB  max {s['max_abs_delta_db']:.2f}  Δ medio {s['mean_delta_db']:+.2f}  "
                  f"escursione S {s['spread_a0_db']:.1f} dB  Spearman {s['spearman']:.3f}  Pearson {s['pearson']:.3f}")
        print(f'-> {out_json}')


if __name__ == '__main__':
    main()
