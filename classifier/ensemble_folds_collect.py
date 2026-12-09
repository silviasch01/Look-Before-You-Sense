#!/usr/bin/env python3
"""
Fase C2, raccolta: dai 6 results.json dei fold alla tabella per posizione.

Ogni fold ha valutato zero-shot le sue 5 stanze escluse; il dettaglio per rx
e' in results.json (zeroshot_real_detail.per_group), con rx_id = 1000*k + rx
dove k e' l'indice della stanza nella lista --dataset-real di quel fold. Qui
si risale a (stanza, rx) tramite folds.json e si costruisce la tabella:

    room, rx, acc_g2 (modello ensemble, stanza esclusa), acc_g1 (zero-shot
    the rectangular room), S e gli altri indicatori, recall per classe.

E' la tabella della Fase D: 120 righe, due etichette (g1, g2), un descrittore.

Uso:
    python ensemble_folds_collect.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import os
BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)
# stesse variabili d'ambiente di run_folds.sh: ACTS=FALL,IDLE,JUMP,RUN,WALK SUF=_5cl
_acts = os.environ.get('ACTS', 'FALL,IDLE,JUMP,RUN,STAND,WALK').split(',')
ACTS = '_'.join(sorted(_acts))
SUF = os.environ.get('SUF', '')
# Revisione: tabella da cui prendere g1 e gli indicatori (default la vecchia, a 6 classi) e
# cartella d'uscita (results/revision e' su /mnt/nvme0n1).
G1_TABLE = os.environ.get('G1_TABLE', 'results/ensemble/zeroshot_rectroom_per_rx.csv')
OUT_DIR = os.environ.get('OUT_DIR', 'results/ensemble')
# Revisione 2: fold del sottoinsieme (results/revision/subset12.json, chiave 'folds')
FOLDS_JSON = os.environ.get('FOLDS_JSON', 'results/ensemble/folds.json')


def main():
    folds = json.loads((BASE_DIR / FOLDS_JSON).read_text())
    if 'folds' in folds:
        folds = folds['folds']
    rows = []
    for f in folds:
        p = BASE_DIR / 'figs' / f'ens_fold{f["fold"]}{SUF}' / ACTS / 'results.json'
        if not p.exists():
            print(f'  fold {f["fold"]}: results.json mancante, saltato')
            continue
        r = json.loads(p.read_text())['results']['doppler']['CNN']
        det = r['zeroshot_real_detail']
        for key, (acc, n) in det['per_group'].items():
            rid = f['test'][int(key) // 1000]
            rows.append({'room': rid, 'rx': int(key) % 1000, 'fold': f['fold'],
                         'acc_g2': acc, 'n': n,
                         'fold_sim_test': r['sim_test'], 'fold_zeroshot': r['zeroshot_real']})
    g2 = pd.DataFrame(rows)
    if g2.empty:
        raise SystemExit('nessun fold completato')

    g1 = pd.read_csv(BASE_DIR / G1_TABLE).rename(columns={'acc6': 'acc_g1'})
    g1 = g1.drop(columns=[c for c in ('acc_g2', 'n', 'fold') if c in g1])
    df = g2.merge(g1, on=['room', 'rx'], how='left', suffixes=('', '_g1'))
    out = BASE_DIR / OUT_DIR / f'per_rx_g1_g2{SUF}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f'\n{len(df)} posizioni in {df.room.nunique()} stanze, {df.fold.nunique()} fold')
    for k, d in df.groupby('fold'):
        print(f'  fold {k}: sim test {100*d.fold_sim_test.iloc[0]:.1f}%  '
              f'zero-shot sulle 5 escluse {100*d.fold_zeroshot.iloc[0]:.1f}%')
    print(f'\n  g1 (modello the rectangular room, zero-shot):      media {100*df.acc_g1.mean():.1f}%  '
          f'[{100*df.acc_g1.min():.1f}, {100*df.acc_g1.max():.1f}]')
    print(f'  g2 (modello ensemble, stanza esclusa): media {100*df.acc_g2.mean():.1f}%  '
          f'[{100*df.acc_g2.min():.1f}, {100*df.acc_g2.max():.1f}]')
    d = df.acc_g2 - df.acc_g1
    t, pv = stats.ttest_rel(df.acc_g2, df.acc_g1)
    print(f'  g2 - g1 per posizione: media {100*d.mean():+.1f} punti, '
          f'migliora in {int((d > 0).sum())}/{len(d)} posizioni (t appaiato p={pv:.1e})')
    if 'S' in df:
        for lab in ('acc_g1', 'acc_g2'):
            r, p = stats.pearsonr(np.log10(df.S), df[lab])
            rs = stats.spearmanr(df.S, df[lab])[0]
            print(f'  rho(log10 S, {lab}) = {r:+.3f} (p={p:.1e}), Spearman {rs:+.3f}')
        r12 = stats.pearsonr(df.acc_g1, df.acc_g2)[0]
        print(f'  rho(g1, g2) = {r12:+.3f}: quanto le due etichette ordinano le posizioni allo stesso modo')
    print(f'-> {out.relative_to(BASE_DIR) if out.is_relative_to(BASE_DIR) else out}')


if __name__ == '__main__':
    main()
