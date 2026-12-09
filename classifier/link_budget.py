#!/usr/bin/env python3
"""Link budget nella predizione (revisione, M2).

L'acquisizione normalizza ogni link a energia unitaria (cir_to_ofdm_channel(normalize=True))
e aggiunge rumore a 18 dB: S = 1 + SNR_link * rho_body, con SNR_link = 18 dB ovunque e
rho_body = perturbazione relativa del corpo. Il path gain TX-RX quindi non entra in S.
In un deployment, invece, SNR_link(p) varia con la posizione. Poiche' S - 1 e' lineare in
SNR_link (e il test sul rumore lo conferma entro 9 dB), la correzione e' esatta senza
rifare l'acquisizione:

    SNR_body,LB(p) = SNR_body(p) * 10^((SNR_link(p) - 18) / 10)

con G(p) dallo stadio G di sp_indicator_analysis.py (path gain non normalizzato, scena vuota).
Due modi di fissare SNR_link(p):
  --snr-ref-db X   SNR operativo X dB alla posizione mediana della stanza, piu' la variazione
                   di path gain dentro la stanza: SNR_link(p) = X + G(p) - mediana(G).
                   E' il caso di interesse per la mappa: quanto pesa la distanza dal TX.
  --tx-power-dbm P link budget assoluto: SNR_link = P + G(p) - L_extra - (-174 + 10 log10 B + NF).

Avvisa quando SNR_link esce dall'intervallo validato dal test sul rumore ([-9, 0] dB rispetto ai
18 dB di training; sopra i 18 dB la legge e' un'estrapolazione, sotto i 9 dB c'e' il mismatch).

Uso:
    python link_budget.py                                   # ensemble, SNR di riferimento 18 dB
    python link_budget.py --snr-ref-db 12
    python link_budget.py --tx-power-dbm 23 --extra-loss-db 20
    python link_budget.py --map pred_cvroom --snr-ref-db 18 # mappa di una stanza di validazione
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)
import sys
sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository
import accuracy_law as law  # noqa: E402

SNR_TRAIN = 18.0
BW = 1272 * 15e3
MAP_DATASET = {'sim': 'dataset_v3_noris_rndmot', 'open_space_room': 'dataset_open_space_room_grid_noris_rndmot'}


def linkgain(dataset):
    f = BASE_DIR / 'results' / 'sp_indicator' / dataset / 'linkgain.csv'
    if not f.exists():
        raise SystemExit(f'manca {f.relative_to(BASE_DIR)}: prima\n'
                         f'  python sp_indicator_analysis.py --dataset {dataset} --stages G')
    return pd.read_csv(f)


def snr_link(g_db, args):
    if args.tx_power_dbm is not None:
        noise = -174 + 10 * np.log10(BW) + args.nf_db
        return args.tx_power_dbm + g_db - args.extra_loss_db - noise
    anchor = np.max(g_db) if args.anchor == 'max' else np.median(g_db)
    return args.snr_ref_db + g_db - anchor


def apply(S, snr_db, p):
    snrb = law.snr_body(S) * 10 ** ((snr_db - SNR_TRAIN) / 10)
    S_lb = (1 + snrb) / law.CORR                    # di nuovo in scala "S grezza" per g_eval
    return law.g_eval(S_lb, p), snrb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--snr-ref-db', type=float, default=SNR_TRAIN)
    ap.add_argument('--tx-power-dbm', type=float, default=None)
    ap.add_argument('--nf-db', type=float, default=9.0, help='cifra di rumore del ricevitore (UE 3GPP: 9 dB)')
    ap.add_argument('--extra-loss-db', type=float, default=0.0, help='perdite aggiuntive (pareti esterne, corpo...)')
    ap.add_argument('--anchor', choices=['median', 'max'], default='median',
                    help="con --snr-ref-db: a quale posizione della stanza vale l'SNR di riferimento. 'max' (il "
                         "link migliore a 18 dB, gli altri sotto) da' il rumore da aggiungere per VALIDARE la "
                         "mappa con noise_intervention.py --per-rx-db (colonna added_db)")
    ap.add_argument('--map', default=None, help='stanza di validazione in results/predict/<nome>/map.csv')
    ap.add_argument('--out-suffix', default='', help='13/11: suffisso del file linkbudget_ensemble_<tag><suffisso>.csv (es. _g60w)')
    ap.add_argument('--tau', type=float, default=0.75)
    ap.add_argument('--params', default='results/ensemble/g_params_5cl.json')
    ap.add_argument('--table', default='results/ensemble/per_rx_g1_g2_5cl_clean.csv',
                    help='tabella LORO per posizione (epoca 2: results/revision/per_rx_g1_g2_g10w.csv)')
    args = ap.parse_args()
    P = json.loads((BASE_DIR / args.params).read_text())
    p = P['fits'][P['default']]
    tag = (f'tx{args.tx_power_dbm:g}dBm_nf{args.nf_db:g}_L{args.extra_loss_db:g}' if args.tx_power_dbm is not None
           else f'ref{args.snr_ref_db:g}dB_{args.anchor}')
    out_dir = BASE_DIR / 'results' / 'revision'
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.map:
        m = pd.read_csv(BASE_DIR / 'results' / 'predict' / args.map / 'map.csv')
        lg = linkgain(MAP_DATASET.get(args.map, f'dataset_{args.map}_grid_noris_rndmot'))
        m = m.merge(lg[['rx', 'path_gain_db', 'd_tx_rx']], on='rx', how='left')
        m['acc_pred'] = law.g_eval(m.S.values, p)          # con la legge corrente, non quella del map.csv
        m['room'] = args.map
        m['snr_link_db'] = snr_link(m.path_gain_db.values, args)
        m['acc_pred_lb'], m['snrb_lb'] = apply(m.S.values, m.snr_link_db.values, p)
        rows = [m]
        out = out_dir / f'linkbudget_map_{args.map}_{tag}.csv'
    else:
        tab = pd.read_csv(BASE_DIR / args.table)
        Scol = 'S_gm4' if 'S_gm4' in tab else 'S_gm'      # epoca 2: S_gm (media geometrica sulle 5 classi in movimento)
        rows = []
        missing = [r for r in tab.room.unique()
                   if not (BASE_DIR / 'results/sp_indicator' / f'dataset_{r}_grid_noris_rndmot' / 'linkgain.csv').exists()]
        if missing:
            print(f'AVVISO: {len(missing)} stanze senza linkgain.csv (stadio G non ancora lanciato), le salto: '
                  f'{", ".join(missing[:5])}{"..." if len(missing) > 5 else ""}')
        for room, d in tab.groupby('room'):
            if room in missing:
                continue
            lg = linkgain(f'dataset_{room}_grid_noris_rndmot')
            d = d.merge(lg[['rx', 'path_gain_db', 'd_tx_rx']], on='rx', how='left')
            d['snr_link_db'] = snr_link(d.path_gain_db.values, args)
            d['acc_pred'] = law.g_eval(d[Scol].values, p)
            d['acc_pred_lb'], d['snrb_lb'] = apply(d[Scol].values, d.snr_link_db.values, p)
            d['S'] = d[Scol]
            rows.append(d)
        m = pd.concat(rows)
        out = out_dir / f'linkbudget_ensemble_{tag}{args.out_suffix}.csv'
    m['added_db'] = (SNR_TRAIN - m.snr_link_db).clip(lower=0)   # rumore da aggiungere per la validazione
    m.to_csv(out, index=False)

    from scipy import stats
    dsnr = m.snr_link_db - SNR_TRAIN
    print(f'link budget ({tag}): {len(m)} posizioni')
    print(f'  SNR_link: mediana {m.snr_link_db.median():.1f} dB, 5-95% {np.percentile(m.snr_link_db, 5):.1f}–'
          f'{np.percentile(m.snr_link_db, 95):.1f} dB')
    if 'room' in m:
        spread = m.groupby('room').path_gain_db.agg(lambda g: g.max() - g.min())
        print(f'  escursione del path gain dentro la stanza: mediana {spread.median():.1f} dB, max {spread.max():.1f} dB')
    r_gs = stats.spearmanr(m.path_gain_db, m.S)
    print(f'  rho(path gain, S normalizzato) = {r_gs.statistic:+.2f} (p={r_gs.pvalue:.3f})  '
          f'[se ~0, la normalizzazione toglie un fattore indipendente da S]')
    base = m.acc_pred
    print(f'  accuratezza attesa: senza link budget {100*base.mean():.1f}%, con {100*m.acc_pred_lb.mean():.1f}%; '
          f'copertura a tau={args.tau}: {100*(base > args.tau).mean():.0f}% -> {100*(m.acc_pred_lb > args.tau).mean():.0f}%')
    print(f'  rho di Spearman fra le due mappe: {stats.spearmanr(base, m.acc_pred_lb).statistic:.2f}')
    print(f'  fuori dall\'intervallo validato: {100*(dsnr < -9).mean():.0f}% sotto -9 dB (mismatch), '
          f'{100*(dsnr > 0).mean():.0f}% sopra i 18 dB di training (estrapolazione)')
    if 'acc_true' in m and m.acc_true.notna().any():
        mm = m.dropna(subset=['acc_true'])
        print(f'  [verita\' a 18 dB, solo come riferimento] rho(pred senza LB, misurata) = '
              f'{stats.spearmanr(mm.acc_pred, mm.acc_true).statistic:.2f}')
    print(f'-> {out.relative_to(BASE_DIR)}')


if __name__ == '__main__':
    main()
