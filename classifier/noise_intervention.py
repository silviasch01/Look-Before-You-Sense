#!/usr/bin/env python3
"""
Test di causalita' della legge acc = g(S): l'intervento sul rumore.

S = 1 + (energia della parte variabile dovuta al corpo) / sigma^2: una finestra
senza persona da' S ~ 1. Se si aggiunge rumore gaussiano in modo che sigma^2
diventi k * sigma^2, la parte del corpo si riduce di k in modo noto. La legge,
GIA' calibrata e mai rifittata qui, dice quanto deve scendere l'accuratezza; il
modello, valutato sugli stessi dati rumorosi, dice quanto scende davvero. Se
coincidono, S non e' una correlazione fortunata: e' cio' che governa
l'accuratezza. In piu' i livelli alti spingono molte posizioni verso S ~ 1,
cioe' MISURANO la parte bassa della curva, che nei dati originali sta sotto il
minimo osservato ed e' estrapolata.

Configurazione identica a quella della calibrazione (etichetta g2): ogni stanza
dell'ensemble valutata dal modello a 5 classi del fold che NON l'ha vista, con
lo scaler rifatto sulle sue 25 stanze di training e sulle sole 5 classi, come
fa il benchmark. Il livello 0 dB (nessun rumore aggiunto) deve riprodurre la
g2 della tabella di calibrazione: e' il controllo che la pipeline sia giusta.

Avvertenza: il rumore originale della CSI e' quello di una stima LS sui 106
pilot CSI-RS, interpolata su 1272 sottoportanti, quindi correlato in
frequenza; il rumore aggiunto qui e' bianco. Le feature Doppler mediano sulle
sottoportanti, quindi i due non pesano allo stesso modo: e' una differenza
dichiarata, non un dettaglio.

Uso:
    python noise_intervention.py                      # 30 stanze, 0/3/6/9/12 dB
    python noise_intervention.py --rooms 0,1 --levels 0,6   # prova veloce
"""
import os
import argparse
import json
from pathlib import Path
from project_paths import dataset_path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)
CLASSES = sorted(os.environ.get('ACTS', 'FALL,IDLE,JUMP,RUN,STAND,WALK').split(','))   # epoca 2: 6 classi; ACTS=FALL,IDLE,JUMP,RUN,WALK per i run storici
MOVING = ['FALL', 'JUMP', 'RUN', 'WALK']
ACTS_DIR = '_'.join(CLASSES)


from accuracy_law import g_eval  # noqa: E402  (la legge in un posto solo; forma da g_params)


def add_noise(X, sig2_rx, rx, k, rng):
    """Rumore complesso bianco con E|n|^2 = (k-1) * sigma^2 della posizione."""
    if k == 1:
        return X
    H = X[..., 0].astype(np.complex64) + 1j * X[..., 1].astype(np.complex64)
    kk = np.array([k[int(r)] for r in rx], np.float32) if isinstance(k, dict) else np.float32(k)
    var = ((kk - 1) * np.array([sig2_rx[r] for r in rx], np.float32))[:, None, None]
    n = (rng.standard_normal(H.shape, np.float32) + 1j * rng.standard_normal(H.shape, np.float32)) * np.sqrt(var / 2)
    H = H + n
    return np.stack([H.real, H.imag, np.abs(H), np.angle(H)], axis=-1).astype(np.float32)


def S_per_rx(X, y, rx):
    """Stessa definizione dello stadio A: sigma^2 dal residuo fra i campioni IDLE,
    ||Hd||^2 = varianza temporale per classe, media geometrica sulle 4 classi."""
    out = {}
    for r in np.unique(rx):
        HI = X[(rx == r) & (y == 'IDLE'), ..., 0] + 1j * X[(rx == r) & (y == 'IDLE'), ..., 1]
        sig2 = float(np.mean(np.abs(HI - HI.mean(axis=0, keepdims=True)) ** 2))
        Ss = []
        for a in MOVING:
            m = (rx == r) & (y == a)
            H = X[m, ..., 0] + 1j * X[m, ..., 1]
            Ss.append(float(np.mean(np.abs(H - H.mean(axis=1, keepdims=True)) ** 2)) / sig2)
        out[int(r)] = (float(np.exp(np.mean(np.log(Ss)))), sig2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rooms', default=None, help='es. 0,1,2 (default: tutte e 30)')
    ap.add_argument('--levels', default='0,3,6,9,12', help='rumore aggiunto in dB rispetto a quello esistente')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/ensemble/noise_intervention.csv')
    ap.add_argument('--datasets', default=None,
                    help='griglie fuori dall\'ensemble (es. dataset_pred_cvroom_grid_noris_rndmot), valutate col '
                         'modello del fold --fold (come la loro verita\')')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--model-suffix', default='_5cl', help='modelli models/ens_fold<k><suffisso> (es. _5cl_noE)')
    ap.add_argument('--per-rx-db', default=None,
                    help='CSV con colonne room, rx, added_db: rumore diverso per posizione (validazione del '
                         'link budget, link_budget.py --anchor max). Sostituisce --levels.')
    # Revisione 2 (M5): modelli addestrati con SNR randomizzato hanno la loro legge rifittata
    ap.add_argument('--params', default='results/ensemble/g_params_5cl.json', help='legge (json di fit_g.py)')
    ap.add_argument('--calib', default='results/ensemble/per_rx_g1_g2_5cl_clean.csv',
                    help='tabella g2 di riferimento per il controllo a 0 dB (none per saltarlo)')
    ap.add_argument('--folds-json', default='results/ensemble/folds.json')
    ap.add_argument('--save-logits', default=None,
                    help='17/11 (d10, confine WALK/RUN): salva le uscite del modello per finestra in questo .npz '
                         '(room, rx, fold, level, true, logits[n,K]); le classi sono CLASSES in ordine')
    args = ap.parse_args()

    import torch
    import csi_har_benchmark_pt as bench
    from ensemble_calibrate import scaler_for_model

    P = json.loads((BASE_DIR / args.params).read_text())
    p = P['fits'][P['default']]
    from accuracy_law import describe
    print(f'legge g (NON rifittata): {P["default"]}  {describe(p)}  [{args.params}]')
    calib = (pd.read_csv(BASE_DIR / args.calib).set_index(['room', 'rx']) if args.calib != 'none'
             else pd.DataFrame(columns=['acc_g2']))
    folds = json.loads((BASE_DIR / args.folds_json).read_text())
    if 'folds' in folds:
        folds = folds['folds']
    levels = [float(v) for v in args.levels.split(',')]
    want = None if args.rooms is None else {f'ens_{int(r):03d}' for r in args.rooms.split(',')}
    per_rx = None
    if args.per_rx_db:
        prd = pd.read_csv(BASE_DIR / args.per_rx_db)
        per_rx = {(r.room, int(r.rx)): float(r.added_db) for r in prd.itertuples()}
        levels = [0.0, 'per_rx']        # la base senza rumore aggiunto si misura nello stesso run
        if not args.datasets:
            want = set(prd.room) if want is None else want & set(prd.room)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = {c: i for i, c in enumerate(CLASSES)}
    rng = np.random.default_rng(args.seed)

    def room_of(ds):
        return 'sim' if ds == 'dataset_v3_noris_rndmot' else ds[len('dataset_'):].replace('_grid_noris_rndmot', '')

    if args.datasets:          # griglie di validazione: un solo fold, dataset espliciti
        dss = args.datasets.split(',')
        f0 = next(f for f in folds if f['fold'] == args.fold)
        jobs = [dict(f0, test=[room_of(d) for d in dss], ds={room_of(d): d for d in dss})]
    else:
        jobs = [dict(f, ds={r: f'dataset_{r}_grid_noris_rndmot' for r in f['test']}) for f in folds]

    rows = []
    LOGITS = []
    for f in jobs:
        test = [r for r in f['test'] if want is None or r in want or args.datasets]
        if not test:
            continue
        k = f['fold']
        mpath = BASE_DIR / 'models' / f'ens_fold{k}{args.model_suffix}' / ACTS_DIR / 'cnn_doppler_sim.pt'
        model = bench._load_model_from_ckpt(str(mpath), dev)
        model.eval()
        sc = scaler_for_model(mpath, [f'dataset_{r}_grid_noris_rndmot' for r in f['train']], CLASSES)
        print(f'\nfold {k}: modello e scaler (5 classi, 25 stanze) pronti; stanze escluse {test}')
        for room in test:
            z = np.load(dataset_path(f['ds'][room]) / 'dataset_har_activity.npz')
            keep = np.isin(z['y'], CLASSES)
            X0, y, rx = z['X'][keep], z['y'][keep], z['rx_ids'][keep]
            if X0.shape[-1] > 4:                 # dataset a due antenne: qui serve l'antenna 0
                X0 = np.ascontiguousarray(X0[..., :4])
            y_enc = np.array([enc[v] for v in y])
            base = S_per_rx(X0, y, rx)
            sig2_rx = {r: v[1] for r, v in base.items()}
            for db in levels:
                if db == 'per_rx':
                    kk = {int(r): 10 ** (per_rx.get((room, int(r)), 0.0) / 10) for r in np.unique(rx)}
                else:
                    kk = 10 ** (db / 10)
                X = add_noise(X0, sig2_rx, rx, kk, rng)
                S = S_per_rx(X, y, rx) if (isinstance(kk, dict) or kk != 1) else base
                F = bench.augment_features(X, demean_amp=False)[..., 4:]
                shp = F.shape
                F = sc.transform(F.reshape(-1, shp[-1])).reshape(shp).astype(np.float32)
                preds, outs = [], []
                with torch.no_grad():
                    for i in range(0, len(F), 64):
                        o = model(torch.from_numpy(F[i:i + 64]).to(dev))
                        preds.append(o.argmax(1).cpu().numpy())
                        if args.save_logits:
                            outs.append(o.float().cpu().numpy())
                if args.save_logits:
                    LOGITS.append(dict(room=np.array([room] * len(y_enc)), rx=rx.astype(int), fold=np.full(len(y_enc), k, int),
                                       level=np.array([str(db)] * len(y_enc)), true=y_enc.astype(int), logits=np.concatenate(outs)))
                ok = np.concatenate(preds) == y_enc
                del F, X
                for r in np.unique(rx):
                    m = rx == r
                    s_now = S[int(r)][0]
                    k_r = kk[int(r)] if isinstance(kk, dict) else kk
                    rows.append({'room': room, 'rx': int(r), 'fold': k,
                                 'level': str(db), 'added_db': float(10 * np.log10(k_r)) if db == 'per_rx' else db, 'k': k_r,
                                 'S': s_now, 'S_expected': 1 + (base[int(r)][0] - 1) / k_r, 'S_base': base[int(r)][0],
                                 'acc_pred': float(g_eval(s_now, p)), 'acc_meas': float(ok[m].mean()),
                                 'n': int(m.sum()),
                                 'acc_g2_calib': float(calib.loc[(room, int(r)), 'acc_g2']) if (room, int(r)) in calib.index else np.nan,
                                 # 17/11: recall per classe (PROBLEMI_SU_CONFUSION_MATRIX.md, problema 3): le leggi per
                                 # attivita' vanno calibrate sul modello d'insieme con il link budget, non sul modello
                                 # della training room a 18 dB. n_<c> = finestre della classe in questa posizione.
                                 **{f'recall_{c}': float(ok[m & (y_enc == enc[c])].mean()) for c in CLASSES},
                                 **{f'n_{c}': int((m & (y_enc == enc[c])).sum()) for c in CLASSES}})
                last = rows[-len(np.unique(rx)):]
                print(f'  {room} {db if db == "per_rx" else "+%4.1f dB" % db}: S medio {np.mean([x["S"] for x in last]):6.2f}  '
                      f'misurata {100*np.mean([x["acc_meas"] for x in last]):5.1f}%  predetta {100*np.mean([x["acc_pred"] for x in last]):5.1f}%', flush=True)

    df = pd.DataFrame(rows)
    if args.save_logits and LOGITS:
        lp = BASE_DIR / args.save_logits; lp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(lp, classes=np.array(CLASSES), **{key: np.concatenate([d[key] for d in LOGITS]) for key in LOGITS[0]})
        print(f'  logit salvati: {lp} ({sum(len(d["true"]) for d in LOGITS)} finestre)')
    out = BASE_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    from scipy import stats
    print('\n' + '=' * 78)
    if per_rx is not None:
        # validazione del link budget: ogni posizione ha il suo rumore; la base e' il livello 0 dello stesso run
        b0 = df[df.level == '0.0'].set_index(['room', 'rx'])
        df = df[df.level == 'per_rx'].join(b0[['acc_meas', 'acc_pred']], on=['room', 'rx'], rsuffix='_base')
        e = df.acc_pred - df.acc_meas
        d_meas = df.acc_meas - df.acc_meas_base
        d_pred = df.acc_pred - df.acc_pred_base
        print(f'LINK BUDGET ({len(df)} posizioni, rumore aggiunto {df.added_db.min():.1f}–{df.added_db.max():.1f} dB, '
              f'mediana {df.added_db.median():.1f}):')
        print(f'  misurata {100*df.acc_meas.mean():.1f}%  predetta {100*df.acc_pred.mean():.1f}%  RMSE {100*np.sqrt((e**2).mean()):.2f}  '
              f'bias {100*e.mean():+.2f}  rho(pred, mis) = {stats.spearmanr(df.acc_pred, df.acc_meas).statistic:+.2f}')
        print(f'  variazione rispetto a 18 dB ovunque: rho(Δpred, Δmis) = {stats.pearsonr(d_pred, d_meas)[0]:+.2f}; '
              f'la mappa senza link budget avrebbe rho = {stats.spearmanr(g_eval(df.S_base.values, p), df.acc_meas).statistic:+.2f}')
        w = df.added_db <= 9
        e9 = e[w]
        print(f'  entro 9 dB ({int(w.sum())} posizioni): RMSE {100*np.sqrt((e9**2).mean()):.2f}, bias {100*e9.mean():+.2f}')
        print(f'\n-> {out.relative_to(BASE_DIR) if out.is_relative_to(BASE_DIR) else out}')
        return
    d0 = df[df.added_db == 0]
    if len(d0) and d0.acc_g2_calib.notna().any():
        dd = d0.acc_meas - d0.acc_g2_calib
        print(f'CONTROLLO livello 0 dB contro la g2 della calibrazione: differenza media {100*dd.mean():+.2f}, '
              f'massima {100*dd.abs().max():.2f} punti  ({"OK" if dd.abs().max() < 0.02 else "DIVERSA: scaler o modello non coincidono"})')
    print(f'\n{"rumore":>8s} {"n":>4s} {"S medio":>8s} {"S/atteso":>9s} {"misurata":>9s} {"predetta":>9s} {"RMSE":>6s} {"bias":>6s} {"rho":>6s}')
    for db, d in df.groupby('added_db'):
        e = d.acc_pred - d.acc_meas
        print(f'{"+%.0f dB" % db:>8s} {len(d):4d} {d.S.mean():8.2f} {np.median(d.S / d.S_expected):9.3f} '
              f'{100*d.acc_meas.mean():8.1f}% {100*d.acc_pred.mean():8.1f}% {100*np.sqrt((e**2).mean()):6.2f} '
              f'{100*e.mean():+6.2f} {stats.pearsonr(d.acc_pred, d.acc_meas)[0]:+6.2f}')
    # il test causale: le VARIAZIONI rispetto a 0 dB, posizione per posizione
    piv_m = df.pivot_table(index=['room', 'rx'], columns='added_db', values='acc_meas')
    piv_p = df.pivot_table(index=['room', 'rx'], columns='added_db', values='acc_pred')
    if 0.0 in piv_m:
        dm = (piv_m.sub(piv_m[0.0], axis=0)).drop(columns=0.0).stack()
        dp = (piv_p.sub(piv_p[0.0], axis=0)).drop(columns=0.0).stack()
        sl = np.polyfit(dp, dm, 1)[0]
        print(f'\nVARIAZIONI rispetto a 0 dB ({len(dm)} coppie posizione-livello): '
              f'rho(Δpredetta, Δmisurata) = {stats.pearsonr(dp, dm)[0]:+.3f}, pendenza {sl:.2f} (1 = la legge predice '
              f'esattamente quanto si perde), RMSE {100*np.sqrt(((dp-dm)**2).mean()):.2f} punti')
    lo = df[df.S < 1.3]
    if len(lo):
        print(f'parte bassa della curva (S < 1,3): {len(lo)} punti, misurata {100*lo.acc_meas.mean():.1f}%, '
              f'predetta {100*lo.acc_pred.mean():.1f}%  (nei dati originali erano {int((df[df.added_db==0].S<1.3).sum())})')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    g = df.groupby('added_db')
    ax[0].plot(g.acc_meas.mean().index, 100 * g.acc_meas.mean(), 'o-', label='misurata')
    ax[0].plot(g.acc_pred.mean().index, 100 * g.acc_pred.mean(), 's--', label='predetta da g(S), senza refit')
    ax[0].set_xlabel('rumore aggiunto [dB]'); ax[0].set_ylabel('accuratezza media [%]'); ax[0].legend(); ax[0].grid(alpha=.3)
    if 0.0 in piv_m:
        ax[1].scatter(100 * dp, 100 * dm, s=8, alpha=.5)
        lim = [100 * min(dp.min(), dm.min()) - 2, 2]
        ax[1].plot(lim, lim, 'k--', lw=1); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
        ax[1].set_xlabel('Δ accuratezza predetta [punti]'); ax[1].set_ylabel('Δ misurata [punti]')
        ax[1].set_title(f'variazioni rispetto a 0 dB (ρ={stats.pearsonr(dp, dm)[0]:+.2f})', fontsize=10)
    sc_ = ax[2].scatter(df.S, 100 * df.acc_meas, c=df.added_db, s=8, cmap='viridis')
    xx = np.logspace(np.log10(df.S.min()), np.log10(df.S.max()), 200)
    ax[2].plot(xx, 100 * g_eval(xx, p), 'r-', lw=2, label='g(S) calibrata')
    ax[2].set_xscale('log'); ax[2].set_xlabel('S'); ax[2].set_ylabel('accuratezza misurata [%]'); ax[2].legend()
    fig.colorbar(sc_, ax=ax[2], label='dB aggiunti'); fig.tight_layout()
    fig_path = BASE_DIR / 'figs' / 'ensemble' / (Path(args.out).stem + '.png')
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=140); fig.savefig(fig_path.with_suffix('.pdf'))
    rel = lambda q: q.relative_to(BASE_DIR) if q.is_relative_to(BASE_DIR) else q
    print(f'\n-> {rel(out)}, {rel(fig_path)}')


if __name__ == '__main__':
    main()
