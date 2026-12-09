#!/usr/bin/env python3
"""
Leva 1 per l'accuratezza: media dei 6 modelli dei fold + correzione del bias
verso STAND. Nessun addestramento.

Diagnosi (eval_fold0_on_osroom): STAND e' l'attrattore -- 25% delle FALL, 45%
dei JUMP, 22% dei RUN, 25% dei WALK vengono predetti STAND. Un bias additivo
sui logit (prior shift) e' la correzione piu' semplice. Per non barare, il
bias e' tarato SOLO sulle predizioni dei fold sulle loro stanze escluse (ogni
modello sulle 5 stanze che non ha visto: 36.000 campioni fuori campione) e poi
applicato alle stanze reali, che nessun fold ha mai visto.

Quattro varianti misurate su the rectangular room e open_space_room (griglie da 36 RX):
    fold0           un modello, come eval_fold0_on_*
    fold0 + bias    un modello, logit corretti
    media6          media delle probabilita' dei 6 modelli
    media6 + bias   media + logit corretti

Uso:
    python ensemble_calibrate.py
    python ensemble_calibrate.py --stand-only      # tara solo il bias di STAND (1 parametro)
"""
import argparse
import hashlib
import json
from pathlib import Path
from project_paths import dataset_path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)
ACTS = 'FALL_IDLE_JUMP_RUN_STAND_WALK'
CLASSES = ACTS.split('_')
REAL = {'the rectangular room': 'dataset_v3_noris_rndmot',
        'open_space_room': 'dataset_open_space_room_grid_noris_rndmot'}
CACHE = BASE_DIR / 'results' / 'ensemble' / 'cache'


def fit_scaler_multi(names, chunk=200, activities=None):
    """Scaler di un modello addestrato su piu' dataset: statistiche esatte a
    blocchi, in cache sotto un hash della lista."""
    from sklearn.preprocessing import StandardScaler
    import csi_har_benchmark_pt as bench
    # le classi entrano nella chiave: il benchmark normalizza solo sulle classi
    # addestrate (load_dataset filtra con np.isin), quindi un modello a 5 classi
    # ha uno scaler diverso da uno a 6 sulle stesse stanze
    acts = '' if activities is None else '|' + ','.join(sorted(activities))
    key = hashlib.md5((','.join(names) + acts).encode()).hexdigest()[:12]
    cache = CACHE / f'scaler_{key}.npz'
    sc = StandardScaler()
    if cache.exists():
        z = np.load(cache)
        sc.mean_, sc.scale_, sc.var_ = z['mean'], z['scale'], z['var']
        sc.n_features_in_ = len(sc.mean_)
        return sc
    for d in names:
        z = np.load(dataset_path(d) / 'dataset_har_activity.npz')
        X = z['X'] if activities is None else z['X'][np.isin(z['y'], list(activities))]
        for i in range(0, len(X), chunk):
            F = bench.augment_features(X[i:i + chunk], demean_amp=False)[..., 4:]
            sc.partial_fit(F.reshape(-1, F.shape[-1]))
        print(f'    scaler: {d} ({len(X)})', end='\r', flush=True)
    print()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache, mean=sc.mean_, scale=sc.scale_, var=sc.var_)
    return sc


def scaler_for_model(model_path, train_names, activities, features='doppler'):
    """Lo scaler di un modello: quello salvato dal benchmark accanto al checkpoint, se c'e'
    (modelli della revisione, anche sottocampionati o aumentati), altrimenti ricostruito
    dalle stanze di training come prima (fit_scaler_multi)."""
    from sklearn.preprocessing import StandardScaler
    f = Path(model_path).parent / f'scaler_{features}.npz'
    if f.exists():
        z = np.load(f)
        sc = StandardScaler()
        sc.mean_, sc.scale_, sc.var_ = z['mean'], z['scale'], z['var']
        sc.n_features_in_ = len(sc.mean_)
        return sc
    return fit_scaler_multi(train_names, activities=activities)


def features(dataset):
    """Feature Doppler (non scalate) di un dataset, in RAM: si riusano per
    tutti i modelli, cambia solo lo scaler. Niente cache su disco: per le
    griglie reali sarebbero ~53 GB l'una, e il disco ha meno di 90 GB liberi."""
    import csi_har_benchmark_pt as bench
    z = np.load(dataset_path(dataset) / 'dataset_har_activity.npz')
    return bench.augment_features(z['X'], demean_amp=False)[..., 4:], z['y'], z['rx_ids']


def logits_of(model, sc, F, dev, bs=64):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(F), bs):
            f = np.asarray(F[i:i + bs])
            f = sc.transform(f.reshape(-1, f.shape[-1])).reshape(f.shape).astype(np.float32)
            out.append(model(torch.from_numpy(f).to(dev)).cpu().numpy())
    return np.concatenate(out)


def softmax(L):
    e = np.exp(L - L.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def tune_bias(L, y, stand_only):
    """Bias additivo sui logit che massimizza l'accuratezza su (L, y)."""
    from scipy import optimize
    k = CLASSES.index('STAND')

    def acc(b):
        return -((L + b).argmax(1) == y).mean()
    if stand_only:
        grid = np.linspace(-4, 1, 101)
        vals = [acc(np.eye(len(CLASSES))[k] * g) for g in grid]
        b = np.eye(len(CLASSES))[k] * grid[int(np.argmin(vals))]
    else:
        best = None
        for seed in range(5):
            x0 = np.random.default_rng(seed).normal(0, 0.3, len(CLASSES))
            r = optimize.minimize(acc, x0, method='Nelder-Mead', options={'maxiter': 2000, 'xatol': 1e-3})
            if best is None or r.fun < best.fun:
                best = r
        b = best.x - best.x.mean()
    return b, -acc(b), -acc(np.zeros(len(CLASSES)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stand-only', action='store_true')
    args = ap.parse_args()
    import torch
    import csi_har_benchmark_pt as bench
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    folds = json.loads((BASE_DIR / 'results/ensemble/folds.json').read_text())
    enc = {c: i for i, c in enumerate(CLASSES)}

    models, scalers = [], []
    print('modelli e scaler dei 6 fold:')
    for f in folds:
        m = bench._load_model_from_ckpt(str(BASE_DIR / 'models' / f'ens_fold{f["fold"]}' / ACTS / 'cnn_doppler_sim.pt'), dev)
        m.eval(); models.append(m)
        scalers.append(fit_scaler_multi([f'dataset_{r}_grid_noris_rndmot' for r in f['train']]))
        print(f'  fold {f["fold"]} ok')

    # ── 1. taratura del bias sulle stanze escluse dei fold (fuori campione) ──
    print('\nlogit dei fold sulle proprie stanze escluse (per tarare il bias):')
    Ls, ys = [], []
    for f in folds:
        for r in f['test']:
            F, y, _ = features(f'dataset_{r}_grid_noris_rndmot')
            Ls.append(logits_of(models[f['fold']], scalers[f['fold']], F, dev))
            ys.append(np.array([enc[v] for v in y]))
        print(f'  fold {f["fold"]} ok')
    Lc, yc = np.concatenate(Ls), np.concatenate(ys)
    b, acc_b, acc_0 = tune_bias(Lc, yc, args.stand_only)
    print(f'\n  bias tarato su {len(yc)} campioni fuori campione: ' +
          ' '.join(f'{c[:4]} {v:+.2f}' for c, v in zip(CLASSES, b)))
    print(f'  accuratezza sulle stanze escluse: {100*acc_0:.1f}% -> {100*acc_b:.1f}% (+{100*(acc_b-acc_0):.1f})')

    # ── 2. valutazione sulle stanze reali ────────────────────────────────────
    rows = []
    for name, ds in REAL.items():
        F, y, rx = features(ds)
        yi = np.array([enc[v] for v in y])
        L0 = logits_of(models[0], scalers[0], F, dev)
        P6 = np.mean([softmax(logits_of(m, s, F, dev)) for m, s in zip(models, scalers)], axis=0)
        L6 = np.log(P6 + 1e-12)
        for lab, L in (('fold0', L0), ('fold0 + bias', L0 + b), ('media6', L6), ('media6 + bias', L6 + b)):
            p = L.argmax(1); ok = p == yi
            cm = np.zeros((6, 6), int); np.add.at(cm, (yi, p), 1)
            rows.append({'stanza': name, 'variante': lab, 'acc': ok.mean(),
                         **{f'recall_{c}': ok[yi == i].mean() for c, i in enc.items()},
                         'pred_STAND_frac': (p == enc['STAND']).mean()})
            print(f'  {name:16s} {lab:14s} {100*ok.mean():5.1f}%   ' +
                  ' '.join(f'{c[:4]} {100*ok[yi==i].mean():3.0f}' for c, i in enc.items()) +
                  f'   predetti STAND {100*(p==enc["STAND"]).mean():.0f}%')
    df = pd.DataFrame(rows)
    out = BASE_DIR / 'results/ensemble/calibration.csv'
    df.to_csv(out, index=False)
    (BASE_DIR / 'results/ensemble/calibration_bias.json').write_text(json.dumps(
        {'classes': CLASSES, 'bias': b.tolist(), 'stand_only': args.stand_only,
         'acc_heldout_before': acc_0, 'acc_heldout_after': acc_b}, indent=1))
    print(f'\n  riferimento: modello specifico in-room  the rectangular room 71.8%   open_space_room 65.7%')
    print(f'-> {out.relative_to(BASE_DIR)}')


if __name__ == '__main__':
    main()
