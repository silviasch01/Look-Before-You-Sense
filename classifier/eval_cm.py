#!/usr/bin/env python
"""Valuta un modello salvato su un dataset e salva matrice di confusione e richiamo per classe/posizione.

Epoca 2 (4/11/2026). Serve per le matrici "stanza mai vista" senza --eval-only del benchmark, che
ricaricherebbe tutto il --dataset-sim per rifare lo scaler: qui si usa lo scaler_doppler.npz salvato
accanto al modello (come ensemble_zeroshot.py). Uscita JSON con la stessa struttura di
`zeroshot_real_detail` del benchmark (n, acc, per_class, confusion, per_group) + PDF della matrice.

Uso:
  python src/eval_cm.py --model models/ens_all_g10/<ACTS>/cnn_doppler_sim.pt \
                        --dataset dataset_v3_noris_rndmot --n-steps 200 --out results/revision/cm_ens_all_g10_on_sim.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository
from project_paths import dataset_path   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='checkpoint .pt; 1/12/2026: anche una lista a,b,c (stesse finestre, stesso rumore, feature '
                    'calcolate una volta sola): allora --out e\' una lista della stessa lunghezza')
    ap.add_argument('--dataset', required=True, help='nome del dataset (dataset/<nome>/dataset_har_activity.npz)')
    ap.add_argument('--n-steps', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk', type=int, default=256, help='finestre per blocco di feature (RAM)')
    ap.add_argument('--add-noise-db', default='0',
                    help='livelli di rumore aggiunto in dB rispetto a quello del dataset (come noise_intervention: '
                         'sigma^2 -> k*sigma^2, k = 10^(L/10)); un JSON per livello (suffisso _nL), con per finestra '
                         'gamma_db (SNR del corpo dopo il rumore), classe vera e predetta: serve alle matrici a gamma basso')
    ap.add_argument('--linkgain', default=None,
                    help='results/sp_indicator/<ds>/linkgain.csv (stadio G): rumore PER POSIZIONE dal link budget, '
                         'added_db = max(path_gain_db) - path_gain_db (ancora = posizione migliore a 18 dB, come '
                         'link_budget.py --anchor max). Scrive il JSON con suffisso _lb')
    ap.add_argument('--linkgain-ref', default=None,
                    help='17/11 (d10): linkgain.csv di RIFERIMENTO per l\'ancora del link budget (max del path gain), '
                         'es. la griglia di train della stanza, cosi\' train, test e vecchie posizioni hanno la stessa '
                         'ancora; default: il file di --linkgain stesso (comportamento di prima). Posizioni migliori '
                         'dell\'ancora: rumore 0 dB')
    ap.add_argument('--logit-bias', default=None,
                    help='17/11: correzione del confine fra classi sulle uscite del modello prima dell\'argmax, '
                         'es. "WALK:+0.5,RUN:-0.5" (scelta sui fold LORO delle stanze generate, mai sulle stanze di test)')
    ap.add_argument('--save-logits', default=None,
                    help='17/11 (B7): salva i logit PRIMA della correzione in un npz (classes, logits, true, rx, gamma_db) '
                         'per scegliere il confine su CPU senza rivalutare')
    ap.add_argument('--holdout-from', default=None,
                    help='results.json del modello: valuta solo le finestre del suo hold-out del 30 %% '
                         '(sim_test_indices dentro train_subset_indices) -> matrice "stessa stanza" senza finestre viste')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if args.n_steps:
        os.environ['ACQ_N_STEPS'] = str(args.n_steps)
    import torch
    import csi_har_benchmark_pt as bench
    from ensemble_calibrate import scaler_for_model
    classes = sorted(os.environ.get('ACTS', 'FALL,IDLE,JUMP,RUN,STAND,WALK').split(','))
    enc = {c: i for i, c in enumerate(classes)}

    t0 = time.time()
    z = np.load(dataset_path(args.dataset) / 'dataset_har_activity.npz')
    X, y, rx = z['X'], z['y'], z['rx_ids']
    if X.shape[-1] == 8:
        X = X[..., :4]                                   # antenna 0
    hold = None
    if args.holdout_from:
        j = json.loads((BASE_DIR / args.holdout_from).read_text())
        sub = j.get('train_subset_indices')
        r = j['results']
        while isinstance(r, dict) and 'sim_test_indices' not in r:
            r = next(iter(r.values()))
        te = np.array(r['sim_test_indices'], int)
        hold = np.array(sub, int)[te] if sub else te      # indici nel npz
        print(f'  hold-out: {len(hold)} finestre su {len(y)}')
    # sigma^2 per posizione dal residuo delle finestre IDLE (stessa definizione dello stadio A di
    # sp_indicator_analysis: energia della parte variabile senza persona, corretta T/(T-1))
    T = X.shape[1]
    H_all = X[..., 0].astype(np.complex64) + 1j * X[..., 1].astype(np.complex64)
    dyn = (np.abs(H_all - H_all.mean(1, keepdims=True)) ** 2).mean((1, 2)) * T / (T - 1)
    sig2_rx = {int(r): float(np.median(dyn[(y == 'IDLE') & (rx == r)])) for r in np.unique(rx)}
    del H_all
    keep = np.isin(y, classes)
    if hold is not None:
        m = np.zeros(len(y), bool); m[hold] = True; keep &= m
    X, y, rx, dyn = X[keep], y[keep], rx[keep], dyn[keep]
    y_enc = np.array([enc[v] for v in y])
    # 1/12/2026 (multi-seed): piu' modelli in un passaggio. Lo scaler e' per modello; se coincidono si trasforma una volta.
    model_paths = [m for m in args.model.split(',') if m]; out_paths = [o for o in args.out.split(',') if o]
    if len(out_paths) != len(model_paths):
        raise SystemExit(f'--out deve avere {len(model_paths)} voci come --model')
    if args.save_logits and len(model_paths) > 1:
        raise SystemExit('--save-logits vale per un modello solo')
    scs = [scaler_for_model(BASE_DIR / m, None, classes) for m in model_paths]
    same_scaler = all(np.allclose(s.mean_, scs[0].mean_) and np.allclose(s.scale_, scs[0].scale_) for s in scs)
    sc = scs[0]
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = []
    for m in model_paths:
        mm = bench._load_model_from_ckpt(str(BASE_DIR / m), dev); mm.eval(); models.append(mm)
    model = models[0]
    if len(models) > 1:
        print(f'  {len(models)} modelli in un passaggio (scaler {"identico" if same_scaler else "per modello"})')
    levels = [float(v) for v in args.add_noise_db.split(',')]
    lb_db = None
    if args.linkgain:
        import pandas as pd
        lg = pd.read_csv(BASE_DIR / args.linkgain)
        anchor_db = float(pd.read_csv(BASE_DIR / args.linkgain_ref).path_gain_db.max()) if args.linkgain_ref else float(lg.path_gain_db.max())
        lb_db = {int(r.rx): max(0.0, float(anchor_db - r.path_gain_db)) for r in lg.itertuples()}
        levels = ['lb']
        print(f'  link budget: rumore per posizione 0-{max(lb_db.values()):.1f} dB ({args.linkgain}; ancora {anchor_db:.2f} dB'
              + (f' da {args.linkgain_ref}' if args.linkgain_ref else ' = max del dataset') + ')')
    logit_bias = None
    if args.logit_bias:
        logit_bias = np.zeros(len(classes), np.float32)
        for kv in args.logit_bias.split(','):
            c, b = kv.split(':'); logit_bias[enc[c.strip()]] = float(b)
        print(f'  correzione dei logit: {dict(zip(classes, logit_bias.tolist()))}')
    rng = np.random.default_rng(args.seed)
    for level in levels:
        if level == 'lb':
            k_rx = np.array([10 ** (lb_db[int(r)] / 10) for r in rx])
        else:
            k_rx = np.full(len(rx), 10 ** (level / 10))
        preds = [[] for _ in models]; logits_all = []
        with torch.no_grad():
            for k in range(0, len(X), args.chunk):
                Xc = X[k:k + args.chunk]
                kc = k_rx[k:k + args.chunk]
                if (kc > 1).any():   # rumore complesso bianco con E|n|^2 = (k-1) sigma^2 della posizione
                    Xc = Xc.copy()
                    sd = np.sqrt(np.array([(kk - 1) * sig2_rx[int(r)] for kk, r in zip(kc, rx[k:k + args.chunk])]) / 2)[:, None, None]
                    n = (rng.standard_normal(Xc.shape[:3]) + 1j * rng.standard_normal(Xc.shape[:3])) * sd
                    Hn = Xc[..., 0] + 1j * Xc[..., 1] + n
                    Xc[..., 0], Xc[..., 1], Xc[..., 2], Xc[..., 3] = Hn.real, Hn.imag, np.abs(Hn), np.angle(Hn)
                F0 = bench.augment_features(Xc, demean_amp=False)[..., 4:]
                shp = F0.shape
                Fs = None
                for mi, mdl in enumerate(models):
                    if Fs is None or not same_scaler:
                        Fs = scs[mi].transform(F0.reshape(-1, shp[-1])).reshape(shp).astype(np.float32)
                    for j in range(0, len(Fs), 32):
                        out = mdl(torch.from_numpy(Fs[j:j + 32]).to(dev))
                        if args.save_logits:
                            logits_all.append(out.cpu().numpy())
                        if logit_bias is not None:
                            out = out + torch.from_numpy(logit_bias).to(out.device)
                        preds[mi].append(out.argmax(1).cpu().numpy())
        p = np.concatenate(preds[0])
        # gamma per finestra dopo il rumore: (E|H_d|^2 + rumore aggiunto) / (k sigma^2) - 1
        sig = np.array([sig2_rx[int(r)] for r in rx])
        gamma = np.clip((dyn + (k_rx - 1) * sig) / (k_rx * sig) - 1, 1e-3, None)
        if args.save_logits:
            sl = BASE_DIR / args.save_logits
            if level == 'lb':
                sl = sl.with_name(sl.stem + '_lb' + sl.suffix)
            np.savez_compressed(sl, classes=np.array(classes), logits=np.concatenate(logits_all), true=y_enc,
                                rx=rx.astype(int), gamma_db=10 * np.log10(gamma), level=str(level))
            print(f'  logit salvati in {sl}')
        for mi in range(len(models)):
            a_mi = argparse.Namespace(**vars(args)); a_mi.model = model_paths[mi]; a_mi.out = out_paths[mi]
            write_outputs(a_mi, level, classes, enc, y, y_enc, np.concatenate(preds[mi]), rx, gamma, t0, lb_db, anchor_db if lb_db is not None else None)


def write_outputs(args, level, classes, enc, y, y_enc, p, rx, gamma, t0, lb_db=None, anchor_db=None):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    K = len(classes)
    cm = np.zeros((K, K), int)
    for t, q in zip(y_enc, p):
        cm[t, q] += 1
    ok = p == y_enc
    det = {
        'model': args.model, 'dataset': args.dataset, 'n': int(len(y)), 'acc': float(ok.mean()),
        'added_noise_db': level if level != 'lb' else 'per_rx_link_budget',
        'per_rx_added_db': lb_db, 'holdout': args.holdout_from,
        'anchor_db': anchor_db, 'linkgain_ref': args.linkgain_ref, 'logit_bias': args.logit_bias,
        'windows': {'gamma_db': np.round(10 * np.log10(gamma), 2).tolist(), 'true': y_enc.tolist(),
                    'pred': p.tolist(), 'rx': rx.astype(int).tolist()},
        'per_class': {c: [float(ok[y_enc == i].mean()), int((y_enc == i).sum())] for c, i in enc.items()},
        'confusion': {'classes': classes, 'rows_true_cols_pred': cm.tolist()},
        'per_group': {str(int(r)): [float(ok[rx == r].mean()), int((rx == r).sum())] for r in np.unique(rx)},
        'eval_time_s': time.time() - t0,
    }
    out = BASE_DIR / args.out
    if level == 'lb':
        out = out.with_name(out.stem + '_lb' + out.suffix)
    elif level > 0:
        out = out.with_name(out.stem + f'_n{level:g}' + out.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(det))
    # PDF della matrice, normalizzata per riga, come il benchmark
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(100 * cmn, cmap='Blues', vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f'{100 * cmn[i, j]:.0f}', ha='center', va='center', fontsize=8,
                    color='white' if cmn[i, j] > 0.55 else 'black')
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels([c.lower() for c in classes], rotation=45); ax.set_yticklabels([c.lower() for c in classes])
    ax.set_xlabel('predicted'); ax.set_ylabel('true')
    ax.set_title(f'{Path(args.model).parts[1]} su {args.dataset}: {100 * ok.mean():.1f}%', fontsize=9)
    fig.tight_layout(); fig.savefig(out.with_suffix('.pdf')); plt.close(fig)
    print(f'{args.model} su {args.dataset} ({"link budget" if level == "lb" else f"+{level:g} dB"}): acc {100 * ok.mean():.1f}%  n={len(y)}  '
          f'per classe {{{", ".join(f"{c}: {100 * v[0]:.0f}" for c, v in det["per_class"].items())}}}  ({det["eval_time_s"]:.0f} s)')
    print(f'-> {out}')


if __name__ == '__main__':
    main()
