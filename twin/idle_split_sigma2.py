#!/usr/bin/env python
"""sigma^2 del rumore IDLE per posizione da due meta' disgiunte delle 50 finestre IDLE (3/12/2026, revisione: punto 1 del
revisore, "predittore e riferimento condividono le finestre IDLE"). Per ogni dataset del twin completo (antenna 0) calcola,
con la definizione dello stadio A (media di |H - media sulle finestre|^2):
  sigma2_50   tutte le 50 finestre IDLE (deve coincidere con results/d10/antenna_s_check_positions.csv sigma2_a0)
  sigma2_A    finestre IDLE 1-25 (varianti v0..v24)      -> ingresso del predittore (pred_ours_idleA)
  sigma2_B    finestre IDLE 26-50 (varianti v25..v49)    -> riferimento acc_ref_idleB (le finestre che restano al riferimento)
Legge l'npz in streaming (come antenna_s_check.py) e si ferma alla fine del blocco IDLE (secondo blocco di righe).
Uscita: results/d10/idle_split_sigma2.csv. Uso: CUDA_VISIBLE_DEVICES= python src/idle_split_sigma2.py
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; BASE_DIR = ROOT; sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository
from antenna_s_check import stream_dataset, ROOMS, SORTED_V50  # noqa: E402

OUT = ROOT / 'results/d10/idle_split_sigma2.csv'


def process(ds):
    t0 = time.time(); acc = {}; seen_idle = False
    for i, lab, r, H0, _H1 in stream_dataset(ROOT / 'dataset' / ds):
        if lab != 'IDLE':
            if seen_idle:
                break
            continue
        seen_idle = True
        a = acc.setdefault(r, [])
        a.append(H0)
    rows = []
    for r, hs in sorted(acc.items()):
        if len(hs) != 50:
            raise ValueError(f'{ds} rx{r}: {len(hs)} finestre IDLE')
        H = np.stack(hs)                                        # ordine npz (lessicografico) -> variante SORTED_V50[j]
        v = np.array(SORTED_V50)
        def sig2(sel):
            X = H[sel]; return float(np.mean(np.abs(X - X.mean(0, keepdims=True)) ** 2))
        rows.append(dict(dataset=ds, rx=r, sigma2_50=sig2(np.ones(50, bool)), sigma2_A=sig2(v < 25), sigma2_B=sig2(v >= 25)))
    print(f'  {ds}: {len(rows)} posizioni in {(time.time() - t0) / 60:.1f} min', flush=True)
    return pd.DataFrame(rows)


def main():
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    for ds in [d for v in ROOMS.values() for d in v]:
        if len(done) and (done.dataset == ds).any():
            print(f'  {ds}: gia\' fatto, salto'); continue
        df = process(ds); done = pd.concat([done, df], ignore_index=True); done.to_csv(OUT, index=False, float_format='%.10g')
    chk = pd.read_csv(ROOT / 'results/d10/antenna_s_check_positions.csv')[['dataset', 'rx', 'sigma2_a0']]
    m = done.merge(chk, on=['dataset', 'rx']); d = 10 * np.log10(m.sigma2_50 / m.sigma2_a0)
    print(f'verifica sigma2_50 contro antenna_s_check: |Δ| max {np.abs(d).max():.2e} dB su {len(m)} posizioni')
    print(f'sigma2_A/sigma2_B in dB: media {np.mean(10*np.log10(done.sigma2_A/done.sigma2_B)):+.3f}, |.| max {np.abs(10*np.log10(done.sigma2_A/done.sigma2_B)).max():.3f}')
    print('->', OUT)


if __name__ == '__main__':
    main()
