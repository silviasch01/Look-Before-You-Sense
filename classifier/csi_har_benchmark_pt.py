#!/usr/bin/env python3
"""
csi_har_benchmark_pt.py
Benchmark CNN e Bidirectional-LSTM per Human Activity Recognition (HAR)
su dati CSI (Channel State Information) simulati e reali.
Versione PyTorch multi-GPU con DistributedDataParallel (DDP).

Pipeline dataset (equivalente a dataset.ipynb + notebook HAR):
  1. Legge H_activity_v*.csv raw da dataset_v2/ / dataset_real_v2/
  2. Costruisce e salva dataset_har.csv (cached; rigenerato con --rebuild)
  3. Carica da dataset_har.csv per il training (stesso flusso dei notebook)

Scenari eseguiti per ogni architettura:
  1. Train su sim (70/30) → test su sim
  2. Zero-shot: modello addestrato su sim applicato al dataset reale
  3. Train su reale (70/30) → test su reale

Uso single-GPU (equivalente al benchmark single):
    python csi_har_benchmark_pt.py --features doppler --activities FALL,IDLE,WALK

Uso multi-GPU con DDP (torchrun gestisce il lancio dei processi):
    torchrun --nproc_per_node=4 csi_har_benchmark_pt.py --features doppler
    torchrun --nproc_per_node=2 csi_har_benchmark_pt.py --features all --arch cnn

    NOTA: --batch-size è per-GPU; con 4 GPU e --batch-size 32 il batch effettivo è 128.

GPU specifiche (senza torchrun):
    python csi_har_benchmark_pt.py --gpu 0
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 csi_har_benchmark_pt.py
"""

import argparse
import datetime
import os
import time
import re
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ('twin', 'classifier', 'law')]   # sibling folders of this repository
from project_paths import dataset_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAZIONE — modifica qui per cambiare dataset o parametri di default
# ═══════════════════════════════════════════════════════════════════════════════

# ── Percorsi dataset (relativi alla directory dello script) ──────────────────
DIR_DATASET_SIM  = "dataset_v2"        # simulato: 4 posizioni RX
DIR_DATASET_REAL = "dataset_real_v2"   # reale:    posizione RX fissa

#DIR_DATASET_SIM  = "dataset"        # simulato: 4 posizioni RX
#DIR_DATASET_REAL = "dataset_real"   # reale:    posizione RX fissa



# ── Mapping attività → subdirectory ─────────────────────────────────────────
ACTIVITY_DIRS = {
    'FALL':  'fall_furnished',
    'IDLE':  'furnished_idle',
    'JUMP':  'jump_furnished',
    'RUN':   'run_furnished',
    'STAND': 'stand_furnished',
    'WALK':  'walk_furnished',
}

# ── Attività incluse di default ─────────────────────────────────────────────
# Per usarne un sottoinsieme: --activities FALL,RUN,STAND,WALK
DEFAULT_ACTIVITIES = ['FALL', 'IDLE', 'JUMP', 'RUN', 'STAND', 'WALK']

# ── Parametri dataset ────────────────────────────────────────────────────────
N_STEPS            = int(os.environ.get('ACQ_N_STEPS', 40))    # timestep per sample (revisione 2: --n-steps)
N_SC               = 1272  # subcarrier per timestep
N_FEATURES_RAW     = 4     # canali raw: RE, IM, AMP, PHASE (8 con due antenne: antenna 0 poi antenna 1)

# ── Feature Doppler attive ────────────────────────────────────────────────────
# Commentare una riga per escludere quella feature dal training.
# L'ordine determina l'indice nel tensore finale (dopo i 4 raw).
# Epoca 2 (4/11/2026): bin della FFT dell'inviluppo. Bin k = k/(T*dt): a 10 ms x 200 frame sono
# multipli di 0,5 Hz; con 5 bin (0,5-2,5 Hz) la cadenza della corsa (2,5-3,2 passi/s) restava fuori.
# Default 8 (0,5-4,0 Hz). I modelli storici a 140 ms vanno valutati con FFT_ENV_BINS=5.
N_FFT_ENV = int(os.environ.get('FFT_ENV_BINS', 8))

DOPPLER_FEATURES = [
    'dPHA_rel',           # dPHA / mean_t(|dPHA|) per SC — velocità di fase norm.
    'abs_dPHA_rel',       # |dPHA| / mean_t(|dPHA|) per SC — intensità Doppler norm.
    'dH_abs_rel',         # |ΔH| / mean_t(|ΔH|) per SC — variazione ampiezza norm.
    'rel_env_t',          # profilo temporale Doppler normalizzato (broadcast)
    'sign_frac_t',        # frazione SC con dPHA>0 — indicatore di direzione
    'kurt_env',           # kurtosis di env_t — alta per FALL (burst impulsivo)
    *[f'fft_env_{k}' for k in range(1, N_FFT_ENV + 1)],   # FFT di env_t, bin k = k/(T*dt): cadenza
    'sign_change_t',      # tasso inversioni direzione — WALK periodico, FALL basso
    'autocorr_env_1',     # autocorr rel_env a lag 1 — periodicità breve
    'autocorr_env_2',     # autocorr rel_env a lag 2
    'autocorr_env_3',     # autocorr rel_env a lag 3
    'delay_spread_norm',  # RMS delay spread da IFFT di H su SC — ricchezza multipath
    'sc_half_corr',       # correlazione Pearson tra semibande SC — coerenza freq.
    'delay_centroid_vel', # velocità del centroide di ritardo — dinamica multipath
    
    # ── Feature di energia assoluta — discriminano IDLE (H_d≈0) da attività bassa dinamica ──
    # Necessarie sempre: le feature Doppler sopra sono normalizzate sul proprio valor medio,
    # il che rende IDLE (H_d≈noise) e STAND (H_d piccolo) indistinguibili.
    # Con H_activity (subtract-mode none): IDLE ha |H_d|≈0, attività hanno |H_d|>0 → separazione netta.
    'log_amp_rms_t',      # log(1 + RMS_SC(|H_d|)) per step — cattura l'energia assoluta
    'amp_rms_t',          # RMS_SC(|H_d|) normalizzato per il massimo del campione — profilo
]

N_FEATURES_DOPPLER = N_FEATURES_RAW + len(DOPPLER_FEATURES)

# Feature aggiuntiva opt-in: velocita' di fase ASSOLUTA, log(1 + mean_SC|dPHA|)
# per step. Le feature di fase sopra sono tutte normalizzate sul proprio valor
# medio (scelta per la robustezza cross-room), e cosi' la velocita' -- cio' che
# distingue RUN da WALK -- sparisce. La fase non dipende dalla potenza, quindi
# il valore assoluto resta confrontabile fra stanze. Opt-in perche' i checkpoint
# esistenti hanno n_feat=20 e tutti gli script che li valutano ricalcolano le
# feature con augment_features: si attiva con --extra-dpha (training) o con la
# variabile d'ambiente EXTRA_DPHA=1 (script che caricano quel modello).
import os as _os
EXTRA_DPHA = _os.environ.get('EXTRA_DPHA', '0') == '1'
# Ablazione (revisione, M4): feature escluse, es. DROP_FEATURES=log_amp_rms_t,amp_rms_t.
# Come EXTRA_DPHA, un modello addestrato cosi' va valutato con la stessa variabile.
DROP_FEATURES = {f.strip() for f in _os.environ.get('DROP_FEATURES', '').split(',') if f.strip()}
# Augmentation senza leakage: indice della finestra originale e flag "copia" per ogni
# finestra di X_sim, usati dallo split 70/30 di run_architecture (None = nessuna copia).
AUG_ORIG = None
AUG_IS_COPY = None
CACHE_ORDER = None   # 1/12/2026: ordine delle righe della cache delle feature (--features-cache); None = nessuna cache

# Subtract mode: none=H_activity | dt=DT prior puro | dt_ema=DT-initialized EMA
#              | combined=H_combined grezzo (H_s+H_d), nessuna sottrazione:
#                le feature Doppler cancellano H_s per costruzione (differenze
#                temporali), quindi non serve stimare H_s via DT/EMA.
# Controllato da --subtract-mode CLI; impostato dinamicamente in main().
APPLY_STATIC_SUBTRACTION = False  # default; sovrascritto in main() da --subtract-mode

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING E PRE-PROCESSING  (equivalente a dataset.ipynb)
# ═══════════════════════════════════════════════════════════════════════════════

def _raw_csv_to_array(path: str) -> np.ndarray:
    """Legge H_activity_v{i}.csv → (N_STEPS, N_SC, N_FEATURES) float32."""
    steps = []
    with open(path) as fh:
        fh.readline()  # header: step;0;1;...;1271
        for line in fh:
            parts = line.rstrip('\n').split(';')
            sc_vals = [list(map(float, v.split(','))) for v in parts[1:]]
            steps.append(sc_vals)
    return np.array(steps, dtype=np.float32)


def _build_npz_from_raw(
    base_dir: str,
    activities: list[str],
    rx_indices: list[int] | None,
    npz_path: str,
) -> None:
    """Legge raw CSV e scrive direttamente il .npz — nessun file CSV intermedio.

    Pattern di file:
    - APPLY_STATIC_SUBTRACTION=False: H_activity_v*.csv (= H_d già pulita)
    - APPLY_STATIC_SUBTRACTION=True:
        IDLE     → H_activity_v*.csv  (= H_s grezzo; H_combined non esiste per IDLE,
                    dato che senza moto H_d≈0 e non c'è nulla da "combinare")
        non-IDLE → H_combined_v*.csv  (= H_s + H_d grezzo)
    Questo stesso pattern serve sia per dt/dt_ema (sottrazione H_s downstream)
    sia per combined (nessuna sottrazione: le feature Doppler cancellano H_s
    per costruzione via differenze temporali).
    """
    base = dataset_path(base_dir)
    X_list, y_list, rx_list = [], [], []

    for act in activities:
        act_dir = base / ACTIVITY_DIRS[act]

        if rx_indices is not None:
            search_dirs = [(act_dir / f'rx{rx}', rx) for rx in rx_indices]
        else:
            rx_subdirs = sorted(d for d in act_dir.glob('rx*') if d.is_dir())
            if rx_subdirs:
                search_dirs = [(d, int(d.name[2:])) for d in rx_subdirs]
            else:
                search_dirs = [(act_dir, 0)]

        pattern = ('H_combined_v*.csv'
                   if APPLY_STATIC_SUBTRACTION and act != 'IDLE'
                   else 'H_activity_v*.csv')

        n_act = 0
        for dir_path, rx_id in search_dirs:
            for raw_path in sorted(dir_path.glob(pattern)):
                if not re.search(r'_v\d+\.csv$', raw_path.name):   # *_a1.csv: generate_npz_datasets.py
                    continue
                H = _raw_csv_to_array(str(raw_path))
                if H.shape != (N_STEPS, N_SC, N_FEATURES_RAW):
                    print(f'  [WARN] shape inattesa {H.shape} — {raw_path}', file=sys.stderr)
                    continue
                X_list.append(H)
                y_list.append(act)
                rx_list.append(rx_id)
                n_act += 1
            if n_act == 0:
                print(f'  [WARN] nessun file {pattern} in {dir_path}', file=sys.stderr)

        print(f'  {act} [{pattern}]: {n_act} sample')

    X  = np.stack(X_list)
    y  = np.array(y_list)
    rx = np.array(rx_list, dtype=np.int32)
    np.savez_compressed(npz_path, X=X, y=y, rx_ids=rx)
    print(f'  → {npz_path}  shape={X.shape}')


# 13/11/2026: pre-tetto per dataset (finestre, stratificato per classe) applicato a ogni dataset simulato
# PRIMA della concatenazione, per tenere giu' la RAM con 50+ stanze (--max-train-windows taglia solo dopo).
# 0 = spento (comportamento di sempre). Si imposta con la variabile d'ambiente PRE_CAP_PER_DATASET.
PRE_CAP_PER_DATASET = int(os.environ.get('PRE_CAP_PER_DATASET', '0') or 0)


def _pre_cap(X, y, rx, cap, seed):
    if not cap or len(y) <= cap:
        return X, y, rx
    rs = np.random.RandomState(seed)
    frac = cap / len(y)
    keep = np.concatenate([rs.choice(np.where(y == c)[0], max(1, int(round(frac * (y == c).sum()))), replace=False)
                           for c in np.unique(y)])
    keep.sort()
    return X[keep], y[keep], rx[keep]


def load_dataset(
    base_dir: str,
    activities: list[str],
    rx_indices: list[int] | None = None,
    rebuild: bool = False,
    pre_cap: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uno o piu' dataset separati da virgola, concatenati.

    Serve alla Fase C: addestrare su 25 stanze dell'ensemble insieme e testare
    sulle 5 escluse. Gli rx_id di ogni dataset successivo sono spostati di
    1000*k, cosi' restano unici e da un rx_id si risale alla stanza
    (k = rx_id // 1000, posizione = rx_id % 1000): il dettaglio per rx di
    results.json diventa cosi' un dettaglio per (stanza, posizione).
    """
    parts = [d.strip() for d in base_dir.split(',') if d.strip()]
    if len(parts) == 1:
        return _load_one_dataset(parts[0], activities, rx_indices, rebuild)
    Xs, ys, rxs = [], [], []
    for k, d in enumerate(parts):
        X, y, rx = _load_one_dataset(d, activities, rx_indices, rebuild)
        n0 = len(y)
        X, y, rx = _pre_cap(X, y, rx, pre_cap, 1000 + k)
        Xs.append(X); ys.append(y); rxs.append(rx.astype(np.int64) + 1000 * k)
        print(f'  [{k:2d}] {Path(d).name}: {len(y)} campioni' + (f' (pre-tetto da {n0})' if len(y) < n0 else ''))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(rxs)


def _load_one_dataset(
    base_dir: str,
    activities: list[str],
    rx_indices: list[int] | None = None,
    rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carica dataset da .npz; se non esiste lo costruisce direttamente dai raw CSV."""
    import time
    _suffix  = 'combined' if APPLY_STATIC_SUBTRACTION else 'activity'
    npz_path = dataset_path(base_dir) / f'dataset_har_{_suffix}.npz'

    if rebuild and npz_path.exists():
        npz_path.unlink()

    if npz_path.exists():
        data    = np.load(str(npz_path), allow_pickle=True)
        X, y, rx_ids = data['X'], data['y'], data['rx_ids']
        missing = set(activities) - set(np.unique(y))
        if missing:
            print(f'  [INFO] attività mancanti nel .npz ({missing}) — ricostruzione...')
            npz_path.unlink()

    if not npz_path.exists():
        print(f'  Costruzione {npz_path.name} dai raw CSV...')
        t0 = time.time()
        _build_npz_from_raw(base_dir, activities, rx_indices, str(npz_path))
        print(f'  Build completato in {time.time()-t0:.1f}s')
        data    = np.load(str(npz_path), allow_pickle=True)
        X, y, rx_ids = data['X'], data['y'], data['rx_ids']

    t0   = time.time()
    mask = np.isin(y, activities)
    X, y, rx_ids = X[mask], y[mask], rx_ids[mask]
    if rx_indices is not None:
        rx_mask = np.isin(rx_ids, rx_indices)
        X, y, rx_ids = X[rx_mask], y[rx_mask], rx_ids[rx_mask]
    print(f'  Caricamento da {npz_path.name} in {time.time()-t0:.1f}s')
    print(f'  X shape : {X.shape}   classi: {np.unique(y)}')
    return X, y, rx_ids


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING DOPPLER  (da doppler_analysis.ipynb)
# ═══════════════════════════════════════════════════════════════════════════════

def subtract_static_prior(
    X: np.ndarray,
    y: np.ndarray,
    rx_ids: np.ndarray,
    H_s_map: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Sottrae il prior statico H_s per-receiver dal canale raw.

    H_s_map: dict {rx_id: (SC,) complex} — prior per ogni receiver.
    Se non fornito, viene stimato dai campioni IDLE di ogni receiver.
    Restituisce (X_d, H_s_map):
      X_d    — (N, T, SC, 4) con H_d = H - H_s^rx  (RE, IM, AMP, PHASE aggiornati)
      H_s_map — dict usato (da passare a REAL in zero-shot)
    """
    H_cx = X[..., 0].astype(np.float64) + 1j * X[..., 1].astype(np.float64)

    if H_s_map is None:
        H_s_map = {}
        for rx_id in np.unique(rx_ids):
            mask = (rx_ids == rx_id) & (y == 'IDLE')
            if not mask.any():
                raise ValueError(
                    f'Nessun campione IDLE per rx{rx_id}. '
                    'Includi IDLE nelle attività o passa H_s_map esplicitamente.'
                )
            H_s_map[rx_id] = H_cx[mask].mean(axis=(0, 1))
            print(f'  H_s^rx{rx_id} stimato da {mask.sum()} campioni IDLE  '
                  f'|H_s| medio={np.abs(H_s_map[rx_id]).mean():.4f}')

    H_d = H_cx.copy()
    for rx_id, H_s in H_s_map.items():
        m = (rx_ids == rx_id)
        H_d[m] = H_cx[m] - H_s[None, None, :]

    X_d = X.copy().astype(np.float32)
    X_d[..., 0] = H_d.real.astype(np.float32)
    X_d[..., 1] = H_d.imag.astype(np.float32)
    X_d[..., 2] = np.abs(H_d).astype(np.float32)
    X_d[..., 3] = np.angle(H_d).astype(np.float32)

    return X_d, H_s_map


EMA_ALPHA = 0.80   # smoothing factor (= alpha usato durante l'acquisizione)


def apply_dt_ema(
    X: np.ndarray,
    y: np.ndarray,
    rx_ids: np.ndarray,
    H_s_map: dict | None = None,
    alpha: float = EMA_ALPHA,
) -> tuple[np.ndarray, dict]:
    """DT-initialized EMA per-receiver.

    H_bg[0] = H_s^DT  (prior DT come warm-start)
    H_bg[t] = alpha * H_bg[t-1] + (1-alpha) * H[t]
    H_d[t]  = H[t] - H_bg[t]

    H_s_map=None  → stima H_s^DT dai campioni IDLE (SIM).
    H_s_map=<dict> → usa H_s^sim come init per REAL (zero-shot): l'EMA poi
                      adatta progressivamente al canale statico reale.
    Vettorizzato su N e SC; solo T=40 iterazioni Python.
    """
    H_cx = X[..., 0].astype(np.float64) + 1j * X[..., 1].astype(np.float64)  # (N, T, SC)

    if H_s_map is None:
        H_s_map = {}
        for rx_id in np.unique(rx_ids):
            mask = (rx_ids == rx_id) & (y == 'IDLE')
            if not mask.any():
                raise ValueError(
                    f'Nessun campione IDLE per rx{rx_id}. '
                    'Includi IDLE nelle attività o passa H_s_map esplicitamente.'
                )
            H_s_map[rx_id] = H_cx[mask].mean(axis=(0, 1))
            print(f'  H_s^DT rx{rx_id} da {mask.sum()} campioni IDLE  '
                  f'|H_s| medio={np.abs(H_s_map[rx_id]).mean():.4f}')

    X_d = np.zeros_like(X, dtype=np.float32)

    for rx_id, H_s in H_s_map.items():
        m = (rx_ids == rx_id)
        if not m.any():
            continue
        H_cx_rx = H_cx[m]                                       # (N_rx, T, SC)
        N_rx    = H_cx_rx.shape[0]
        H_bg    = np.tile(H_s[np.newaxis, :], (N_rx, 1))       # (N_rx, SC) init da DT
        for t in range(H_cx_rx.shape[1]):
            H_bg             = alpha * H_bg + (1 - alpha) * H_cx_rx[:, t, :]
            H_d_t            = H_cx_rx[:, t, :] - H_bg
            X_d[m, t, :, 0] = H_d_t.real.astype(np.float32)
            X_d[m, t, :, 1] = H_d_t.imag.astype(np.float32)
            X_d[m, t, :, 2] = np.abs(H_d_t).astype(np.float32)
            X_d[m, t, :, 3] = np.angle(H_d_t).astype(np.float32)

    return X_d, H_s_map


def augment_features(X: np.ndarray, demean_amp: bool = False, drop_raw: bool = False,
                     chunk: int | None = None) -> np.ndarray:
    """Feature Doppler calcolate A BLOCCHI di finestre (epoca 2, 5/11/2026).

    Tutte le feature sono per finestra, quindi il risultato e' identico a quello di
    _augment_features_block sull'intero array; cambia solo la memoria: la versione per blocco alloca
    ~2x l'uscita (lista dei canali + concatenazione), e a 200 frame per finestra l'uscita intera pesa
    centinaia di GB. Qui l'uscita e' allocata una volta e riempita blocco per blocco.
    drop_raw: senza i 4 canali raw (feature set 'doppler'), cosi' l'array resta contiguo senza copie.
    """
    chunk = chunk or int(os.environ.get('FEAT_CHUNK', 128))
    n = len(X)
    first = _augment_features_block(X[:min(chunk, n)], demean_amp)
    if drop_raw:
        first = first[..., N_FEATURES_RAW:]
    out = np.empty(X.shape[:-1] + (first.shape[-1],), np.float32)
    out[:len(first)] = first
    del first
    for i in range(chunk, n, chunk):
        blk = _augment_features_block(X[i:i + chunk], demean_amp)
        out[i:i + chunk] = blk[..., N_FEATURES_RAW:] if drop_raw else blk
    return out


def _fit_scaler_blocks(X: np.ndarray, chunk: int = 256) -> StandardScaler:
    """StandardScaler con partial_fit a blocchi: nessuna copia dell'array (epoca 2)."""
    sc = StandardScaler()
    n_feat = X.shape[-1]
    for i in range(0, len(X), chunk):
        sc.partial_fit(X[i:i + chunk].reshape(-1, n_feat))
    return sc


def _scale_inplace(X: np.ndarray, sc: StandardScaler, chunk: int = 256) -> np.ndarray:
    """(X - mean) / scale sul posto, a blocchi, in float32 (epoca 2)."""
    if X.dtype != np.float32 or not X.flags.c_contiguous:
        X = np.ascontiguousarray(X, dtype=np.float32)
    mean = sc.mean_.astype(np.float32); scale = sc.scale_.astype(np.float32)
    for i in range(0, len(X), chunk):
        blk = X[i:i + chunk]
        blk -= mean
        blk /= scale
    return X


def _permute_rows_inplace(X: np.ndarray, order: np.ndarray) -> None:
    """X[k] <- X_vecchio[order[k]] sul posto (cicli della permutazione): una sola riga di appoggio."""
    order = np.asarray(order)
    assert len(order) == len(X) and len(np.unique(order)) == len(X)
    done = np.zeros(len(order), bool)
    tmp = np.empty_like(X[0])
    for start in range(len(order)):
        if done[start]:
            continue
        if order[start] == start:
            done[start] = True
            continue
        tmp[...] = X[start]
        i = start
        while True:
            j = int(order[i]); done[i] = True
            if j == start:
                X[i] = tmp
                break
            X[i] = X[j]
            i = j


def _augment_features_block(X: np.ndarray, demean_amp: bool = False) -> np.ndarray:
    """Arricchisce l'input con feature Doppler scale-invarianti per il sim-to-real transfer.

    Input : (N, N_STEPS, N_SC, 4)  — canali raw: RE, IM, AMP, PHA
    demean_amp: se True, sottrae la media temporale per-SC di |H| prima di
        calcolare le feature di energia assoluta [22][23] (Gruppo D). Necessario
        con --subtract-mode combined, dove X = H_s+H_d grezzo: senza demean,
        |H| è dominato da H_s (dipendente da path-loss/posizione RX, non dal
        moto), e le feature [22][23] finiscono per codificare la posizione del
        ricevitore anziché l'attività. La media è calcolata sulla finestra
        stessa (T=40 step, H_s costante per costruzione), quindi non richiede
        una stima di H_s via DT/EMA — stesso principio delle feature Doppler
        differenziali [4]-[21], applicato qui via rimozione della componente DC
        invece che via differenza tra frame successivi.
    Output: (N, N_STEPS, N_SC, 24)  — raw + 20 canali Doppler:
        [4]  dPHA_rel      — dPHA / mean_t(|dPHA|) per SC (scale-invariante)
        [5]  abs_dPHA_rel  — |dPHA| / mean_t(|dPHA|) per SC (scale-invariante)
        [6]  dH_abs_rel    — |ΔH| / mean_t(|ΔH|) per SC (scale-invariante)
        [7]  rel_env_t     — profilo temporale Doppler normalizzato (broadcast)
        [8]  sign_frac_t   — frazione SC con dPHA>0
        [9]  kurt_env      — kurtosis temporale di env_t (broadcast): alta per FALL
        [10..]   fft_env[1..N_FFT_ENV] — FFT normalizzata di env_t (broadcast; default 8 bin)
        [15] sign_change_t — frazione SC con inversione di segno dPHA (broadcast)
        [16..18] autocorr_env[1..3] — autocorrelazione di rel_env_t a lag 1,2,3
        [19] delay_spread_norm_t   — RMS delay spread da IFFT di H lungo SC (broadcast)
        [20] sc_half_corr_t        — correlazione Pearson ampiezza tra semibande SC
        [21] delay_centroid_vel_t  — velocità del centroide di ritardo (broadcast)
        [22] log_amp_rms_t  — log(1+RMS_SC(|H|)) per step; scale-variant, discrimina IDLE
        [23] amp_rms_t      — RMS_SC(|H|)/max normalizzato per il campione
    """
    N, T, S, _ = X.shape

    H_cx     = X[..., 0].astype(np.float32) + 1j * X[..., 1].astype(np.float32)
    PHA_uw   = np.unwrap(X[..., 3].astype(np.float32), axis=1)

    _dPHA    = np.diff(PHA_uw, axis=1)
    dPHA     = np.concatenate([np.zeros((N, 1, S), np.float32), _dPHA], axis=1)
    abs_dPHA = np.abs(dPHA)

    _dH      = np.abs(np.diff(H_cx, axis=1)).astype(np.float32)
    dH_abs   = np.concatenate([np.zeros((N, 1, S), np.float32), _dH], axis=1)

    # Normalizzazione per-SC lungo l'asse temporale: rimuove il guadagno assoluto
    # per subcarrier (dipendente da hardware/geometria), mantiene il profilo temporale
    dPHA_rel     = dPHA     / (abs_dPHA.mean(axis=1, keepdims=True) + 1e-6)
    abs_dPHA_rel = abs_dPHA / (abs_dPHA.mean(axis=1, keepdims=True) + 1e-6)
    dH_abs_rel   = dH_abs   / (dH_abs.mean(axis=1, keepdims=True) + 1e-6)

    # rel_env_t: profilo temporale Doppler normalizzato — scale-invariante
    env_t_seq = abs_dPHA.mean(axis=2)                                          # (N, T)
    mean_env  = env_t_seq.mean(axis=1, keepdims=True) + 1e-6
    rel_env_t = np.broadcast_to(
        (env_t_seq / mean_env)[:, :, None], (N, T, S)
    ).copy().astype(np.float32)

    # sign_frac_t: frazione di SC con dPHA>0 — indicatore di direzione
    sign_frac_bc = np.broadcast_to(
        (dPHA > 0).astype(np.float32).mean(axis=2)[:, :, None], (N, T, S)
    ).copy().astype(np.float32)

    # kurtosis temporale di env_t — scale-invariante, alta per FALL (burst)
    mu_e    = env_t_seq.mean(axis=1, keepdims=True)
    sig_e   = env_t_seq.std(axis=1, keepdims=True) + 1e-6
    kurt    = ((((env_t_seq - mu_e) / sig_e) ** 4).mean(axis=1) - 3)          # (N,)
    kurt_bc = np.broadcast_to(kurt[:, None, None], (N, T, S)).copy().astype(np.float32)

    # FFT di env_t — bin 1..5 catturano periodicità del passo (domain-invariante)
    fft_mag  = np.abs(np.fft.rfft(env_t_seq, axis=1))[:, 1:N_FFT_ENV + 1]     # (N, N_FFT_ENV)
    fft_norm = fft_mag / (fft_mag.max(axis=1, keepdims=True) + 1e-6)
    fft_channels = [
        np.broadcast_to(fft_norm[:, k, None, None], (N, T, S)).copy().astype(np.float32)
        for k in range(N_FFT_ENV)
    ]

    # sign_change_t: tasso di inversione di direzione Doppler per step — scale-invariante
    # WALK: inversioni regolari al ritmo del passo; FALL: basso; STAND: random
    dPHA_prev      = np.concatenate([np.zeros((N, 1, S), np.float32), dPHA[:, :-1, :]], axis=1)
    sign_change    = (dPHA * dPHA_prev < 0).astype(np.float32).mean(axis=2)   # (N, T)
    sign_change_bc = np.broadcast_to(
        sign_change[:, :, None], (N, T, S)
    ).copy().astype(np.float32)

    # autocorrelazione di rel_env_t a lag 1,2,3 — scale-invariante
    # WALK: alta (periodica); FALL: negativa ai lag brevi (burst poi calo)
    rel_env_seq   = rel_env_t[:, :, 0]                                         # (N, T)
    var_env       = rel_env_seq.var(axis=1) + 1e-6                             # (N,)
    autocorr_channels = []
    for lag in (1, 2, 3):
        r = (rel_env_seq[:, :-lag] * rel_env_seq[:, lag:]).mean(axis=1) / var_env
        autocorr_channels.append(
            np.broadcast_to(r[:, None, None], (N, T, S)).copy().astype(np.float32)
        )

    # ── Features frequenziali cross-SC (sfruttano la struttura spettrale di H) ─

    # delay_spread_norm_t: RMS delay spread normalizzato — cattura ricchezza di multipath
    # IFFT di H lungo axis SC → power delay profile; spread aumenta con corpo in scatter
    H_delay    = np.fft.ifft(H_cx, axis=2)                                     # (N, T, S)
    delay_pow  = np.abs(H_delay).astype(np.float32) ** 2                       # (N, T, S)
    total_pow  = delay_pow.sum(axis=2, keepdims=True) + 1e-6
    bins_norm  = (np.arange(S, dtype=np.float32) / S)[None, None, :]           # (1, 1, S)
    centroid   = (delay_pow / total_pow * bins_norm).sum(axis=2)               # (N, T)
    spread     = np.sqrt(
        ((delay_pow / total_pow) * (bins_norm - centroid[:, :, None]) ** 2).sum(axis=2)
    )                                                                           # (N, T) scale-inv
    spread_rel = spread / (spread.mean(axis=1, keepdims=True) + 1e-6)
    spread_bc  = np.broadcast_to(spread_rel[:, :, None], (N, T, S)).copy().astype(np.float32)

    # sc_half_corr_t: correlazione Pearson tra ampiezza della prima e seconda metà SC
    # Canale flat (1 path dominante) → corr ≈ 1; scatter corporeo → corr scende
    AMP  = X[..., 2].astype(np.float32)                                        # (N, T, S)
    half = S // 2
    A1   = AMP[:, :, :half] - AMP[:, :, :half].mean(axis=2, keepdims=True)
    A2   = AMP[:, :, half:] - AMP[:, :, half:].mean(axis=2, keepdims=True)
    sc_corr = (A1 * A2).sum(axis=2) / (
        np.sqrt((A1 ** 2).sum(axis=2) * (A2 ** 2).sum(axis=2)) + 1e-6
    )                                                                           # (N, T)
    sc_corr_bc = np.broadcast_to(sc_corr[:, :, None], (N, T, S)).copy().astype(np.float32)

    # delay_centroid_vel_t: velocità del centroide di ritardo — cattura dinamica del multipath
    # FALL: velocità non nulla poi zero; WALK: periodica; IDLE: ~zero
    d_centroid   = np.diff(centroid, axis=1)                                   # (N, T-1)
    d_centroid   = np.concatenate(
        [np.zeros((N, 1), np.float32), d_centroid.astype(np.float32)], axis=1
    )                                                                           # (N, T)
    vel_rel      = d_centroid / (np.abs(d_centroid).mean(axis=1, keepdims=True) + 1e-6)
    vel_bc       = np.broadcast_to(vel_rel[:, :, None], (N, T, S)).copy().astype(np.float32)

    # ── Feature di energia assoluta (scale-variant) ──────────────────────────
    # Nota: queste feature non sono normalizzate intra-campione — il loro valore
    # assoluto è informativo. Dopo StandardScaler (fit su sim), IDLE si colloca
    # sistematicamente più in basso rispetto alle attività con H_d non trascurabile.
    AMP_raw = X[..., 2].astype(np.float32)                                  # (N, T, S)
    if demean_amp:
        # Rimuove la componente statica per-SC (H_s, costante sulla finestra):
        # isola la fluttuazione temporale dovuta al moto senza stimare H_s.
        AMP_raw = AMP_raw - AMP_raw.mean(axis=1, keepdims=True)
    amp_rms_t_seq = np.sqrt((AMP_raw ** 2).mean(axis=2))                    # (N, T)
    # log(1+x): comprime la scala e mantiene la separazione IDLE vs non-IDLE
    log_amp_seq = np.log1p(amp_rms_t_seq).astype(np.float32)               # (N, T)
    log_amp_bc  = np.broadcast_to(log_amp_seq[:, :, None], (N, T, S)).copy().astype(np.float32)
    # profilo normalizzato sul max del campione: preserva la forma temporale relativa
    amp_rms_max = amp_rms_t_seq.max(axis=1, keepdims=True) + 1e-6
    amp_rms_rel = (amp_rms_t_seq / amp_rms_max).astype(np.float32)         # (N, T)
    amp_rms_bc  = np.broadcast_to(amp_rms_rel[:, :, None], (N, T, S)).copy().astype(np.float32)

    _all = {
        'dPHA_rel':           dPHA_rel,
        'abs_dPHA_rel':       abs_dPHA_rel,
        'dH_abs_rel':         dH_abs_rel,
        'rel_env_t':          rel_env_t,
        'sign_frac_t':        sign_frac_bc,
        'kurt_env':           kurt_bc,
        **{f'fft_env_{k + 1}': fft_channels[k] for k in range(N_FFT_ENV)},
        'sign_change_t':      sign_change_bc,
        'autocorr_env_1':     autocorr_channels[0],
        'autocorr_env_2':     autocorr_channels[1],
        'autocorr_env_3':     autocorr_channels[2],
        'delay_spread_norm':  spread_bc,
        'sc_half_corr':       sc_corr_bc,
        'delay_centroid_vel': vel_bc,
        'log_amp_rms_t':      log_amp_bc,
        'amp_rms_t':          amp_rms_bc,
    }
    unknown = DROP_FEATURES - set(_all)
    if unknown:
        raise SystemExit(f'DROP_FEATURES: feature sconosciute {sorted(unknown)}')
    chans = [_all[k][..., None] for k in DOPPLER_FEATURES if k not in DROP_FEATURES]
    if EXTRA_DPHA:
        abs_dpha_seq = np.log1p(abs_dPHA.mean(axis=2)).astype(np.float32)        # (N, T)
        chans.append(np.broadcast_to(abs_dpha_seq[:, :, None], (N, T, S)).copy()[..., None])
    return np.concatenate([X.astype(np.float32)] + chans, axis=-1)


# ═══════════════════════════════════════════════════════════════════════════════
# ARCHITETTURE  (single-GPU, nessuna strategy)
# ═══════════════════════════════════════════════════════════════════════════════

class CNN(nn.Module):
    """CNN 2D per HAR su CSI. Input atteso: (N, T, SC, F); il forward permuta a (N, F, T, SC)."""

    def __init__(self, n_feat: int, num_classes: int, ceil_pool: bool = False):
        super().__init__()
        # ceil_pool: i cinque MaxPool(2) dimezzano l'asse del tempo per difetto (40 -> 20, 10, 5, 2, 1);
        # con finestre di 14 frame (--truncate-steps 14, controllo della revisione 2) il quarto blocco
        # riceve T=1 e produce T=0. Con ceil_mode la dimensione 1 resta 1 (14 -> 7, 4, 2, 1, 1).
        # Resta False per T >= 32, cosi' i modelli gia' addestrati non cambiano; salvato nel checkpoint.
        self.ceil_pool = ceil_pool

        def _block(in_c, out_c, dilation=1):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=dilation, dilation=dilation),
                nn.LeakyReLU(0.1),
                nn.BatchNorm2d(out_c),
                nn.MaxPool2d(2, ceil_mode=ceil_pool),
            )

        self.features = nn.Sequential(
            _block(n_feat, 64),
            _block(64,  128),
            _block(128, 256),
            _block(256, 256),
            _block(256, 512, dilation=2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2)          # (N, T, SC, F) → (N, F, T, SC)
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)


class BiLSTM(nn.Module):
    """Bidirectional LSTM per HAR su CSI. Input atteso: (N, T, SC*F)."""

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.proj  = nn.Linear(in_features, 256)
        self.lstm1 = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.bn1   = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(256,  64, batch_first=True, bidirectional=True)
        self.bn2   = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.proj(x))                               # (N, T, 256)
        x, _ = self.lstm1(x)                                   # (N, T, 256)
        x = self.bn1(x.permute(0, 2, 1)).permute(0, 2, 1)     # BN su dim feature
        x = self.drop1(x)
        x, _ = self.lstm2(x)                                   # (N, T, 128)
        x = x[:, -1, :]                                        # ultimo timestep
        x = self.bn2(x)
        x = self.drop2(x)
        return self.classifier(x)


class Transformer(nn.Module):
    """Transformer encoder per HAR su CSI. Input: (N, T, SC*F)."""

    def __init__(self, in_features: int, num_classes: int,
                 d_model: int = 128, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_features, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder    = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                enable_nested_tensor=False)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.proj(x))    # (N, T, d_model)
        x = self.encoder(x)          # (N, T, d_model)
        x = x.mean(dim=1)            # mean pooling su T
        return self.classifier(x)


CNN_CEIL_POOL = False   # impostato da --truncate-steps < 32 (vedi CNN.ceil_pool)
TRAIN_SUBSET_IDX = None  # indici (nel set caricato) tenuti da --max-train-windows, per eval_cm.py


def build_cnn(n_feat: int, num_classes: int) -> tuple:
    """Restituisce (model, lr) per la CNN."""
    return CNN(n_feat, num_classes, ceil_pool=CNN_CEIL_POOL), 3e-4


def build_lstm(in_features: int, num_classes: int) -> tuple:
    """Restituisce (model, lr) per il BiLSTM."""
    return BiLSTM(in_features, num_classes), 5e-4


def build_transformer(in_features: int, num_classes: int) -> tuple:
    """Restituisce (model, lr) per il Transformer encoder."""
    return Transformer(in_features, num_classes), 3e-4


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_and_save(
    model: nn.Module,
    lr: float,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    save_path: str,
    epochs: int = 200,
    batch_size: int = 4,
    device: torch.device = torch.device('cpu'),
    arch: str = '',
    n_feat: int = 0,
    num_classes: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Addestra model e salva il best checkpoint. Supporta DDP se world_size > 1.

    Con DDP: batch_size è per-GPU, il batch effettivo = batch_size * world_size.
    Solo rank 0 salva checkpoint, stampa progress e decide l'early stopping;
    il segnale di stop viene broadcastato agli altri rank.
    """
    model = model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[device.index])

    base_model = model.module if world_size > 1 else model

    dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
        loader  = DataLoader(dataset, batch_size=batch_size, sampler=sampler, pin_memory=True)
    else:
        loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                             pin_memory=device.type == 'cuda')

    Xv    = torch.from_numpy(X_val).float()   # kept on CPU, moved in mini-batches
    yv    = torch.from_numpy(y_val).long()

    opt       = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.7, patience=3, min_lr=1e-5
    )

    best_acc     = 0.0
    patience_ctr = 0
    PATIENCE     = 25

    for epoch in range(1, epochs + 1):
        if world_size > 1:
            sampler.set_epoch(epoch)  # garantisce shuffle diverso per ogni epoch

        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)

        # Tutti i rank calcolano le metriche di val (stesso risultato dopo DDP sync)
        model.eval()
        with torch.no_grad():
            _parts = [base_model(Xv[i:i+batch_size].to(device)).cpu()
                      for i in range(0, len(Xv), batch_size)]
            logits   = torch.cat(_parts)
            val_loss = F.cross_entropy(logits, yv).item()
            val_acc  = (logits.argmax(1) == yv).float().mean().item()

        scheduler.step(val_loss)
        lr_now = opt.param_groups[0]['lr']

        # Solo rank 0 salva e stampa; poi broadcasta la decisione di stop
        if rank == 0:
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(
                    {'arch': arch, 'n_feat': n_feat, 'num_classes': num_classes,
                     'ceil_pool': bool(getattr(model, 'ceil_pool', False)),
                     'state_dict': base_model.state_dict()},
                    save_path,
                )
                patience_ctr = 0
                marker = ' ← best'
            else:
                patience_ctr += 1
                marker = f' (patience {patience_ctr}/{PATIENCE})'

            if epoch % 10 == 0 or epoch == 1:
                print(f'  Epoch {epoch:4d}/{epochs}  '
                      f'loss={total_loss/len(X_train):.4f}  val_loss={val_loss:.4f}  '
                      f'val_acc={val_acc*100:.1f}%  lr={lr_now:.1e}{marker}')

        # Sincronizza il segnale di early stopping da rank 0 a tutti gli altri
        if world_size > 1:
            stop = torch.tensor([patience_ctr >= PATIENCE], dtype=torch.bool, device=device)
            dist.broadcast(stop, src=0)
            if stop.item():
                if rank == 0:
                    print(f'  Early stopping a epoch {epoch}  (best val_acc={best_acc*100:.1f}%)')
                break
        elif patience_ctr >= PATIENCE:
            print(f'  Early stopping a epoch {epoch}  (best val_acc={best_acc*100:.1f}%)')
            break

    if rank == 0:
        print(f'  Best val_acc: {best_acc*100:.1f}%  → {save_path}')

    # Barriera: assicura che rank 0 abbia scritto il checkpoint prima che gli altri
    # procedano a leggere/valutare il modello salvato.
    if world_size > 1:
        dist.barrier()


# ═══════════════════════════════════════════════════════════════════════════════
# VALUTAZIONE E PLOT
# ═══════════════════════════════════════════════════════════════════════════════

def _load_model_from_ckpt(path: str, device: torch.device) -> nn.Module:
    """Ricostruisce il modello dal checkpoint salvato da train_and_save."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch, n_feat, num_classes = ckpt['arch'], ckpt['n_feat'], ckpt['num_classes']
    if arch == 'CNN':
        model = CNN(n_feat, num_classes, ceil_pool=ckpt.get('ceil_pool', False))
    elif arch == 'TRANSFORMER':
        model = Transformer(N_SC * n_feat, num_classes)
    else:
        model = BiLSTM(N_SC * n_feat, num_classes)
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval()


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_enc: LabelEncoder,
    title: str,
    save_prefix: str,
    out_dir: str,
    accuracy: float,
) -> None:
    """Plotta e salva la confusion matrix normalizzata."""
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    class_labels = label_enc.classes_
    fig, ax = plt.subplots(figsize=(max(6, len(class_labels)), max(5, len(class_labels) - 1)))
    sns.heatmap(
        cm_norm,
        annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_labels, yticklabels=class_labels,
        annot_kws={'size': 12},
        vmin=0, vmax=1,
        ax=ax,
    )
    ax.set_ylabel('True Label', fontsize=14)
    ax.set_xlabel('Predicted Label', fontsize=14)
    #ax.set_title(f'{title}  acc={accuracy * 100:.1f}%', fontsize=13)
    ax.tick_params(axis='x', labelsize=11, rotation=30)
    ax.tick_params(axis='y', labelsize=11, rotation=0)
    fig.tight_layout()
    pdf_path = os.path.join(out_dir, f'{save_prefix}.pdf')
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'  Figura salvata → {pdf_path}')


def evaluate_and_plot(
    model_path: str,
    X: np.ndarray,
    y_enc: np.ndarray,
    label_enc: LabelEncoder,
    title: str,
    save_prefix: str,
    out_dir: str,
    device: torch.device = torch.device('cpu'),
    groups: np.ndarray | None = None,
    extra: dict | None = None,
) -> float:
    """Carica il best model PyTorch, predice su X, plotta e salva la confusion matrix.

    `extra`, se passato, viene riempito con il dettaglio: recall per classe e --
    se `groups` e' dato, tipicamente gli rx_id -- accuratezza per gruppo. Serve
    perche' un'accuratezza aggregata invariante puo' nascondere spostamenti che
    si compensano fra classi o fra posizioni: e' la verifica che distingue
    "l'ambiente non conta" da "due effetti opposti si annullano". Il valore di
    ritorno resta lo scalare, per non cambiare lo schema di results.json.
    """
    model = _load_model_from_ckpt(model_path, device)
    Xt = torch.from_numpy(X).float()
    _bs = 32
    with torch.no_grad():
        parts = [model(Xt[i:i+_bs].to(device)).cpu() for i in range(0, len(Xt), _bs)]
        logits = torch.cat(parts)
    y_pred   = logits.argmax(1).numpy()
    accuracy = float(np.mean(y_pred == y_enc))
    print(f'  Accuratezza [{title}]: {accuracy * 100:.1f}%')
    _plot_confusion_matrix(y_enc, y_pred, label_enc, title, save_prefix, out_dir, accuracy)
    if extra is not None:
        ok = (y_pred == y_enc)
        extra['n'] = int(len(y_enc))
        extra['per_class'] = {str(label_enc.classes_[c]): [float(ok[y_enc == c].mean()),
                                                            int((y_enc == c).sum())]
                              for c in np.unique(y_enc)}
        # matrice di confusione in numeri: nei PDF non e' estraibile, e per
        # decidere COSA migliorare serve sapere chi si confonde con chi
        ncl = len(label_enc.classes_)
        cm = np.zeros((ncl, ncl), dtype=int)
        np.add.at(cm, (y_enc, y_pred), 1)
        extra['confusion'] = {'classes': [str(c) for c in label_enc.classes_],
                              'rows_true_cols_pred': cm.tolist()}
        print('    per classe: ' + '  '.join(
            f'{k} {100*v[0]:.1f}%' for k, v in extra['per_class'].items()))
        if groups is not None:
            g = np.asarray(groups)
            extra['per_group'] = {str(u): [float(ok[g == u].mean()), int((g == u).sum())]
                                  for u in np.unique(g)}
            if len(extra['per_group']) > 1:
                print('    per rx:     ' + '  '.join(
                    f'rx{k} {100*v[0]:.1f}%' for k, v in extra['per_group'].items()))
    return accuracy


def _print_section(title: str) -> None:
    print(f'\n{"═" * 70}')
    print(f'  {title}')
    print(f'{"═" * 70}')


def _print_class_dist(prefix: str, le: LabelEncoder, y_enc: np.ndarray) -> None:
    classes, counts = np.unique(y_enc, return_counts=True)
    dist = '  '.join(f'{le.classes_[c]}:{n}' for c, n in zip(classes, counts))
    print(f'{prefix}  {dist}')


# ═══════════════════════════════════════════════════════════════════════════════
# SCENARI
# ═══════════════════════════════════════════════════════════════════════════════

def _sim_split(y_sim_enc, rx_sim):
    """Split train/test del sim (seme 42), identico in run_architecture e nella cache delle feature (1/12/2026).
    Ritorna tr_idx, te_idx (indici nell'ordine di caricamento), y_tr, y_te, rx_te."""
    if AUG_ORIG is None:
        idx = np.arange(len(y_sim_enc))
        np.random.seed(42)
        np.random.shuffle(idx)
        # Epoca 2: gli rx id seguono lo split (matrice di confusione del sim-test per posizione) e la
        # copia pre-mescolata non resta viva: a 200 frame per finestra ogni copia pesa centinaia di GB.
        # Stesso split di prima: train_test_split applica la stessa permutazione a tutti gli array.
        _rx = rx_sim[idx] if rx_sim is not None else np.zeros(len(idx), int)
        # stessa permutazione di prima (train_test_split la applica a tutti gli array): X non si passa
        _, _, y_tr, y_te, rx_tr, rx_te, tr_idx, te_idx = train_test_split(
            idx, y_sim_enc[idx], _rx, idx, test_size=0.3, random_state=42,
        )
    else:
        # Con le copie aumentate lo split si fa sulle finestre ORIGINALI: tutte le copie di
        # una finestra stanno dalla stessa parte, e il test contiene solo originali.
        groups = np.unique(AUG_ORIG)
        rs = np.random.RandomState(42)
        te_g = np.zeros(groups.max() + 1, bool)
        te_g[rs.choice(groups, int(round(0.3 * len(groups))), replace=False)] = True
        tr_idx = np.where(~te_g[AUG_ORIG])[0]
        te_idx = np.where(te_g[AUG_ORIG] & ~AUG_IS_COPY)[0]
        rs.shuffle(tr_idx)
        y_tr, y_te = y_sim_enc[tr_idx], y_sim_enc[te_idx]
        rx_te = rx_sim[te_idx] if rx_sim is not None else np.zeros(len(te_idx), int)
    return tr_idx, te_idx, y_tr, y_te, rx_te


def _sim_order(tr_idx, te_idx, n):
    """ordine delle righe di X dopo lo split: train, test, resto (copie aumentate delle finestre di test)."""
    _rest = np.setdiff1d(np.arange(n), np.concatenate([tr_idx, te_idx]))
    return np.concatenate([tr_idx, te_idx, _rest])


def _features_cache_save(d, X_sim_f, y_sim, rx_sim, X_real_f, y_real, rx_real, scaler, meta, rank=0):
    """1/12/2026 (multi-seed): salva le feature scalate su disco, X_sim gia' nell'ordine dello split (cosi' chi la
    carica in memmap non deve permutare), piu' etichette, rx, AUG_*, scaler e meta. done.json chiude la scrittura."""
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    y_enc = LabelEncoder().fit(y_sim).transform(y_sim)
    tr_idx, te_idx, *_ = _sim_split(y_enc, rx_sim)
    order = _sim_order(tr_idx, te_idx, len(y_sim))
    t0 = time.time()
    out = np.lib.format.open_memmap(d / 'X_sim.npy', mode='w+', dtype=np.float32, shape=X_sim_f.shape)
    for k in range(0, len(order), 64):
        out[k:k + 64] = X_sim_f[order[k:k + 64]]
    out.flush(); del out
    np.save(d / 'order.npy', order); np.save(d / 'y_sim.npy', y_sim); np.save(d / 'rx_sim.npy', rx_sim)
    if X_real_f is not None:
        np.save(d / 'X_real.npy', np.ascontiguousarray(X_real_f, dtype=np.float32)); np.save(d / 'y_real.npy', y_real); np.save(d / 'rx_real.npy', rx_real)
    if AUG_ORIG is not None:
        np.save(d / 'aug_orig.npy', AUG_ORIG); np.save(d / 'aug_is_copy.npy', AUG_IS_COPY)
    np.savez(d / 'scaler.npz', mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_)
    import json as _json
    meta = dict(meta, shape_sim=list(X_sim_f.shape), shape_real=(list(X_real_f.shape) if X_real_f is not None else None),
                train_subset_indices=TRAIN_SUBSET_IDX, written=datetime.datetime.now().isoformat(timespec='seconds'), seconds=time.time() - t0)
    (d / 'meta.json').write_text(_json.dumps(meta, indent=1))
    (d / 'done.json').write_text(_json.dumps({'ok': True}))
    if rank == 0:
        print(f'  cache delle feature scritta in {d} ({X_sim_f.nbytes / 2**30:.0f} GiB, {time.time() - t0:.0f} s)')


def _features_cache_load(d, rank=0):
    """carica la cache: X_sim come memmap copy-on-write (nessuna copia in RAM, page cache condivisa fra processi)."""
    global AUG_ORIG, AUG_IS_COPY, CACHE_ORDER, TRAIN_SUBSET_IDX
    import json as _json
    d = Path(d); meta = _json.loads((d / 'meta.json').read_text())
    X_sim = np.load(d / 'X_sim.npy', mmap_mode='c'); y_sim = np.load(d / 'y_sim.npy', allow_pickle=True); rx_sim = np.load(d / 'rx_sim.npy')
    if (d / 'X_real.npy').exists():
        X_real = np.load(d / 'X_real.npy'); y_real = np.load(d / 'y_real.npy', allow_pickle=True); rx_real = np.load(d / 'rx_real.npy')
    else:
        X_real = y_real = rx_real = None
    if (d / 'aug_orig.npy').exists():
        AUG_ORIG = np.load(d / 'aug_orig.npy'); AUG_IS_COPY = np.load(d / 'aug_is_copy.npy')
    CACHE_ORDER = np.load(d / 'order.npy'); TRAIN_SUBSET_IDX = meta.get('train_subset_indices')
    z = np.load(d / 'scaler.npz'); sc = StandardScaler(); sc.mean_, sc.scale_, sc.var_ = z['mean'], z['scale'], z['var']; sc.n_features_in_ = len(z['mean'])
    if rank == 0:
        print(f'  cache delle feature da {d}: X_sim {X_sim.shape} (memmap), X_real {None if X_real is None else X_real.shape}; '
              f'scritta il {meta.get("written")} da {meta.get("dataset_sim_n")} dataset sim')
    return X_sim, y_sim, rx_sim, X_real, y_real, rx_real, sc, meta


def run_architecture(
    arch: str,
    X_sim: np.ndarray,
    y_sim: np.ndarray,
    X_real: np.ndarray,
    y_real: np.ndarray,
    label_enc_sim: LabelEncoder,
    figs_dir: str,
    models_dir: str,
    epochs: int,
    batch_size: int,
    features: str = 'raw',
    eval_only: bool = False,
    enable_real_training: bool = True,
    device: torch.device = torch.device('cpu'),
    rank: int = 0,
    world_size: int = 1,
    subtract_tag: str = '',
    rx_real: np.ndarray | None = None,
    rx_sim: np.ndarray | None = None,
) -> dict[str, float]:
    """Esegue i 3 scenari per un'architettura (CNN o LSTM).

    figs_dir   → dove vengono salvati i PDF delle confusion matrix
    models_dir → dove vengono salvati/cercati i file .pt

    eval_only=True: salta il training e genera solo le confusion matrix dai
    modelli già presenti in models_dir. Il test set è ricostruito con lo
    stesso seed del training (random_state=42) per valutare sugli stessi campioni.
    """
    tag        = f'{arch.lower()}_{features}' + (f'_{subtract_tag}' if subtract_tag else '')
    feat_label = {'raw': 'raw', 'doppler': 'Doppler only', 'all': 'raw+Doppler'}[features]
    results    = {}

    n_feat = X_sim.shape[-1]

    def maybe_reshape(X):
        if arch in ('LSTM', 'TRANSFORMER'):
            return X.reshape(len(X), N_STEPS, N_SC * n_feat)
        return X

    num_classes = len(label_enc_sim.classes_)

    # ── Scenario 1: train su sim → test su sim ───────────────────────────────
    if rank == 0:
        _print_section(f'{arch} — Scenario 1: train su sim / test su sim')

    y_sim_enc = label_enc_sim.transform(y_sim)

    tr_idx, te_idx, y_tr, y_te, rx_te = _sim_split(y_sim_enc, rx_sim)   # 1/12/2026: fattorizzato (serve anche alla cache)
    results['sim_test_indices'] = [int(i) for i in te_idx]   # epoca 2: per rivalutare lo stesso hold-out (eval_cm.py)
    # Epoca 2: niente copie di X (centinaia di GB a 200 frame). Le righe vengono riordinate SUL POSTO
    # (train, poi test, poi le copie aumentate delle finestre di test, scartate) e X_tr/X_te sono viste.
    # X_sim del chiamante resta riordinato: con un solo feature set non viene riusato.
    _order = _sim_order(tr_idx, te_idx, len(X_sim))
    if CACHE_ORDER is not None:
        # 1/12/2026: X_sim e' la cache su disco (memmap copy-on-write), gia' salvata in quest'ordine: non si tocca
        assert np.array_equal(_order, CACHE_ORDER), 'cache delle feature salvata con uno split diverso da quello corrente'
    else:
        _permute_rows_inplace(X_sim, _order)
    X_tr, X_te = X_sim[:len(tr_idx)], X_sim[len(tr_idx):len(tr_idx) + len(te_idx)]
    X_tr_r, X_te_r = maybe_reshape(X_tr), maybe_reshape(X_te)

    if rank == 0:
        print(f'\n  Test: {X_te_r.shape}')
        _print_class_dist('  Test ', label_enc_sim, y_te)

    model_sim_path = os.path.join(models_dir, f'{tag}_sim.pt')
    if eval_only:
        if rank == 0:
            if not os.path.exists(model_sim_path):
                print(f'  [SKIP] model not found: {model_sim_path}')
            else:
                _st = {}
                results['sim_test'] = evaluate_and_plot(
                    model_sim_path, X_te_r, y_te,
                    label_enc_sim,
                    title=f'{arch} [{feat_label}] — sim test',
                    save_prefix=f'cm_{tag}_train_sim_test_sim',
                    out_dir=figs_dir, device=device, groups=rx_te, extra=_st,
                )
                results['sim_test_detail'] = _st      # epoca 2: matrice "stessa stanza"
    else:
        in_feat = n_feat if arch == 'CNN' else N_SC * n_feat
        if rank == 0:
            print(f'  Train: {X_tr_r.shape}')
            _print_class_dist('  Train', label_enc_sim, y_tr)
        if arch == 'CNN':
            model, lr = build_cnn(n_feat, num_classes)
        elif arch == 'TRANSFORMER':
            model, lr = build_transformer(in_feat, num_classes)
        else:
            model, lr = build_lstm(in_feat, num_classes)
        if rank == 0:
            print(model)
        _t_train = time.time()
        train_and_save(model, lr, X_tr_r, y_tr, X_te_r, y_te, model_sim_path,
                       epochs, batch_size, device=device,
                       arch=arch, n_feat=n_feat, num_classes=num_classes,
                       rank=rank, world_size=world_size)
        results['train_time_s'] = time.time() - _t_train     # epoca 2: contabilita' dei costi
        if rank == 0:
            _st = {}
            results['sim_test'] = evaluate_and_plot(
                model_sim_path, X_te_r, y_te,
                label_enc_sim,
                title=f'{arch} [{feat_label}] — sim test',
                save_prefix=f'cm_{tag}_train_sim_test_sim',
                out_dir=figs_dir, device=device, groups=rx_te, extra=_st,
            )
            results['sim_test_detail'] = _st          # epoca 2: matrice "stessa stanza"
        if world_size > 1:
            dist.barrier()

    # ── Scenario 2: zero-shot su reale ──────────────────────────────────────
    if rank == 0:
        _print_section(f'{arch} — Scenario 2: zero-shot su reale')

    y_real_enc_sim = label_enc_sim.transform(y_real)
    X_real_r = maybe_reshape(X_real)

    if rank == 0:
        if not os.path.exists(model_sim_path):
            print(f'  [SKIP] model not found: {model_sim_path}')
        else:
            _zs: dict = {}
            _t_eval = time.time()
            results['zeroshot_real'] = evaluate_and_plot(
                model_sim_path, X_real_r, y_real_enc_sim,
                label_enc_sim,
                title=f'{arch} [{feat_label}] — zero-shot real',
                save_prefix=f'cm_{tag}_train_sim_test_real',
                out_dir=figs_dir, device=device,
                groups=rx_real, extra=_zs,
            )
            results['eval_real_time_s'] = time.time() - _t_eval     # epoca 2
            results['zeroshot_real_detail'] = _zs

    # ── Scenario 3: train su reale → test su reale ──────────────────────────
    if not enable_real_training:
        if rank == 0:
            print('\n  [SKIP] Scenario 3 disabilitato (usa --train-real per abilitarlo)')
        return results

    if rank == 0:
        _print_section(f'{arch} — Scenario 3: train su reale / test su reale')

    le_real    = LabelEncoder().fit(y_real)
    y_real_enc = le_real.transform(y_real)

    idx_r = np.arange(len(X_real))
    np.random.seed(42)
    np.random.shuffle(idx_r)
    X_real_sh = X_real[idx_r]
    y_real_sh  = y_real_enc[idx_r]

    X_tr_r2, X_te_r2, y_tr_r2, y_te_r2 = train_test_split(
        X_real_sh, y_real_sh, test_size=0.3, random_state=42,
    )
    X_tr_r2, X_te_r2 = maybe_reshape(X_tr_r2), maybe_reshape(X_te_r2)

    nc_real = len(le_real.classes_)
    model_real_path = os.path.join(models_dir, f'{tag}_real.pt')
    if eval_only:
        if rank == 0:
            print(f'\n  Test: {X_te_r2.shape}')
            _print_class_dist('  Test ', le_real, y_te_r2)
            if not os.path.exists(model_real_path):
                print(f'  [SKIP] model not found: {model_real_path}')
            else:
                results['real_trained'] = evaluate_and_plot(
                    model_real_path, X_te_r2, y_te_r2,
                    le_real,
                    title=f'{arch} [{feat_label}] — trained on real',
                    save_prefix=f'cm_{tag}_train_real_test_real',
                    out_dir=figs_dir, device=device,
                )
    else:
        in_feat = n_feat if arch == 'CNN' else N_SC * n_feat
        if rank == 0:
            print(f'\n  Train: {X_tr_r2.shape}  |  Test: {X_te_r2.shape}')
            _print_class_dist('  Train', le_real, y_tr_r2)
            _print_class_dist('  Test ', le_real, y_te_r2)
        if arch == 'CNN':
            model_r, lr = build_cnn(n_feat, nc_real)
        elif arch == 'TRANSFORMER':
            model_r, lr = build_transformer(in_feat, nc_real)
        else:
            model_r, lr = build_lstm(in_feat, nc_real)
        train_and_save(model_r, lr, X_tr_r2, y_tr_r2, X_te_r2, y_te_r2,
                       model_real_path, epochs, batch_size, device=device,
                       arch=arch, n_feat=n_feat, num_classes=nc_real,
                       rank=rank, world_size=world_size)
        if rank == 0:
            results['real_trained'] = evaluate_and_plot(
                model_real_path, X_te_r2, y_te_r2,
                le_real,
                title=f'{arch} [{feat_label}] — trained on real',
                save_prefix=f'cm_{tag}_train_real_test_real',
                out_dir=figs_dir, device=device,
            )
        if world_size > 1:
            dist.barrier()

    return results


def _sklearn_featurize(X: np.ndarray) -> np.ndarray:
    """(N, T, SC, F) → (N, T * 2 * F): mean e std su SC per preservare la dinamica temporale."""
    mu  = X.mean(axis=2)   # (N, T, F)
    std = X.std(axis=2)    # (N, T, F)
    return np.concatenate([mu, std], axis=2).reshape(len(X), -1)


def run_sklearn_arch(
    arch: str,
    X_sim: np.ndarray,
    y_sim: np.ndarray,
    X_real: np.ndarray,
    y_real: np.ndarray,
    label_enc_sim: LabelEncoder,
    figs_dir: str,
    models_dir: str,
    features: str = 'doppler',
    enable_real_training: bool = True,
    rank: int = 0,
    subtract_tag: str = '',
) -> dict[str, float]:
    """Esegue i 3 scenari per RF o SVM (sklearn, single-process, rank-0 only)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    import joblib

    if rank != 0:
        return {}

    tag        = f'{arch.lower()}_{features}' + (f'_{subtract_tag}' if subtract_tag else '')
    feat_label = {'raw': 'raw', 'doppler': 'Doppler only', 'all': 'raw+Doppler'}[features]
    results: dict[str, float] = {}

    X_sim_fl  = _sklearn_featurize(X_sim)
    X_real_fl = _sklearn_featurize(X_real)
    y_sim_enc  = label_enc_sim.transform(y_sim)
    y_real_enc = label_enc_sim.transform(y_real)

    def _build():
        if arch == 'RF':
            return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
        return SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42)

    # Scenario 1: train su sim, test su sim
    _print_section(f'{arch} — Scenario 1: train su sim / test su sim')
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sim_fl, y_sim_enc, test_size=0.3, random_state=42,
    )
    print(f'  Train: {X_tr.shape}  |  Test: {X_te.shape}')
    clf = _build()
    clf.fit(X_tr, y_tr)
    y_pred_te          = clf.predict(X_te)
    results['sim_test'] = float(np.mean(y_pred_te == y_te))
    print(f'  Sim test acc: {results["sim_test"]*100:.1f}%')
    joblib.dump(clf, os.path.join(models_dir, f'{tag}_sim.pkl'))
    _plot_confusion_matrix(
        y_te, y_pred_te, label_enc_sim,
        title=f'{arch} [{feat_label}] — sim test',
        save_prefix=f'cm_{tag}_train_sim_test_sim',
        out_dir=figs_dir, accuracy=results['sim_test'],
    )

    # Scenario 2: zero-shot su reale (stesso modello addestrato su sim)
    _print_section(f'{arch} — Scenario 2: zero-shot su reale')
    print(f'  Real: {X_real_fl.shape}')
    y_pred_real            = clf.predict(X_real_fl)
    results['zeroshot_real'] = float(np.mean(y_pred_real == y_real_enc))
    print(f'  Zero-shot acc: {results["zeroshot_real"]*100:.1f}%')
    _plot_confusion_matrix(
        y_real_enc, y_pred_real, label_enc_sim,
        title=f'{arch} [{feat_label}] — zero-shot real',
        save_prefix=f'cm_{tag}_train_sim_test_real',
        out_dir=figs_dir, accuracy=results['zeroshot_real'],
    )

    # Scenario 3: train su reale, test su reale
    if enable_real_training:
        _print_section(f'{arch} — Scenario 3: train su reale / test su reale')
        le_real     = LabelEncoder().fit(y_real)
        y_real_enc2 = le_real.transform(y_real)
        X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
            X_real_fl, y_real_enc2, test_size=0.3, random_state=42,
        )
        print(f'  Train: {X_tr_r.shape}  |  Test: {X_te_r.shape}')
        clf_r = _build()
        clf_r.fit(X_tr_r, y_tr_r)
        y_pred_r            = clf_r.predict(X_te_r)
        results['real_trained'] = float(np.mean(y_pred_r == y_te_r))
        print(f'  Real trained acc: {results["real_trained"]*100:.1f}%')
        _plot_confusion_matrix(
            y_te_r, y_pred_r, le_real,
            title=f'{arch} [{feat_label}] — trained on real',
            save_prefix=f'cm_{tag}_train_real_test_real',
            out_dir=figs_dir, accuracy=results['real_trained'],
        )

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def setup_ddp(gpu: str | None) -> tuple:
    """Inizializza DDP se lanciato con torchrun, altrimenti single-GPU/CPU.

    Returns: (device, rank, world_size)
      - Con torchrun: LOCAL_RANK determina la GPU di questo processo.
      - Senza torchrun: rank=0, world_size=1, comportamento identico al single-GPU.
    """
    local_rank = int(os.environ.get('LOCAL_RANK', -1))

    if local_rank >= 0:
        # Modalità DDP — lanciato con torchrun
        if gpu is not None:
            os.environ.setdefault('CUDA_VISIBLE_DEVICES', gpu)
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
        dist.init_process_group(backend='nccl', device_id=device,
                                timeout=datetime.timedelta(hours=4))
        rank       = dist.get_rank()
        world_size = dist.get_world_size()
        # cuDNN check su ogni rank (stesso problema del path single-GPU)
        try:
            nn.LSTM(1, 1).to(device)
        except RuntimeError as exc:
            if 'cuDNN' in str(exc):
                torch.backends.cudnn.enabled = False
                if rank == 0:
                    print('[WARN] cuDNN incompatibile — disabilitato')
        if rank == 0:
            names = [torch.cuda.get_device_name(i) for i in range(world_size)]
            print(f'DDP attivo: {world_size} GPU  {names}')
    else:
        # Modalità single-GPU / CPU
        if gpu is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu
        if torch.cuda.is_available():
            device = torch.device('cuda')
            names  = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            print(f'GPU disponibili: {names}  — uso cuda:0')
            try:
                nn.LSTM(1, 1).to(device)
            except RuntimeError as exc:
                if 'cuDNN' in str(exc):
                    torch.backends.cudnn.enabled = False
                    print('[WARN] cuDNN incompatibile — disabilitato')
        else:
            device = torch.device('cpu')
            print('Nessuna GPU trovata — uso CPU.')
        rank = 0
        world_size = 1

    return device, rank, world_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--arch',
        default='both',
        help='Architettura/e: cnn, lstm, transformer, rf, svm — separati da virgola; '
             'oppure both (=cnn,lstm) o all (=tutti)',
    )
    parser.add_argument(
        '--activities',
        default=','.join(DEFAULT_ACTIVITIES),
        help='Classi da includere, separate da virgola',
    )
    parser.add_argument('--epochs',     type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument(
        '--eval-only', action='store_true',
        help='Salta il training: genera solo le confusion matrix dai modelli .pt già presenti',
    )
    parser.add_argument(
        '--train-real', action='store_true',
        help='Abilita anche lo Scenario 3: train su reale / test su reale (default: disabilitato)',
    )
    parser.add_argument(
        '--rebuild', action='store_true',
        help='Rigenera dataset_har.csv dai file raw anche se già presente',
    )
    parser.add_argument(
        '--features', default='all',
        help='raw,doppler,all separati da virgola. Es. --features doppler,all  (default: all)',
    )
    parser.add_argument(
        '--stride-sc', type=int, default=1, metavar='S',
        help='Sottocampiona subcarrier ogni S passi (es. 4 → 1272→318 SC). Default: 1 (nessun subsampling)',
    )
    parser.add_argument(
        '--gpu', default=None,
        help='GPU da usare, es. 0, 1, 0,1  (default: tutte le GPU disponibili)',
    )
    parser.add_argument(
        '--dataset-sim', default=DIR_DATASET_SIM,
        help=f'Directory dataset simulato (default: {DIR_DATASET_SIM})',
    )
    parser.add_argument(
        '--dataset-real', default=DIR_DATASET_REAL,
        help=f'Directory dataset reale (default: {DIR_DATASET_REAL})',
    )
    parser.add_argument('--drop-features', default=None,
                        help='feature Doppler da escludere (virgola), es. log_amp_rms_t,amp_rms_t (ablazione M4). '
                             'Il modello va valutato con DROP_FEATURES=... nell ambiente')
    parser.add_argument('--max-real-windows', type=int, default=0,
                        help='epoca 2: sottocampiona il dataset reale (stratificato rx x classe) prima delle feature; '
                             '0 = tutto. Lo zero-shot completo lo fa eval_cm.py a blocchi')
    parser.add_argument('--max-train-windows', type=int, default=None,
                        help='sottocampiona il dataset sim a N finestre, stratificato per stanza x classe '
                             '(controllo a parita di dati, M7)')
    parser.add_argument('--augment', type=int, default=0,
                        help='copie aumentate per finestra (rumore fino a +--aug-noise-db, guadagno +-3 dB): baseline M7')
    parser.add_argument('--aug-noise-db', type=float, default=6.0,
                        help='rumore massimo aggiunto nelle copie aumentate, in dB sopra quello del dataset '
                             '(default 6: SNR 18-12 dB). Revisione 2, M5: 30 copre i deficit di link budget '
                             'misurati (corridoio 31,5 dB), SNR 18 -> -12 dB')
    parser.add_argument('--impair-train', default=None,
                        help='livello di impairment hardware nelle copie aumentate (csi_impairments.LEVELS), M8')
    parser.add_argument('--frontend', choices=['none', 'raw', 'sanitized', 'ratio'], default='none',
                        help='catena di un ricevitore reale (csi_impairments.frontend): canale totale, '
                             'impairment nelle copie aumentate (--impair-train), sanitizzazione (sanitized), '
                             'rimozione della statica dalla finestra invece dell oracolo. Su sim e real. '
                             'ratio: CSI ratio delle due antenne (npz a 8 canali), impairment comuni alle '
                             'due antenne e cancellati dal rapporto (revisione 2, M3)')
    parser.add_argument('--n-steps', type=int, default=None,
                        help='frame per finestra del dataset (default 40 o ACQ_N_STEPS): revisione 2, M4')
    parser.add_argument('--truncate-steps', type=int, default=None,
                        help='usa solo i primi K frame di ogni finestra (controllo della durata della '
                             'finestra: 14 frame a 140 ms = 2 s, come 200 a 10 ms). Revisione 2, M4')
    parser.add_argument('--aug-seed', type=int, default=0)
    parser.add_argument('--features-cache', default=None, metavar='DIR',
                        help='1/12/2026 (multi-seed): cartella della cache delle feature scalate. Se contiene done.json si '
                             'carica (X_sim in memmap, niente npz/feature/scaler: stessi dati per piu'' seed, anche in parallelo); '
                             'altrimenti si calcola tutto come sempre e si scrive la cache prima del training')
    parser.add_argument('--cache-only', action='store_true', help='con --features-cache: scrive la cache ed esce')
    parser.add_argument('--seed', type=int, default=None,
                        help='1/12/2026 (multi-seed): seme di torch (inizializzazione e ordine dei batch). Lo split dei dati '
                             'resta np.random.seed(42): stessi dati. None = non seminato, come il modello del paper')
    parser.add_argument(
        '--extra-dpha', action='store_true',
        help='aggiunge la feature di velocita di fase assoluta (21 canali Doppler). '
             'Un modello addestrato cosi va valutato con EXTRA_DPHA=1 nell ambiente',
    )
    parser.add_argument(
        '--tag', default=None,
        help='nome della cartella in figs/ e models/ al posto di <sim>-<real>; '
             'obbligatorio in pratica quando --dataset-sim/--dataset-real sono liste',
    )
    parser.add_argument(
        '--models-from', default=None, metavar='TAG',
        help='carica i checkpoint da models/TAG/ invece di models/<sim>-<real>/. '
             'Serve a valutare con --eval-only un modello gia addestrato su un '
             'ambiente di test nuovo, senza riaddestrarlo: il modello sim dipende '
             'solo da --dataset-sim. Es: --models-from '
             'dataset_v3_noris_rndmot-dataset_open_space_room_grid_noris_rndmot',
    )
    parser.add_argument(
        '--rx-sim', type=int, default=-1, metavar='N',
        help='Receiver SIM da usare (0-3); -1 = tutti i receiver (default: -1)',
    )
    parser.add_argument(
        '--subtract-mode',
        choices=['none', 'dt', 'dt_ema', 'combined'],
        default='none',
        help='Modalità sottrazione H_s: none=H_activity (default), '
             'dt=DT prior puro, dt_ema=EMA inizializzata col prior DT, '
             'combined=H_combined grezzo (H_s+H_d) senza sottrazione, le '
             'feature Doppler cancellano H_s per costruzione',
    )
    parser.add_argument(
        '--ema-alpha', type=float, default=EMA_ALPHA, metavar='A',
        help=f'Fattore smoothing EMA per --subtract-mode dt_ema (default: {EMA_ALPHA})',
    )
    args = parser.parse_args()
    if args.seed is not None:   # 1/12/2026 (multi-seed): stessi dati, diversa inizializzazione e ordine dei batch
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        print(f'  --seed {args.seed}: torch seminato (split dei dati invariato, 42)')
    subtract_mode = args.subtract_mode
    global APPLY_STATIC_SUBTRACTION
    APPLY_STATIC_SUBTRACTION = (subtract_mode != 'none')
    rx_sim_filter = None if args.rx_sim < 0 else [args.rx_sim]
    global EXTRA_DPHA, DROP_FEATURES, AUG_ORIG, AUG_IS_COPY, N_STEPS, CNN_CEIL_POOL, TRAIN_SUBSET_IDX
    if args.n_steps:
        N_STEPS = args.n_steps                      # prima di load_dataset (ricostruzione dai CSV)
        os.environ['ACQ_N_STEPS'] = str(N_STEPS)
    if args.extra_dpha:
        EXTRA_DPHA = True
    if args.drop_features:
        DROP_FEATURES = {f.strip() for f in args.drop_features.split(',') if f.strip()}

    activities  = [a.strip().upper() for a in args.activities.split(',') if a.strip()]
    _VALID_FEAT = {'raw', 'doppler', 'all'}
    features_list = [f.strip() for f in args.features.split(',') if f.strip()]
    invalid = [f for f in features_list if f not in _VALID_FEAT]
    if invalid:
        parser.error(f'--features valori non validi: {invalid}  (scegli tra: raw, doppler, all)')
    _DEEP_ARCHS    = ['CNN', 'LSTM', 'TRANSFORMER']
    _SKLEARN_ARCHS = ['RF', 'SVM']
    _ALL_ARCHS     = _DEEP_ARCHS + _SKLEARN_ARCHS
    _VALID_ARCHS   = {a.lower() for a in _ALL_ARCHS} | {'both', 'all'}
    if args.arch == 'both':
        archs = ['CNN', 'LSTM']
    elif args.arch == 'all':
        archs = _ALL_ARCHS
    else:
        tokens = [t.strip().lower() for t in args.arch.split(',') if t.strip()]
        invalid = [t for t in tokens if t not in _VALID_ARCHS - {'both', 'all'}]
        if invalid:
            parser.error(f'--arch valori non validi: {invalid}  (scegli tra: {", ".join(sorted(_VALID_ARCHS))})')
        archs = [t.upper() for t in tokens]
    acts_tag    = '_'.join(sorted(activities))
    sc_tag      = f'_sc{args.stride_sc}' if args.stride_sc > 1 else ''
    sub_tag     = '' if subtract_mode == 'none' else f'_{subtract_mode}'
    # Con liste di dataset il tag automatico diventerebbe un nome di 30 cartelle:
    # --tag lo sostituisce (es. ens_fold0). Le liste sono comunque in results.json.
    dataset_tag = args.tag or (Path(args.dataset_sim).name + '-' + Path(args.dataset_real).name
                               + sc_tag + sub_tag)
    figs_dir   = os.path.join('figs',   dataset_tag, acts_tag)
    # models_dir dipende da --dataset-real, ma il modello "sim" non ne dipende:
    # e' addestrato solo su --dataset-sim. Valutare lo stesso modello su piu'
    # ambienti di test (pilot A2, Fase C) richiederebbe quindi un
    # riaddestramento identico per ciascuno, oppure --eval-only che non trova il
    # checkpoint perche' il tag e' cambiato. --models-from punta alla cartella
    # di un tag gia' addestrato e rende quel caso un solo comando.
    models_dir = os.path.join('models', args.models_from or dataset_tag, acts_tag)
    # Rank non ancora noto; usiamo LOCAL_RANK direttamente (0 in modalità single-GPU)
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:
        os.makedirs(figs_dir,   exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

    device, rank, world_size = setup_ddp(args.gpu)
    if rank == 0:
        print(f'PyTorch {torch.__version__}')
        if world_size > 1:
            print(f'Batch effettivo per architettura: {args.batch_size * world_size} '
                  f'({args.batch_size} × {world_size} GPU)')

    # 1/12/2026 (multi-seed): cache delle feature gia' calcolate e scalate -> si saltano npz, feature e scaler
    _cache = Path(args.features_cache) if args.features_cache else None
    _cache_loaded = _cache is not None and (_cache / 'done.json').exists()
    _cache_scaler = _cache_meta = None
    if _cache_loaded:
        if rank == 0:
            _print_section('Cache delle feature (--features-cache)')
        X_sim, y_sim, rx_sim, X_real, y_real, rx_real, _cache_scaler, _cache_meta = _features_cache_load(_cache, rank)
    # In DDP: rank 0 fa tutto il pre-processing pesante (CSV → .npz), barrier,
    # poi tutti i rank caricano dal .npz (fast path, quasi istantaneo).
    # Questo copre: rebuild esplicito, CSV mancante, .npz mancante.
    if _cache_loaded:
        pass
    elif world_size > 1:
        if rank == 0:
            _print_section('Pre-processing dataset simulato')
            print(f'  Base dir : {args.dataset_sim}')
            print(f'  Attività : {activities}')
            X_sim, y_sim, rx_sim = load_dataset(
                args.dataset_sim, activities,
                rx_indices=rx_sim_filter,
                rebuild=args.rebuild,
                pre_cap=PRE_CAP_PER_DATASET,
            )
            print(f'  rx_id    : {np.unique(rx_sim)}')
            _print_section('Pre-processing dataset reale')
            print(f'  Base dir : {args.dataset_real}')
            X_real, y_real, rx_real = load_dataset(
                args.dataset_real, activities,
                rx_indices=None,
                rebuild=args.rebuild,
            )
        dist.barrier()   # rank 1-3 aspettano qui finché rank 0 ha scritto i .npz
        if rank != 0:
            X_sim, y_sim, rx_sim = load_dataset(
                args.dataset_sim, activities,
                rx_indices=rx_sim_filter,
                rebuild=False,
                pre_cap=PRE_CAP_PER_DATASET,
            )
            X_real, y_real, rx_real = load_dataset(
                args.dataset_real, activities,
                rx_indices=None,
                rebuild=False,
            )
    else:
        # Single-GPU: carica normalmente
        if rank == 0:
            _print_section('Pre-processing dataset simulato')
            print(f'  Base dir : {args.dataset_sim}')
            print(f'  Attività : {activities}')
        X_sim, y_sim, rx_sim = load_dataset(
            args.dataset_sim, activities,
            rx_indices=rx_sim_filter,
            rebuild=args.rebuild,
            pre_cap=PRE_CAP_PER_DATASET,
        )
        if rank == 0:
            print(f'  rx_id    : {np.unique(rx_sim)}')
            _print_section('Pre-processing dataset reale')
            print(f'  Base dir : {args.dataset_real}')
        X_real, y_real, rx_real = load_dataset(
            args.dataset_real, activities,
            rx_indices=None,
            rebuild=args.rebuild,
        )

    if args.max_real_windows and X_real is not None and len(y_real) > args.max_real_windows:
        rs_ = np.random.RandomState(1)
        keys_ = np.array([f'{a}|{b}' for a, b in zip(rx_real, y_real)])
        frac_ = args.max_real_windows / len(y_real)
        keep_ = np.concatenate([rs_.choice(np.where(keys_ == k_)[0],
                                           max(1, int(round(frac_ * (keys_ == k_).sum()))), replace=False)
                                for k_ in np.unique(keys_)])
        keep_.sort()
        X_real, y_real, rx_real = X_real[keep_], y_real[keep_], rx_real[keep_]
        if rank == 0:
            print(f'  --max-real-windows: {len(y_real)} finestre reali (stratificate per rx x classe)')
    # ── Revisione: parita' di dati, augmentation, impairment, sanitizzazione ──
    if args.max_train_windows and len(y_sim) > args.max_train_windows and not args.eval_only and not _cache_loaded:
        rs_ = np.random.RandomState(0)
        room_ = rx_sim // 1000
        keys_ = np.array([f'{a}|{b}' for a, b in zip(room_, y_sim)])
        frac_ = args.max_train_windows / len(y_sim)
        keep_ = np.concatenate([rs_.choice(np.where(keys_ == k_)[0],
                                           max(1, int(round(frac_ * (keys_ == k_).sum()))), replace=False)
                                for k_ in np.unique(keys_)])
        keep_.sort()
        X_sim, y_sim, rx_sim = X_sim[keep_], y_sim[keep_], rx_sim[keep_]
        TRAIN_SUBSET_IDX = [int(i) for i in keep_]
        if rank == 0:
            print(f'  --max-train-windows: {len(y_sim)} finestre (stratificate per stanza x classe)')
    if args.impair_train and (not args.augment or args.frontend == 'none'):
        raise SystemExit('--impair-train richiede --augment N e --frontend raw|sanitized|ratio')
    # Revisione 2: finestra troncata (controllo della durata) e dataset a due antenne.
    # Senza --frontend ratio si usa l'antenna 0: i canali 4..7 vengono scartati.
    if args.truncate_steps:
        X_sim = np.ascontiguousarray(X_sim[:, :args.truncate_steps])
        if X_real is not None:
            X_real = np.ascontiguousarray(X_real[:, :args.truncate_steps])
        N_STEPS = args.truncate_steps
        if N_STEPS < 32:
            CNN_CEIL_POOL = True
        if rank == 0:
            print(f'  --truncate-steps: finestre di {N_STEPS} frame'
                  + (' (CNN con MaxPool ceil_mode: 14 -> 7, 4, 2, 1, 1 sul tempo)' if N_STEPS < 32 else ''))
    _n_ant = _cache_meta['n_ant'] if _cache_loaded else X_sim.shape[-1] // N_FEATURES_RAW
    if args.frontend == 'ratio' and _n_ant < 2:
        raise SystemExit('--frontend ratio richiede un dataset a due antenne (npz a 8 canali)')
    if _n_ant > 1 and args.frontend != 'ratio' and not _cache_loaded:
        X_sim = np.ascontiguousarray(X_sim[..., :N_FEATURES_RAW])
        if X_real is not None:
            X_real = np.ascontiguousarray(X_real[..., :N_FEATURES_RAW])
        if rank == 0:
            print(f'  dataset a {_n_ant} antenne, --frontend {args.frontend}: uso l antenna 0')
    _fe = args.frontend != 'none'
    _fe_kw = dict(sanitize_frames=(args.frontend == 'sanitized'), mode=('ratio' if args.frontend == 'ratio' else 'siso'))
    if _fe:
        import csi_impairments as _ci
        _rng_fe = np.random.default_rng(args.aug_seed + 1)
        hs_sim_ = _ci.hs_per_rx(X_sim, y_sim, rx_sim)
        if X_real is not None:
            X_real = _ci.frontend(X_real, y_real, rx_real, _ci.hs_per_rx(X_real, y_real, rx_real), **_fe_kw)
    if args.augment and not args.eval_only and not _cache_loaded:
        import csi_impairments as _ci
        if X_sim.shape[-1] != N_FEATURES_RAW:
            raise SystemExit('--augment non e implementato sui dataset a due antenne')
        Xa_, ya_, ra_, oa_ = _ci.augment_copies(X_sim, y_sim, rx_sim, args.augment,
                                                np.random.default_rng(args.aug_seed),
                                                max_extra_noise_db=args.aug_noise_db)
        if _fe:
            cfg_ = _ci.LEVELS[args.impair_train] if args.impair_train else None
            Xa_ = _ci.frontend(Xa_, ya_, ra_, hs_sim_, cfg=cfg_, rng=_rng_fe, **_fe_kw)
        AUG_ORIG = np.concatenate([np.arange(len(y_sim)), oa_])
        AUG_IS_COPY = np.concatenate([np.zeros(len(y_sim), bool), np.ones(len(ya_), bool)])
        if _fe:
            X_sim = _ci.frontend(X_sim, y_sim, rx_sim, hs_sim_, **_fe_kw)
        X_sim = np.concatenate([X_sim, Xa_]); y_sim = np.concatenate([y_sim, ya_]); rx_sim = np.concatenate([rx_sim, ra_])
        del Xa_
        if rank == 0:
            print(f'  --augment {args.augment} (rumore 0-{args.aug_noise_db:g} dB)'
                  f'{" + impairment " + args.impair_train if args.impair_train else ""}: '
                  f'{len(y_sim)} finestre in training+val (test solo originali)')
    elif _fe:
        X_sim = _ci.frontend(X_sim, y_sim, rx_sim, hs_sim_, **_fe_kw)
    if _fe and rank == 0:
        print(f'  --frontend {args.frontend}: canale totale, statica stimata dalla finestra (niente oracolo)'
              + (' ; CSI ratio delle due antenne' if args.frontend == 'ratio' else ''))

    # ── Rimozione componente statica ──────────────────────────────────────────
    if subtract_mode == 'dt':
        if rank == 0:
            _print_section('Rimozione H_s — DT prior puro (zero-shot)')
            print('  SIM  → H_s^rx stimato per-receiver dai campioni IDLE simulati')
            print('  REAL → zero-shot: H_s^sim applicato al REAL')
        X_sim, H_s_map_sim = subtract_static_prior(X_sim, y_sim, rx_sim)
        X_real, _          = subtract_static_prior(X_real, y_real, rx_real,
                                                    H_s_map=H_s_map_sim)
    elif subtract_mode == 'dt_ema':
        if rank == 0:
            _print_section('Rimozione H_s — DT-initialized EMA')
            print(f'  alpha={args.ema_alpha}  |  '
                  f'H_bg[0]=H_s^DT, H_bg[t]=alpha*H_bg[t-1]+(1-alpha)*H[t]')
            print('  SIM  → EMA warm-started da H_s^DT^sim')
            print('  REAL → EMA warm-started da H_s^DT^sim (zero-shot, '
                  'si adatta al canale reale nel tempo)')
        X_sim, H_s_map_sim = apply_dt_ema(X_sim, y_sim, rx_sim, alpha=args.ema_alpha)
        X_real, _          = apply_dt_ema(X_real, y_real, rx_real,
                                           H_s_map=H_s_map_sim, alpha=args.ema_alpha)
    elif subtract_mode == 'combined':
        if rank == 0:
            _print_section('Dataset H_combined grezzo (H_s+H_d, nessuna sottrazione)')
            print('  SIM/REAL → H_combined_v*.csv usato as-is: le feature Doppler '
                  '(differenze temporali) cancellano H_s per costruzione, senza '
                  'bisogno di stimarlo via DT/EMA')
    else:  # none
        if rank == 0:
            _print_section('Dataset H_activity (H_d già pulita — nessuna sottrazione aggiuntiva)')
            print('  SIM  → H_activity_v*.csv: H_s già rimossa al momento della sim')

    label_enc_sim = LabelEncoder().fit(y_sim)

    # Dati raw conservati per poter applicare feature set diversi in sequenza
    X_sim_raw  = X_sim
    X_real_raw = X_real

    # ── Loop su feature set richiesti ─────────────────────────────────────────
    all_results: dict[str, dict] = {}
    for features in features_list:
        if rank == 0:
            _print_section(f'FEATURE SET: {features}')

        if len(features_list) == 1:
            # Epoca 2: un solo feature set -> niente copia dei dati raw, che si liberano dopo le feature
            X_sim_f, X_real_f = X_sim_raw, X_real_raw
            X_sim_raw = X_real_raw = X_sim = X_real = None
        else:
            X_sim_f  = X_sim_raw.copy()
            X_real_f = X_real_raw.copy() if X_real_raw is not None else None

        # Feature engineering Doppler
        if _cache_loaded and rank == 0:
            print('  feature e scaler dalla cache: nessun calcolo')
        if features in ('doppler', 'all') and not _cache_loaded:
            if rank == 0:
                print('  Calcolo features Doppler scale-invarianti...')
            _drop = features == 'doppler'     # senza i 4 canali raw: a blocchi, contiguo, nessuna vista
            X_sim_f = augment_features(X_sim_f, demean_amp=(subtract_mode == 'combined'), drop_raw=_drop)
            if X_real_f is not None:
                X_real_f = augment_features(X_real_f, demean_amp=(subtract_mode == 'combined'), drop_raw=_drop)
        if rank == 0:
            print(f'  Shape sim : {X_sim_f.shape}')

        # Subcarrier subsampling
        if args.stride_sc > 1 and not _cache_loaded:
            X_sim_f = X_sim_f[:, :, ::args.stride_sc, :]
            if X_real_f is not None:
                X_real_f = X_real_f[:, :, ::args.stride_sc, :]
            if rank == 0:
                print(f'  Shape sim dopo subsampling: {X_sim_f.shape}')

        # Normalizzazione per-feature (fit su sim, apply su sim e real)
        orig_shape = X_sim_f.shape
        n_feat     = orig_shape[-1]
        if _cache_loaded:
            scaler = _cache_scaler                      # 1/12/2026: feature gia' scalate nella cache
        else:
            scaler     = _fit_scaler_blocks(X_sim_f)       # epoca 2: partial_fit a blocchi, nessuna copia
            X_sim_f    = _scale_inplace(X_sim_f, scaler)
            if X_real_f is not None:
                X_real_f = _scale_inplace(X_real_f, scaler)
        if rank == 0:
            print(f'  Scaler fit su sim ({orig_shape}) → applicato a sim e real')
            # Revisione: lo scaler si salva accanto al modello. Con --max-train-windows o
            # --augment non coincide con quello ricostruito da tutte le stanze di training
            # (ensemble_calibrate.fit_scaler_multi), e gli script di valutazione lo devono
            # usare (ensemble_calibrate.scaler_for_model). In eval-only non si sovrascrive.
            if not args.eval_only:
                os.makedirs(models_dir, exist_ok=True)
                np.savez(os.path.join(models_dir, f'scaler_{features}.npz'),
                         mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_)
        if _cache is not None and not _cache_loaded and not args.eval_only:
            # 1/12/2026 (multi-seed): si scrive la cache (X_sim nell'ordine dello split) e, con --cache-only, ci si ferma
            if rank == 0:
                _features_cache_save(_cache, X_sim_f, y_sim, rx_sim, X_real_f, y_real, rx_real, scaler,
                                     dict(dataset_sim=args.dataset_sim, dataset_sim_n=len(args.dataset_sim.split(',')), dataset_real=args.dataset_real,
                                          activities=activities, features=features, n_steps=int(N_STEPS), n_ant=int(_n_ant),
                                          max_train_windows=args.max_train_windows, max_real_windows=args.max_real_windows,
                                          augment=args.augment, aug_noise_db=args.aug_noise_db, aug_seed=args.aug_seed,
                                          frontend=args.frontend, subtract_mode=args.subtract_mode, stride_sc=args.stride_sc), rank)
            if args.cache_only:
                if rank == 0:
                    print('  --cache-only: fine')
                return

        # Benchmark per ogni architettura
        feat_results: dict[str, dict] = {}
        for arch in archs:
            if rank == 0:
                _print_section(f'ARCHITETTURA: {arch}  [{features}]')
            if arch in _SKLEARN_ARCHS:
                feat_results[arch] = run_sklearn_arch(
                    arch, X_sim_f, y_sim, X_real_f, y_real,
                    label_enc_sim, figs_dir, models_dir,
                    features=features,
                    enable_real_training=args.train_real,
                    rank=rank,
                    subtract_tag=sub_tag.lstrip('_'),
                )
            else:
                feat_results[arch] = run_architecture(
                    arch, X_sim_f, y_sim, X_real_f, y_real,
                    label_enc_sim, figs_dir, models_dir, args.epochs, args.batch_size,
                    features=features,
                    eval_only=args.eval_only,
                    enable_real_training=args.train_real,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    subtract_tag=sub_tag.lstrip('_'),
                    rx_real=rx_real,
                    rx_sim=rx_sim,
                )
        all_results[features] = feat_results

    # ── Riepilogo (solo rank 0) ───────────────────────────────────────────────
    if rank == 0:
        _print_section('RIEPILOGO ACCURATEZZE')
        for features, feat_res in all_results.items():
            print(f'\n  Features: {features}')
            header = f'  {"Architettura":<10}  {"Sim test":>10}  {"Zero-shot":>10}  {"Reale trained":>14}'
            print(header)
            print('  ' + '-' * (len(header) - 2))
            for arch, res in feat_res.items():
                sim = f'{res.get("sim_test",      float("nan")) * 100:.1f}%'
                zs  = f'{res.get("zeroshot_real", float("nan")) * 100:.1f}%'
                rt  = f'{res.get("real_trained",  float("nan")) * 100:.1f}%'
                print(f'  {arch:<10}  {sim:>10}  {zs:>10}  {rt:>14}')
        print(f'\nFigure  → {figs_dir}/')
        print(f'Modelli → {models_dir}/')

        # ── results.json ──────────────────────────────────────────────────
        # Il riepilogo qui sopra viene solo stampato: se il terminale si chiude
        # o l'output viene ricopiato male, il numero e' perso e l'unico modo di
        # recuperarlo e' rilanciare (le accuratezze NON sono estraibili dai PDF
        # delle confusion matrix). Con decine di stanze nell'ensemble i numeri
        # da tracciare diventano centinaia: vanno su disco accanto alle figure.
        import json as _json, subprocess as _sp, datetime as _dt
        try:
            _git = _sp.run(['git', 'rev-parse', '--short', 'HEAD'],
                            capture_output=True, text=True, cwd=os.path.dirname(__file__) or '.')
            _rev = _git.stdout.strip() if _git.returncode == 0 else None
        except Exception:
            _rev = None
        _payload = {
            'timestamp':    _dt.datetime.now().isoformat(timespec='seconds'),
            'git_rev':      _rev,
            'dataset_sim':  args.dataset_sim,
            'dataset_real': args.dataset_real,
            'activities':   activities,
            'features':     features_list,
            'archs':        archs,
            'eval_only':    bool(args.eval_only),
            'extra_dpha':   bool(EXTRA_DPHA),
            'drop_features': sorted(DROP_FEATURES),
            'max_train_windows': args.max_train_windows,
            'train_subset_indices': TRAIN_SUBSET_IDX,   # epoca 2: None = tutte le finestre
            'augment':      args.augment,
            'aug_noise_db': args.aug_noise_db,
            'features_cache': args.features_cache,   # 1/12/2026
            'seed':         args.seed,
            'impair_train': args.impair_train,
            'frontend':     args.frontend,
            'n_steps':      int(N_STEPS),
            'truncate_steps': args.truncate_steps,
            'rx_antennas':  int(_n_ant),
            'subtract_mode': args.subtract_mode,
            'stride_sc':    args.stride_sc,
            'rx_sim':       args.rx_sim,
            'n_sim':        int(len(y_sim)),
            'n_real':       int(len(y_real)) if y_real is not None else 0,
            # i valori sono scalari tranne *_detail, che e' il dizionario con
            # recall per classe e accuratezza per rx: va passato cosi' com'e',
            # float() su un dict solleverebbe TypeError a fine run.
            'results':      {f: {a: {k: (v if isinstance(v, (dict, list)) else float(v))
                                     for k, v in r.items()}
                                 for a, r in fr.items()}
                             for f, fr in all_results.items()},
        }
        _out = os.path.join(figs_dir, 'results.json')
        _hist = os.path.join(figs_dir, 'results_history.jsonl')
        try:
            with open(_out, 'w') as _fh:
                _json.dump(_payload, _fh, indent=1)
            # storico in append: una run non cancella il risultato della precedente
            with open(_hist, 'a') as _fh:
                _fh.write(_json.dumps(_payload) + '\n')
            print(f'Risultati → {_out}  (storico in {os.path.basename(_hist)})')
        except Exception as _e:
            print(f'[WARN] results.json non scritto: {_e}')

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
