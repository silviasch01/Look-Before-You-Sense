#!/usr/bin/env python3
"""Impairment hardware sulla CSI simulata, sanitizzazione e augmentation (revisione, M7-M8).

La CSI del digital twin ha solo AWGN. Una CSI 5G reale ha in piu', per ogni frame
(snapshot di CSI-RS):
  - fase comune casuale: CFO residuo e phase noise dell'oscillatore. 'pn' = random
    walk (oscillatori agganciati, deriva lenta), 'cpo' = fase indipendente per frame
    (caso peggiore, come la CSI per-pacchetto del Wi-Fi commerciale);
  - offset di timing (STO): una pendenza di fase lungo le sottoportanti,
    exp(-j 2 pi f_n tau_t), tau_t entro pochi campioni dopo la sincronizzazione;
  - deriva del clock di campionamento (SFO): tau_t cresce linearmente nei frame;
  - AGC: guadagno d'ampiezza diverso per frame.
La sanitizzazione standard (quella di SpotFi e dei lavori Wi-Fi) toglie per ogni frame
la parte lineare della fase lungo le sottoportanti (pendenza + offset: STO, SFO, fase
comune) e normalizza l'ampiezza RMS del frame (AGC). Toglie anche la parte del corpo
che e' lineare in frequenza: il prezzo va misurato (impairment_test.py).

Tutte le funzioni lavorano sul tensore grezzo del benchmark, X (N, T, N_SC, 4) con canali
RE, IM, AMP, PHA, e restituiscono lo stesso formato.

ATTENZIONE (scoperto nella revisione): nel dataset le finestre delle classi in movimento sono
H - H_s con H_s ESATTO (la componente statica e' tolta in simulazione col canale vero della
scena vuota); solo le finestre IDLE contengono H_s + rumore. Il classificatore del paper lavora
quindi con una rimozione della statica "oracolo". Un ricevitore vero vede H_s + H_d + rumore con
gli impairment, e la statica la deve stimare. frontend() ricostruisce questa catena:

    H_tot = X (+ H_s stimato dagli IDLE, per le finestre in movimento)
          -> impairment (opzionale) -> sanitizzazione (opzionale)
          -> rimozione della statica stimata dalla FINESTRA STESSA (media temporale per SC)

L'ultima e' senza oracolo e senza etichette: e' la stessa componente DC che le feature Doppler
scartano.
"""
import numpy as np

N_SC = 1272
DF = 15e3
FS = N_SC * DF                       # frequenza di campionamento equivalente
TS = 1.0 / FS                        # ~52 ns
F_REL = (np.arange(N_SC) - N_SC / 2) * DF

# Livelli di riferimento (per frame). Scelti per stare nell'ordine di grandezza di una
# CSI 5G dopo la sincronizzazione; il paper li dichiara come ipotesi.
LEVELS = {
    'pn':  {'pn_std_rad': 0.10},                  # random walk, 0.1 rad per frame
    'cpo': {'cpo': True},                         # fase uniforme indipendente per frame
    'sto': {'sto_samples': 2.0},                  # |tau| <= 2 campioni (~100 ns)
    'sfo': {'sfo_samples_per_frame': 0.05},       # deriva di 0.05 campioni per frame
    'agc': {'agc_db': 1.0},                       # guadagno uniforme in +-1 dB per frame
}
LEVELS['all'] = {k: v for d in ('pn', 'sto', 'sfo', 'agc') for k, v in LEVELS[d].items()}
LEVELS['all_cpo'] = {k: v for d in ('cpo', 'sto', 'sfo', 'agc') for k, v in LEVELS[d].items()}


def to_complex(X):
    return X[..., 0].astype(np.complex64) + 1j * X[..., 1].astype(np.complex64)


def from_complex(H):
    return np.stack([H.real, H.imag, np.abs(H), np.angle(H)], axis=-1).astype(np.float32)


def draw_impairments(N, T, cfg, rng):
    """Le realizzazioni casuali degli impairment per N finestre di T frame: fase comune,
    ritardo tau e guadagno, tutti per frame. Separate da impair() perche' con due antenne
    (CSI ratio, M3) oscillatore, clock e AGC sono gli stessi: le stesse realizzazioni vanno
    applicate a entrambe, e il rapporto le cancella esattamente, STO/SFO compresi."""
    phase = np.zeros((N, T), np.float32)
    if cfg.get('pn_std_rad'):
        phase += np.cumsum(rng.normal(0, cfg['pn_std_rad'], (N, T)), axis=1) + rng.uniform(0, 2 * np.pi, (N, 1))
    if cfg.get('cpo'):
        phase += rng.uniform(0, 2 * np.pi, (N, T))
    tau = np.zeros((N, T), np.float32)
    if cfg.get('sto_samples'):
        tau += rng.uniform(-cfg['sto_samples'], cfg['sto_samples'], (N, T)) * TS
    if cfg.get('sfo_samples_per_frame'):
        tau += (np.arange(T)[None, :] * cfg['sfo_samples_per_frame']
                * rng.choice([-1.0, 1.0], (N, 1))) * TS
    gain = np.ones((N, T), np.float32)
    if cfg.get('agc_db'):
        gain = 10 ** (rng.uniform(-cfg['agc_db'], cfg['agc_db'], (N, T)) / 20)
    return {'phase': phase, 'tau': tau, 'gain': gain}


def impair(H, cfg, rng=None, draws=None):
    """H complesso (N, T, SC). cfg: dizionario con le chiavi di LEVELS.
    draws: realizzazioni di draw_impairments() da riusare (seconda antenna); altrimenti
    vengono estratte da rng."""
    N, T, S = H.shape
    d = draws if draws is not None else draw_impairments(N, T, cfg, rng if rng is not None else np.random.default_rng(0))
    rot = np.exp(1j * (d['phase'][..., None] - 2 * np.pi * F_REL[None, None, :] * d['tau'][..., None])).astype(np.complex64)
    return (H * rot * d['gain'][..., None]).astype(np.complex64)


def csi_ratio(H0, H1, eps_rel=1e-3):
    """CSI ratio di FarSense: H0 / H1 per frame e sottoportante. Il denominatore e'
    regolarizzato con eps_rel * media di |H1|^2 del frame, per non amplificare il rumore
    dove la seconda antenna e' in fading profondo."""
    p1 = np.abs(H1) ** 2
    eps = eps_rel * p1.mean(axis=-1, keepdims=True)
    return (H0 * np.conj(H1) / (p1 + eps)).astype(np.complex64)


def sanitize(H):
    """Per frame: toglie la fase lineare lungo le sottoportanti e normalizza l'ampiezza RMS."""
    ph = np.unwrap(np.angle(H), axis=-1)
    n = np.arange(H.shape[-1], dtype=np.float64)
    n_c = n - n.mean()
    slope = (ph * n_c).sum(-1, keepdims=True) / (n_c ** 2).sum()
    offset = ph.mean(-1, keepdims=True)
    Hs = H * np.exp(-1j * (slope * n_c + offset)).astype(np.complex64)
    rms = np.sqrt((np.abs(Hs) ** 2).mean(-1, keepdims=True)) + 1e-12
    return (Hs / rms).astype(np.complex64)


def apply(X, cfg=None, rng=None, do_sanitize=False):
    """X grezzo (N, T, SC, 4) -> X grezzo con impairment e/o sanitizzazione."""
    H = to_complex(X)
    if cfg:
        H = impair(H, cfg, rng if rng is not None else np.random.default_rng(0))
    if do_sanitize:
        H = sanitize(H)
    return from_complex(H)


def n_antennas(X):
    return X.shape[-1] // 4


def antenna(X, a):
    """Canale complesso dell'antenna a da X a 4*A canali."""
    return X[..., 4 * a].astype(np.complex64) + 1j * X[..., 4 * a + 1].astype(np.complex64)


def hs_per_rx(X, y, rx):
    """Canale statico stimato per RX: media delle finestre IDLE su campioni e frame.
    Con due antenne: array (A, SC)."""
    out = {}
    A = n_antennas(X)
    for r in np.unique(rx):
        m = (rx == r) & (y == 'IDLE')
        if not m.any():
            out[int(r)] = None
        elif A == 1:
            out[int(r)] = to_complex(X[m]).mean(axis=(0, 1))
        else:
            out[int(r)] = np.stack([antenna(X[m], a).mean(axis=(0, 1)) for a in range(A)])
    return out


def frontend(X, y, rx, hs, cfg=None, rng=None, sanitize_frames=True, chunk=500, mode='siso', static_ref='window'):
    """Catena di un ricevitore reale (vedi docstring del modulo). Restituisce X grezzo a 4 canali.

    hs: dizionario rx -> H_s stimato (hs_per_rx), aggiunto alle finestre in movimento.
    cfg: livello di impairment (LEVELS) o None. sanitize_frames: sanitizzazione per frame.
    mode='ratio' (revisione 2, M3): X a 8 canali, due antenne; gli impairment hanno la
    stessa realizzazione sulle due (stesso oscillatore, clock e AGC) e il CSI ratio
    H0/H1 li cancella; la statica del rapporto si toglie con la media della finestra.
    Nel modo ratio la sanitizzazione non si applica: il rapporto la rende superflua.
    static_ref (12/11/2026, solo mode='siso'): come il ricevitore isola la componente dinamica.
      'window' = media della finestra di 2 s (come prima); 'empty' = sottrae il canale statico misurato una
      volta a stanza vuota (hs, la media delle finestre IDLE), cioe' l'elaborazione in tempo reale assunta nel
      paper; con impairment la sottrazione lascia il residuo (e^{j phi} - 1) H_s.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    out = np.empty(X.shape[:-1] + (4,), dtype=np.float32)
    for i in range(0, len(X), chunk):
        sl = slice(i, i + chunk)
        moving = y[sl] != 'IDLE'
        if mode == 'ratio':
            H0, H1 = antenna(X[sl], 0), antenna(X[sl], 1)
            if moving.any():
                hs_m = np.stack([hs[int(r)] for r in rx[sl][moving]])          # (n, 2, SC)
                H0[moving] += hs_m[:, 0][:, None, :]
                H1[moving] += hs_m[:, 1][:, None, :]
            if cfg:
                d = draw_impairments(H0.shape[0], H0.shape[1], cfg, rng)
                H0 = impair(H0, cfg, draws=d)
                H1 = impair(H1, cfg, draws=d)
            H = csi_ratio(H0, H1)
        else:
            H = to_complex(X[sl])
            if moving.any():
                H[moving] += np.stack([hs[int(r)] for r in rx[sl][moving]])[:, None, :]
            if cfg:
                H = impair(H, cfg, rng)
            if sanitize_frames:
                H = sanitize(H)
        if mode != 'ratio' and static_ref == 'empty':
            H = H - np.stack([hs[int(r)] for r in rx[sl]])[:, None, :]     # riferimento a stanza vuota, tutte le finestre
        else:
            H = H - H.mean(axis=1, keepdims=True)
        out[sl] = from_complex(H)
    return out


def noise_sigma2_per_rx(X, y, rx):
    """sigma^2 per RX dal residuo fra le finestre IDLE (come lo stadio A)."""
    out = {}
    for r in np.unique(rx):
        m = (rx == r) & (y == 'IDLE')
        if m.sum() < 2:
            continue
        HI = to_complex(X[m])
        out[int(r)] = float(np.mean(np.abs(HI - HI.mean(axis=0, keepdims=True)) ** 2))
    return out


def augment_copies(X, y, rx, n_copies, rng, max_extra_noise_db=6.0, gain_db=3.0, impair_cfg=None):
    """Copie aumentate per il training: rumore aggiunto fino a +max_extra_noise_db, guadagno
    globale per finestra entro +-gain_db. impair_cfg qui NON va usato con frontend(): gli
    impairment vanno applicati al canale totale, dentro frontend().
    Restituisce (X_aug, y_aug, rx_aug, orig_idx_aug)."""
    s2 = noise_sigma2_per_rx(X, y, rx)
    s2_def = float(np.median(list(s2.values()))) if s2 else 0.01
    H0 = to_complex(X)
    Xs, ys, rs, oi = [], [], [], []
    for _ in range(n_copies):
        k = 10 ** (rng.uniform(0, max_extra_noise_db, len(X)) / 10)
        var = (k - 1) * np.array([s2.get(int(r), s2_def) for r in rx])
        n = (rng.standard_normal(H0.shape, np.float32) + 1j * rng.standard_normal(H0.shape, np.float32)) \
            * np.sqrt(var / 2).astype(np.float32)[:, None, None]
        g = (10 ** (rng.uniform(-gain_db, gain_db, len(X)) / 20)).astype(np.float32)[:, None, None]
        H = (H0 + n) * g
        if impair_cfg:
            H = impair(H, impair_cfg, rng)
        Xs.append(from_complex(H)); ys.append(y); rs.append(rx); oi.append(np.arange(len(X)))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(rs), np.concatenate(oi)
