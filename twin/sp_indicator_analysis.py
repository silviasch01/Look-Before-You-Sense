#!/usr/bin/env python3
"""
Fase 1 del programma DT + geometria stocastica: l'indicatore fisico S(p)
predice l'accuratezza HAR posizione per posizione?

S(p) = ||Hd||^2 / (||Hs||^2 * eps + sigma^2)

cioe' il rapporto fra l'energia della componente dinamica (il corpo che si
muove) e quella del fondo statico piu' il rumore. Algebricamente e' l'SCNR
radar, con il canale statico nel ruolo del clutter; e' la grandezza che le
Eq. (4)-(5) del capitolo indicano come governante di quanto segnale utile
sopravvive alla sottrazione del fondo.

L'ipotesi da falsificare: se S(p) non correla con l'accuratezza nemmeno DENTRO
una stanza, la legge g = accuratezza(S) non esiste e il contributo predittivo
del programma cade.

NOTA sulla normalizzazione, che decide come si legge tutto il resto: la CSI
salvata e' normalizzata da Sionna per singolo step (cir_to_ofdm_channel(
normalize=True) dentro il loop sugli step). Poiche' |h_dyn| << |h_static|, il
fattore di normalizzazione e' ~costante lungo la traiettoria, quindi

    H_activity = H_combined - Hs_stimato ~= h_dyn / c_static

cioe' il dato su disco codifica GIA' il rapporto ||Hd||^2/||Hs||^2. La path
loss assoluta e' persa, ma il rapporto -- che e' cio' che serve -- no.

Stadi (ognuno salta se il suo output esiste; --force per rifarlo):
  A  energie e S(p), dall'npz                      -> energies.csv
  B  indicatori da ray tracing (LOS, delay spread,
     path sul corpo), da Sionna                    -> paths.csv
  C  accuratezza per posizione, dal modello        -> accuracy_per_rx.csv
  D  correlazioni e figure                         -> correlations.csv + PNG/PDF

Uso tipico:
    python sp_indicator_analysis.py --stages ACD           # senza ray tracing
    python sp_indicator_analysis.py --rx 0,8,20 --body-variants 1 --step-stride 10
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from project_paths import dataset_path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)
sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository

DEFAULT_DATASET = 'dataset_v3_noris_rndmot'
# Il modello addestrato sulla griglia the rectangular room con movimento randomizzato, dopo
# il fix delle zone di attivita'. Il percorso precedente
# (...-dataset_open_space_room_noris_rndmot) non esiste piu': e' stato
# rinominato con suffisso _prezone insieme ai dataset pre-fix, quindi lo script
# falliva al primo stadio C. Per un'altra stanza va passato --model a mano.
DEFAULT_MODEL = ('models/dataset_v3_noris_rndmot-dataset_open_space_room_grid_noris_rndmot/'
                 'FALL_IDLE_JUMP_RUN_STAND_WALK/cnn_doppler_sim.pt')
ACTIVITIES = ['FALL', 'IDLE', 'JUMP', 'RUN', 'STAND', 'WALK']
MOVING = [a for a in ACTIVITIES if a != 'IDLE']


# ═══════════════════════════════════════════════════════════════════════════
#  Da quale stanza viene un dataset
# ═══════════════════════════════════════════════════════════════════════════

def resolve_env(dataset, override=None):
    """(scene_env, posizioni RX, TX) dedotti dal nome del dataset.

    Esiste perche' la prima versione di questo script aveva la scena CABLATA su
    the rectangular room: lanciato su un altro ambiente avrebbe fatto il ray tracing della
    stanza sbagliata con le posizioni sbagliate, producendo numeri plausibili e
    scorrelati dai dati, senza lamentarsi. Meglio fallire rumorosamente che
    misurare in silenzio la stanza che non e' quella.
    """
    import run_acquisition_parallel_v2 as acq

    env = override
    if env is None:
        base = dataset
        for suf in ('_rndmot', '_noris', '_los'):        # suffissi ortogonali
            base = base.replace(suf, '')
        if base == 'dataset_v3':
            env = 'sim'                                   # griglia the rectangular room
        elif base.endswith('_grid'):
            cand = base[len('dataset_'):-len('_grid')]
            if cand in acq._GRID_ENVS:
                env = cand
    if env is None or env not in acq.SCENE_PATHS:
        raise SystemExit(
            f"\n  Non riesco a capire da quale stanza venga '{dataset}'.\n"
            f"  Indicala a mano con --scene-env (chiavi valide: "
            f"{', '.join(sorted(acq.SCENE_PATHS))}).\n"
            f"  Senza, lo Stadio B userebbe una scena arbitraria e i risultati\n"
            f"  sarebbero silenziosamente sbagliati.")

    if env == 'sim':
        rx_positions, tx = acq.RX_POSITIONS_SIM_V3, acq.TX_POS
    elif env in acq._GRID_ENVS:
        rx_positions = acq._GRID_ENVS[env][0]
        tx = acq._UNKNOWN_TX_RIS_RX[env][0] if env in acq._UNKNOWN_TX_RIS_RX else acq.TX_POS
    else:
        raise SystemExit(
            f"\n  '{env}' non ha una griglia di posizioni RX (_GRID_ENVS).\n"
            f"  Questo script analizza griglie multi-RX, non i dataset a punto fisso.")
    return env, rx_positions, tx

# ═══════════════════════════════════════════════════════════════════════════
#  Stadio A — energie e S(p)
# ═══════════════════════════════════════════════════════════════════════════

def stage_a(args, out_dir):
    """||Hs||^2, sigma^2 e ||Hd||^2 per posizione, direttamente dall'npz.

    Non serve rileggere i 10800 CSV: H_activity e' gia' la grandezza voluta
    (vedi la nota sulla normalizzazione in testa al file) ed e' impacchettata
    nell'npz. Per sigma^2 bastano i 50 campioni IDLE dello stesso rx, che
    differiscono SOLO per l'AWGN.
    """
    import pandas as pd

    npz = dataset_path(args.dataset) / 'dataset_har_activity.npz'
    print(f'  carico {npz.name} ...', flush=True)
    t0 = time.time()
    z = np.load(npz)
    X, y, rx_ids = z['X'], z['y'], z['rx_ids']
    print(f'    X {X.shape}  in {time.time()-t0:.0f}s')

    H = X[..., 0] + 1j * X[..., 1]          # (N, 40, 1272)
    del X
    rx_list = sorted(np.unique(rx_ids)) if args.rx is None else args.rx

    # posizioni fisiche della griglia, per le heatmap
    _env, rx_positions, _tx = resolve_env(args.dataset, args.scene_env)

    rows = []
    for r in rx_list:
        rec = {'rx': int(r)}
        pos = rx_positions[int(r)] if int(r) < len(rx_positions) else [np.nan] * 3
        rec['x'], rec['y'] = float(pos[0]), float(pos[1])

        Hi = H[(y == 'IDLE') & (rx_ids == r)]            # (50, 40, 1272)
        # ||Hs||^2 come media per sottoportante (NON la norma: quella sarebbe
        # ~1272 volte tanto). Atteso ~1.01 per via di normalize=True.
        rec['Hs2'] = float((np.abs(Hi) ** 2).mean())
        # sigma^2: dispersione fra i 50 campioni, che condividono lo stesso
        # canale e differiscono solo per il rumore. Fattore 50/49 per il bias
        # di aver stimato la media dagli stessi dati.
        resid = Hi - Hi.mean(axis=0, keepdims=True)
        s2_biased = float((np.abs(resid) ** 2).mean())
        rec['sigma2'] = s2_biased
        rec['sigma2_unbiased'] = s2_biased * len(Hi) / (len(Hi) - 1)

        for a in MOVING:
            Ha = H[(y == a) & (rx_ids == r)]                # (50, 40, 1272)
            # §9.5: il numeratore di S e' la parte VARIABILE NEL TEMPO di Hd, non
            # la sua energia media. Le feature Doppler sono una trasformata lungo
            # t: un offset costante in t finisce nella componente DC, che il
            # processing scarta in gran parte. Misurato sui dati: la componente
            # costante vale il 35-38% dell'energia e varia molto fra posizioni
            # (7-70%), quindi non e' un fattore di scala innocuo; la definizione
            # §9.5 correla meglio con l'accuratezza (+0.677 contro +0.633 nel
            # the rectangular room, +0.682 contro +0.636 a 5 classi).
            hd2_var = float((np.abs(Ha - Ha.mean(axis=1, keepdims=True)) ** 2).mean())
            hd2_tot = float((np.abs(Ha) ** 2).mean())       # definizione vecchia, per confronto
            rec[f'Hd2_{a}'] = hd2_var
            rec[f'Hd2_tot_{a}'] = hd2_tot
            rec[f'dc_frac_{a}'] = 1.0 - hd2_var / hd2_tot if hd2_tot > 0 else np.nan
            rec[f'Hd2_denoised_{a}'] = hd2_var - rec['sigma2']
        rows.append(rec)
        print(f'    rx{int(r):<3d} ||Hs||^2={rec["Hs2"]:.4f}  sigma^2={rec["sigma2"]:.5f}  '
              f'||Hd||^2 WALK={rec["Hd2_WALK"]:.5f}', flush=True)

    df = pd.DataFrame(rows)

    # S(p, a) e aggregato. Il denominatore usa sigma^2 per rx salvo override.
    for a in MOVING:
        denom = (df['Hs2'] * args.eps +
                 (args.sigma2 if args.sigma2 is not None else df['sigma2']))
        df[f'S_{a}'] = df[f'Hd2_{a}'] / denom
        df[f'S_denoised_{a}'] = df[f'Hd2_denoised_{a}'] / denom
    # §9.5 propone tre aggregazioni sulle classi e ipotizza che S_min predica
    # meglio, perche' l'accuratezza multiclasse e' limitata dalla classe peggiore
    # -- coerente col capitolo, dove il gap si concentra su STAND e JUMP. Si
    # calcolano tutte e tre, cosi' l'ipotesi e' verificabile invece che assunta.
    SA = df[[f'S_{a}' for a in MOVING]].values
    df['S_am']  = SA.mean(axis=1)
    df['S_gm']  = np.exp(np.log(np.clip(SA, 1e-30, None)).mean(axis=1))
    df['S_min'] = SA.min(axis=1)
    df['S'] = {'mean': df['S_am'], 'min': df['S_min'], 'gm': df['S_gm']}[args.agg]
    SD = df[[f'S_denoised_{a}' for a in MOVING]].values
    df['S_denoised'] = SD.mean(axis=1) if args.agg == 'mean' else SD.min(axis=1)

    n_neg = int((df[[f'S_denoised_{a}' for a in MOVING]].values < 0).sum())
    if n_neg:
        print(f'    [NOTA] {n_neg} valori di S_denoised negativi: ||Hd||^2 sotto la stima '
              f'del rumore. Attesi -- usare la versione non corretta per il log.')

    path = out_dir / 'energies.csv'
    df.to_csv(path, index=False)
    print(f'  -> {path}')
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  Stadio B — indicatori da ray tracing
# ═══════════════════════════════════════════════════════════════════════════

def stage_b(args, out_dir):
    """LOS/NLOS, delay spread, path che toccano il corpo.

    load_and_setup_scene e' annidata dentro run_worker e cattura rx_pos dalla
    closure, quindi va replicata qui invece che importata.
    """
    import pandas as pd
    import run_acquisition_parallel_v2 as acq
    from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                            PathSolver, RadioMaterial)
    from sionna.rt.constants import INVALID_SHAPE

    env, rx_positions, tx_pos = resolve_env(args.dataset, args.scene_env)
    print(f'  stanza: {env}   ({len(rx_positions)} posizioni RX, TX a {tx_pos})')
    rx_list = list(range(len(rx_positions))) if args.rx is None else args.rx

    def build(scene_xml, rx_pos):
        scene = load_scene(str(BASE_DIR / scene_xml), merge_shapes=False)
        acq._apply_material_fix(scene, acq.FREQ, RadioMaterial)
        scene.frequency = acq.FREQ
        scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern='dipole', polarization='V')
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='dipole', polarization='V')
        scene.add(Transmitter(name='TX', position=tx_pos))
        scene.add(Receiver(name='RX', position=rx_pos))
        return scene

    def solve(scene, solver):
        return solver(scene=scene, max_depth=acq.MAX_DEPTH_GNB, los=True,
                      specular_reflection=True, diffuse_reflection=True,
                      refraction=True, synthetic_array=False, seed=41)

    def path_power(paths):
        a = np.asarray(paths.a[0].numpy()) + 1j * np.asarray(paths.a[1].numpy())
        return (np.abs(a) ** 2).reshape(-1)

    idle_xml = acq.SCENE_PATHS[env]['IDLE']
    act_xml = acq.SCENE_PATHS[env]['default']
    solver = PathSolver()
    rows = []

    for r in rx_list:
        rx_pos = rx_positions[int(r)]
        rec = {'rx': int(r)}

        # ── scena IDLE: LOS e delay spread ────────────────────────────────
        scene = build(idle_xml, rx_pos)
        paths = solve(scene, solver)
        inter = np.asarray(paths.interactions.numpy())      # (max_depth, ...)
        pw = path_power(paths)
        tau = np.asarray(paths.tau.numpy()).reshape(-1)
        ok = (tau > 0) & np.isfinite(tau)
        # un path LOS non ha nessuna interazione lungo tutta la profondita'
        n_int = (inter.reshape(inter.shape[0], -1) != 0).sum(axis=0)
        is_los = (n_int == 0) & ok
        rec['los'] = bool(is_los.any())
        # Fattore K di Rice (§8.3, livello posizione RX): potenza del cammino
        # diretto su potenza di tutti gli altri. 0 in NLOS per definizione; in
        # dB e' -inf, che in un CSV e in una correlazione non serve, quindi la
        # versione in dB e' NaN in NLOS e va letta insieme a `los`.
        p_los, p_rest = pw[is_los].sum(), pw[ok & ~is_los].sum()
        rec['k_factor'] = float(p_los / p_rest) if p_rest > 0 else np.nan
        rec['k_factor_db'] = float(10 * np.log10(rec['k_factor'])) if p_los > 0 and p_rest > 0 else np.nan
        if ok.any():
            p = pw[ok] / pw[ok].sum()
            t = tau[ok]
            mt = (p * t).sum()
            rec['delay_spread_ns'] = float(np.sqrt((p * (t - mt) ** 2).sum()) * 1e9)
            rec['n_paths'] = int(ok.sum())
        else:
            rec['delay_spread_ns'] = np.nan
            rec['n_paths'] = 0
        del scene

        # ── scena con persona: path che toccano il corpo ──────────────────
        scene = build(act_xml, rx_pos)
        person = scene.get('person')
        pid = person.object_id
        frac_pw, n_body, n_frames, los_blocked = [], [], 0, 0
        for act in MOVING:
            variants = acq.build_variants(act, np.random.default_rng(acq.RNG_SEEDS[act]),
                                          mode=(None if env == 'sim' else env),
                                          random_motion=args.random_motion)
            for v in variants[:args.body_variants]:
                xs, ys, zs, orients, _v = acq.make_trajectory(act, v)
                for i in range(0, len(xs), args.step_stride):
                    if orients[i] is not None:
                        person.orientation = orients[i]
                    person.position = [float(xs[i]), float(ys[i]), float(zs[i])]
                    paths = solve(scene, solver)
                    objs = np.asarray(paths.objects.numpy())
                    pw = path_power(paths)
                    tau = np.asarray(paths.tau.numpy()).reshape(-1)
                    ok = (tau > 0) & np.isfinite(tau)
                    flat = objs.reshape(objs.shape[0], -1)
                    hits = ((flat == pid) & (flat != INVALID_SHAPE)).any(axis=0)
                    tot = pw[ok].sum()
                    n_body.append(int((hits & ok).sum()))
                    frac_pw.append(float(pw[hits & ok].sum() / tot) if tot > 0 else 0.0)
                    n_int = (np.asarray(paths.interactions.numpy())
                             .reshape(objs.shape[0], -1) != 0).sum(axis=0)
                    los_blocked += 0 if ((n_int == 0) & ok).any() else 1
                    n_frames += 1
        rec['body_paths_mean'] = float(np.mean(n_body)) if n_body else np.nan
        rec['body_power_frac'] = float(np.mean(frac_pw)) if frac_pw else np.nan
        rec['los_blocked_frac'] = los_blocked / n_frames if n_frames else np.nan
        del scene
        rows.append(rec)
        print(f'    rx{int(r):<3d} LOS={rec["los"]}  K={rec["k_factor_db"]:.1f}dB  DS={rec["delay_spread_ns"]:.1f}ns  '
              f'path corpo={rec["body_paths_mean"]:.1f}  pot.corpo={rec["body_power_frac"]:.4f}  '
              f'({n_frames} frame)', flush=True)

    df = pd.DataFrame(rows)
    path = out_dir / 'paths.csv'
    df.to_csv(path, index=False)
    print(f'  -> {path}')
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  Stadio G — guadagno di canale NON normalizzato (link budget)
# ═══════════════════════════════════════════════════════════════════════════

def stage_g(args, out_dir):
    """Path gain della scena senza persona, per RX: G = sum |a_l|^2 (lineare e in dB).

    Serve alla revisione (pre-review, M2): l'acquisizione usa
    cir_to_ofdm_channel(normalize=True), quindi ogni link e' portato a energia
    unitaria e il rumore e' a 18 dB ovunque. S = 1 + SNR_link * (perturbazione
    relativa del corpo) con SNR_link fisso: la path loss TX-RX non entra. Con G
    si ricostruisce lo SNR_link vero di un deployment (link_budget.py) senza
    rifare l'acquisizione. Un solo ray tracing statico per RX: secondi.
    """
    import pandas as pd
    import run_acquisition_parallel_v2 as acq
    from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver, RadioMaterial

    env, rx_positions, tx_pos = resolve_env(args.dataset, args.scene_env)
    print(f'  stanza: {env}   ({len(rx_positions)} posizioni RX, TX a {tx_pos})')
    rx_list = list(range(len(rx_positions))) if args.rx is None else args.rx
    idle_xml = acq.SCENE_PATHS[env]['IDLE']
    solver = PathSolver()
    rows = []
    for r in rx_list:
        rx_pos = rx_positions[int(r)]
        scene = load_scene(str(BASE_DIR / idle_xml), merge_shapes=False)
        acq._apply_material_fix(scene, acq.FREQ, RadioMaterial)
        scene.frequency = acq.FREQ
        scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern='dipole', polarization='V')
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='dipole', polarization='V')
        scene.add(Transmitter(name='TX', position=tx_pos))
        scene.add(Receiver(name='RX', position=rx_pos))
        paths = solver(scene=scene, max_depth=acq.MAX_DEPTH_GNB, los=True, specular_reflection=True,
                       diffuse_reflection=True, refraction=True, synthetic_array=False, seed=41)
        a = np.asarray(paths.a[0].numpy()) + 1j * np.asarray(paths.a[1].numpy())
        tau = np.asarray(paths.tau.numpy()).reshape(-1)
        pw = (np.abs(a) ** 2).reshape(-1)
        ok = np.isfinite(tau) & (tau > 0) if pw.shape == tau.shape else np.ones_like(pw, bool)
        G = float(pw[ok].sum())
        d = float(np.linalg.norm(np.asarray(rx_pos) - np.asarray(tx_pos)))
        rows.append({'rx': int(r), 'path_gain': G, 'path_gain_db': 10 * np.log10(G) if G > 0 else np.nan,
                     'd_tx_rx': d, 'fspl_db': float(20 * np.log10(4 * np.pi * d * acq.FREQ / 3e8))})
        print(f'    rx{int(r):<3d} d={d:5.2f} m  G={rows[-1]["path_gain_db"]:7.1f} dB  '
              f'(spazio libero {-rows[-1]["fspl_db"]:6.1f} dB)', flush=True)
        del scene
    df = pd.DataFrame(rows)
    path = out_dir / 'linkgain.csv'
    df.to_csv(path, index=False)
    print(f'  -> {path}')
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  Stadio C — accuratezza per posizione
# ═══════════════════════════════════════════════════════════════════════════

def stage_c(args, out_dir):
    """Accuratezza del modello esistente, disaggregata per posizione RX.

    Replica esattamente la pipeline del benchmark, inclusi i DUE livelli di
    seeding dello split, per recuperare quali campioni finiscono nel test set
    e da quale rx vengono.
    """
    import pandas as pd
    import torch
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    import csi_har_benchmark_pt as B

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(str(BASE_DIR / args.model), map_location='cpu', weights_only=False)
    n_feat_ckpt = int(ckpt['n_feat'])
    # Le features NON si passano a mano: le decide n_feat del checkpoint.
    # 4 raw + 20 doppler = 24 -> 'all';  solo i 20 doppler -> 'doppler'.
    features = 'all' if n_feat_ckpt == B.N_FEATURES_DOPPLER else 'doppler'
    print(f'  checkpoint: arch={ckpt["arch"]}  n_feat={n_feat_ckpt} -> --features {features}')

    X, y, rx_ids = B.load_dataset(args.dataset, ACTIVITIES)
    label_enc = LabelEncoder().fit(y)

    print('  calcolo feature Doppler ...', flush=True)
    Xf = B.augment_features(X)
    del X
    if features == 'doppler':
        Xf = Xf[..., 4:]
    assert Xf.shape[-1] == n_feat_ckpt, f'{Xf.shape[-1]} != {n_feat_ckpt}'

    shape = Xf.shape
    n_feat = shape[-1]
    scaler = StandardScaler()
    Xf = scaler.fit_transform(Xf.reshape(-1, n_feat)).reshape(shape).astype(np.float32)

    if args.ablate:
        # Azzerate DOPO la standardizzazione: 0 = valor medio della feature,
        # quindi il canale informativo viene neutralizzato senza spostare la
        # scala delle altre.
        idx = [4 + B.DOPPLER_FEATURES.index(f) if features == 'all'
               else B.DOPPLER_FEATURES.index(f) for f in ('log_amp_rms_t', 'amp_rms_t')]
        Xf[..., idx] = 0.0
        print(f'  [ABLAZIONE] azzerate le feature scale-varianti, indici {idx}')

    # ── ricostruzione dello split: due livelli di seeding ─────────────────
    idx = np.arange(len(Xf))
    np.random.seed(42)
    np.random.shuffle(idx)
    _, idx_te = train_test_split(idx, test_size=0.3, random_state=42)
    print(f'  test set ricostruito: {len(idx_te)} campioni')

    X_te = Xf[idx_te]
    y_te = label_enc.transform(y[idx_te])
    rx_te = rx_ids[idx_te]
    del Xf

    model = B._load_model_from_ckpt(str(BASE_DIR / args.model), device)
    Xt = torch.from_numpy(X_te).float()
    with torch.no_grad():
        logits = torch.cat([model(Xt[i:i + 32].to(device)).cpu()
                            for i in range(0, len(Xt), 32)])
    pred = logits.argmax(1).numpy()

    overall = float(np.mean(pred == y_te))
    print(f'  accuratezza complessiva ricostruita: {overall*100:.1f}%  '
          f'(deve coincidere con lo Scenario 1 del benchmark)')

    idle_cls = int(label_enc.transform(['IDLE'])[0])
    rows = []
    for r in sorted(np.unique(rx_te)):
        m = rx_te == r
        rec = {'rx': int(r), 'n_test': int(m.sum()),
               'acc6': float(np.mean(pred[m] == y_te[m]))}
        m5 = m & (y_te != idle_cls)
        rec['acc5'] = float(np.mean(pred[m5] == y_te[m5])) if m5.any() else np.nan
        for ci, c in enumerate(label_enc.classes_):
            mc = m & (y_te == ci)
            rec[f'recall_{c}'] = float(np.mean(pred[mc] == ci)) if mc.any() else np.nan
        rows.append(rec)

    df = pd.DataFrame(rows)
    name = 'accuracy_per_rx_ablated.csv' if args.ablate else 'accuracy_per_rx.csv'
    path = out_dir / name
    df.to_csv(path, index=False)
    (out_dir / 'stage_c_meta.json').write_text(json.dumps(
        {'model': args.model, 'features': features, 'n_feat': n_feat_ckpt,
         'overall_acc': overall, 'n_test': int(len(idx_te)), 'ablated': bool(args.ablate)},
        indent=1))
    print(f'  -> {path}')
    return df


def fit_g(S, A, n_classes=6, n_test=None):
    """Calibrazione A ≈ g(S) secondo §9.9: sigmoide in log S.

        g(S) = A0 + (Amax - A0) / (1 + exp(-beta (log S - log S0)))

    Due accortezze che il documento sottolinea e che una retta non ha:

      - **l'asintoto inferiore e' fissato al livello di caso** A0 = 1/K, non a
        zero. Un classificatore a 6 classi non scende sotto 16.7% per quanto
        poco segnale ci sia, e lasciarlo libero fa divergere il fit a S piccoli.
      - **si lavora in log S**, perche' le grandezze di tipo SNR agiscono su
        scala moltiplicativa.

    S0 -- il valore di S a meta' salita -- e' la **soglia di copertura del
    sensing**: e' il parametro con significato fisico diretto, quello che il
    documento indica di mettere nell'abstract.

    I punti sono pesati per il numero di campioni di test, perche' A e' una
    proporzione binomiale: senza pesi una posizione con pochi campioni conta
    quanto una con molti.
    """
    from scipy.optimize import curve_fit
    A0 = 1.0 / n_classes
    x = np.log10(np.asarray(S, float))
    a = np.asarray(A, float)
    w = np.ones_like(a) if n_test is None else np.sqrt(np.asarray(n_test, float))

    def model(xx, logS0, beta, Amax):
        return A0 + (Amax - A0) / (1.0 + np.exp(-beta * (xx - logS0)))

    p0 = [np.median(x), 2.0, min(0.99, max(a.max(), A0 + 0.05))]
    try:
        popt, pcov = curve_fit(model, x, a, p0=p0, sigma=1.0 / w,
                               bounds=([x.min() - 3, 0.05, A0 + 0.01],
                                       [x.max() + 3, 50.0, 1.0]),
                               maxfev=20000)
    except Exception as e:
        return {'ok': False, 'error': str(e)}
    pred = model(x, *popt)
    resid = a - pred
    return {'ok': True, 'S0': float(10 ** popt[0]), 'beta': float(popt[1]),
            'Amax': float(popt[2]), 'A_chance': A0,
            'rmse': float(np.sqrt((resid ** 2).mean())),
            'mae': float(np.abs(resid).mean()),
            'pred': pred}


# ═══════════════════════════════════════════════════════════════════════════
#  Stadio D — correlazioni e figure
# ═══════════════════════════════════════════════════════════════════════════

def stage_d(args, out_dir, fig_dir):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats

    acc_name = 'accuracy_per_rx_ablated.csv' if args.ablate else 'accuracy_per_rx.csv'
    df = pd.read_csv(out_dir / 'energies.csv').merge(
        pd.read_csv(out_dir / acc_name), on='rx')
    pfile = out_dir / 'paths.csv'
    if pfile.exists():
        df = df.merge(pd.read_csv(pfile), on='rx', how='left')

    cands = ['S', 'S_denoised'] + [f'S_{a}' for a in MOVING] + \
            ['Hd2_WALK', 'sigma2', 'delay_spread_ns', 'body_paths_mean',
             'body_power_frac', 'los_blocked_frac', 'n_paths']
    cands = [c for c in cands if c in df.columns and df[c].notna().sum() > 2]

    rows = []
    for c in cands:
        for target in ['acc6', 'acc5']:
            sub = df[[c, target]].dropna()
            if len(sub) < 3 or sub[c].nunique() < 2:
                continue
            pr, pp = stats.pearsonr(sub[c], sub[target])
            sr, sp = stats.spearmanr(sub[c], sub[target])
            rows.append({'indicatore': c, 'target': target, 'n': len(sub),
                         'pearson_r': pr, 'pearson_p': pp,
                         'spearman_rho': sr, 'spearman_p': sp})
    corr = pd.DataFrame(rows).sort_values('spearman_p')
    corr_name = 'correlations_ablated.csv' if args.ablate else 'correlations.csv'
    corr.to_csv(out_dir / corr_name, index=False)

    # ── §9.9: calibrazione g, per ogni aggregazione di S ──────────────────
    fits = []
    for col in [c for c in ('S_am', 'S_gm', 'S_min') if c in df.columns]:
        for target in ('acc6', 'acc5'):
            sub = df[[col, target, 'n_test']].dropna()
            sub = sub[sub[col] > 0]
            if len(sub) < 5:
                continue
            f = fit_g(sub[col], sub[target], n_classes=6,
                      n_test=sub['n_test'])
            if f.get('ok'):
                fits.append({'S_agg': col, 'target': target, 'n': len(sub),
                             'S0': f['S0'], 'beta': f['beta'], 'Amax': f['Amax'],
                             'rmse_punti': f['rmse'] * 100, 'mae_punti': f['mae'] * 100})
    if fits:
        fdf = pd.DataFrame(fits).sort_values('rmse_punti')
        fdf.to_csv(out_dir / ('g_fit_ablated.csv' if args.ablate else 'g_fit.csv'), index=False)
        print('\n  calibrazione g (§9.9) — S0 e la soglia di copertura del sensing:')
        print(fdf.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('\n  correlazioni piu forti:')
    print(corr.head(8).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    # ── scatter principale ────────────────────────────────────────────────
    sub = df[df['S'] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, target in zip(axes, ['acc6', 'acc5']):
        s = sub[[('S'), target] + (['los'] if 'los' in sub.columns else [])].dropna()
        if 'los' in s.columns:
            for val, col, lab in [(True, '#1f77b4', 'LOS'), (False, '#d62728', 'NLOS')]:
                m = s['los'] == val
                ax.scatter(np.log10(s.loc[m, 'S']), s.loc[m, target] * 100,
                           c=col, label=lab, s=55, alpha=.85, edgecolors='k', linewidths=.5)
            ax.legend()
        else:
            ax.scatter(np.log10(s['S']), s[target] * 100, s=55, alpha=.85,
                       edgecolors='k', linewidths=.5)
        for _, r in sub.iterrows():
            if np.isfinite(r[target]):
                ax.annotate(int(r['rx']), (np.log10(r['S']), r[target] * 100),
                            fontsize=6.5, alpha=.65,
                            xytext=(3, 3), textcoords='offset points')
        c = corr[(corr.indicatore == 'S') & (corr.target == target)]
        t = (f'  Pearson r={c.pearson_r.iloc[0]:.3f} (p={c.pearson_p.iloc[0]:.1g})'
             f'   Spearman rho={c.spearman_rho.iloc[0]:.3f} (p={c.spearman_p.iloc[0]:.1g})'
             if len(c) else '')
        lab = '6 classi' if target == 'acc6' else '5 classi (IDLE escluso)'
        ax.set_xlabel('log$_{10}$ S(p)')
        ax.set_ylabel(f'accuratezza per posizione [%] — {lab}')
        ax.set_title(lab + '\n' + t, fontsize=9)
        ax.grid(alpha=.3)
    suff = ' — ABLAZIONE feature scale-varianti' if args.ablate else ''
    fig.suptitle(f'S(p) vs accuratezza HAR per posizione — {args.dataset}{suff}', fontsize=11)
    fig.tight_layout()
    stem = 'scatter_S_vs_accuracy' + ('_ablated' if args.ablate else '')
    for ext in ('png', 'pdf'):
        fig.savefig(fig_dir / f'{stem}.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ── per classe ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(21, 3.9), sharey=True)
    for ax, a in zip(axes, MOVING):
        s = df[[f'S_{a}', f'recall_{a}']].dropna()
        s = s[s[f'S_{a}'] > 0]
        ax.scatter(np.log10(s[f'S_{a}']), s[f'recall_{a}'] * 100, s=42,
                   alpha=.85, edgecolors='k', linewidths=.4)
        if len(s) > 2:
            sr, sp = stats.spearmanr(s[f'S_{a}'], s[f'recall_{a}'])
            ax.set_title(f'{a}   rho={sr:.2f} (p={sp:.1g})', fontsize=9)
        ax.set_xlabel(f'log$_{{10}}$ S(p,{a})')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('recall della classe [%]')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(fig_dir / f'scatter_per_class{"_ablated" if args.ablate else ""}.{ext}',
                    dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ── heatmap sulla pianta ──────────────────────────────────────────────
    if df['x'].notna().all() and len(df) > 4:
        xs = np.sort(df['x'].unique())
        ys = np.sort(df['y'].unique())
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
        for ax, (col, lab) in zip(axes, [('S', 'S(p)  [dB]'), ('acc6', 'accuratezza [%]')]):
            G = np.full((len(ys), len(xs)), np.nan)
            for _, r in df.iterrows():
                i, j = np.where(ys == r['y'])[0][0], np.where(xs == r['x'])[0][0]
                G[i, j] = 10 * np.log10(r[col]) if col == 'S' else r[col] * 100
            im = ax.imshow(G, origin='lower', aspect='auto', cmap='viridis',
                           extent=[xs.min() - .5, xs.max() + .5, ys.min() - .5, ys.max() + .5])
            # tramezzo a x=[1.45,1.65], y da -2 a 1
            ax.plot([1.55, 1.55], [ys.min() - .5, 1.0], 'r-', lw=3, alpha=.8)
            ax.set_title(lab); ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
            fig.colorbar(im, ax=ax)
        fig.suptitle('confronto sulla pianta (linea rossa = tramezzo)', fontsize=10)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(fig_dir / f'heatmap{"_ablated" if args.ablate else ""}.{ext}',
                        dpi=150, bbox_inches='tight')
        plt.close(fig)

    print(f'  -> figure in {fig_dir}/')
    return corr


# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default=DEFAULT_DATASET)
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--stages', default='ABCD', help='sottoinsieme di ABCDG, es. ACD; G = path gain per il link budget')
    p.add_argument('--force', action='store_true', help='rifai gli stadi gia in cache')
    p.add_argument('--rx', default=None, help='sottoinsieme rx, es. 0,8,20')
    p.add_argument('--eps', type=float, default=0.0,
                   help='peso del fondo statico nel denominatore di S(p) (0 = solo rumore)')
    p.add_argument('--sigma2', type=float, default=None,
                   help='sigma^2 fisso invece di quello stimato per rx')
    p.add_argument('--agg', default='mean', choices=['mean', 'min', 'gm'],
                   help='aggregazione di S(p,a) sulle classi (§9.5). Tutte e tre vengono comunque '
                        'calcolate come colonne S_am/S_gm/S_min; questa sceglie quale va in S')
    p.add_argument('--body-variants', type=int, default=5)
    p.add_argument('--step-stride', type=int, default=4)
    p.add_argument('--random-motion', action='store_true', default=None,
                   help='traiettorie randomizzate nello stadio B; default: dedotto dal '
                        'suffisso _rndmot del dataset')
    p.add_argument('--scene-env', default=None,
                   help='forza la stanza invece di dedurla dal nome del dataset')
    p.add_argument('--ablate', action='store_true',
                   help='azzera log_amp_rms_t e amp_rms_t: il classificatore puo VEDERE S(p)?')
    args = p.parse_args()

    if args.rx:
        args.rx = [int(v) for v in args.rx.split(',')]
    if args.random_motion is None:
        args.random_motion = args.dataset.endswith('_rndmot')

    out_dir = BASE_DIR / 'results' / 'sp_indicator' / args.dataset
    fig_dir = BASE_DIR / 'figs' / 'sp_indicator' / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    acc_name = 'accuracy_per_rx_ablated.csv' if args.ablate else 'accuracy_per_rx.csv'
    plan = [('A', 'energie e S(p)', 'energies.csv', stage_a),
            ('B', 'ray tracing', 'paths.csv', stage_b),
            ('G', 'guadagno di canale non normalizzato', 'linkgain.csv', stage_g),
            ('C', 'accuratezza per posizione', acc_name, stage_c)]

    for key, label, fname, fn in plan:
        if key not in args.stages.upper():
            continue
        target = out_dir / fname
        print(f'\n=== Stadio {key} — {label}')
        if target.exists() and not args.force:
            print(f'  [CACHE] {fname} esiste gia (--force per rifarlo)')
            continue
        t0 = time.time()
        fn(args, out_dir)
        print(f'  completato in {time.time()-t0:.0f}s')

    if 'D' in args.stages.upper():
        print('\n=== Stadio D — correlazioni e figure')
        stage_d(args, out_dir, fig_dir)

    print('\nFatto.')


if __name__ == '__main__':
    main()
