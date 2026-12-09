#!/usr/bin/env python3
"""
Script autonomo per la generazione dei dataset CSI (H_activity) su tutte le
6 attività (IDLE, WALK, RUN, JUMP, FALL, STAND), simulata multi-RX e reale.

Versione v2: granularità 1 job per variante (non-IDLE), default jobs-per-gpu=3.
Ogni attività non-IDLE genera N_SAMPLES job indipendenti → GPU sature con molti worker.
IDLE resta 1 job per RX (PathSolver eseguito una sola volta, 50 sample AWGN).

Esegue i job in parallelo su GPU disponibili tramite sottoprocessi auto-referenziati:
  - senza --worker → orchestratore (nessun import Sionna)
  - con   --worker ACTIVITY RX_IDX [--variant-idx N] [--real] → worker singola variante

Dataset generati (--dataset-version v3):
  Simulati (--sim):
    dataset_v3/              griglia 9×4, 36 RX, con RIS        (scena: rectroom_furnished_sim)
    dataset_v3_noris/        griglia 9×4, 36 RX, senza RIS

  Reali (--real):
    dataset_real_v3/         rx8 [4,-1.5,1.0], con RIS           (scena: rectroom_furnished_real)
    dataset_real_v3_noris/   rx8, senza RIS
    dataset_real_v3_out_of_grid/    rx NLOS [4,-1.0,1.0], con RIS
    dataset_real_noris/             rx NLOS, senza RIS
    dataset_real_v4/         centro [0.5,0.0,1.0], con RIS
    dataset_real_v4_noris/   centro, senza RIS
    dataset_real_v3_envv3/   rx8, con RIS                         (scena: rectroom_furnished_v3)
    dataset_real_v3_oog_envv3/      rx NLOS, con RIS
    dataset_real_v4_envv3/   centro, con RIS

  materials_metal (stanza metallica: STESSA identica geometria di
  rectroom_furnished_real -- stesse mesh, referenziate non copiate -- con tutti i
  materiali ambientali sostituiti da metallo, persona invariata. È l'unico
  ambiente che isola la variabile materiali: ogni altro cambia anche geometria
  o posizioni gNB/RIS/UE. Stessi TX/RIS/RX e stesse traiettorie dei baseline
  dataset_real_noris / dataset_real_v4_noris, quindi il delta di accuratezza
  dell'HAR è attribuibile ai soli materiali):
    dataset_real_metal/             rx NLOS out-of-grid, con RIS   (scena: rectroom_metal_room)
    dataset_real_metal_noris/       rx NLOS out-of-grid, senza RIS
    dataset_real_v4_metal/          centro stanza (LOS), con RIS
    dataset_real_v4_metal_noris/    centro stanza (LOS), senza RIS

  layout_base / layout_a / layout_b / layout_c (pilot A2 "l'arredo conta?",
  Punto di decisione A: quattro varianti d'arredo della scena della GRIGLIA DI
  TRAINING rectroom_furnished_sim. Guscio, tramezzo, materiali, TX/RIS/RX e
  traiettorie identici fra le quattro -- le traiettorie sono quelle validate sul
  baseline, vedi _ZONE_REFERENCE -- quindi il delta di accuratezza e'
  attribuibile alla sola disposizione dell'arredo. Il modello non riaddestrato
  viene valutato su tutte e quattro):
    dataset_layout_base_noris/      arredo originale (riferimento)
    dataset_layout_a_noris/         cluster traslati in y, stessa densita'
    dataset_layout_b_noris/         meta' dell'arredo rimosso, uniformemente
    dataset_layout_c_noris/         stanza grande vuota, resta solo la piccola

  unknown_room ("alien room", 15m x 3m x 4m, geometria diversa da the rectangular room,
  per testare la generalizzazione a un ambiente mai visto -- non è una
  griglia di training, è una coppia baseline/target a punto fisso, NLOS di
  default o LOS con --real-pos los; vedi TX/RIS/RX_POS_UNKNOWN in cima al
  file):
    dataset_unknown_room_baseline/            rx NLOS fisso, con RIS      (scena: unknown_room_baseline_activity)
    dataset_unknown_room_baseline_noris/      rx NLOS fisso, senza RIS
    dataset_unknown_room_baseline_los/        rx LOS fisso,  con RIS
    dataset_unknown_room_baseline_los_noris/  rx LOS fisso,  senza RIS
    dataset_unknown_room_target/              rx NLOS fisso, con RIS      (scena: unknown_room_target_activity, +oggetti metallici)
    dataset_unknown_room_target_noris/        rx NLOS fisso, senza RIS
    dataset_unknown_room_target_los/          rx LOS fisso,  con RIS
    dataset_unknown_room_target_los_noris/    rx LOS fisso,  senza RIS
    dataset_unknown_room_cluttered/           rx NLOS fisso, con RIS      (scena: unknown_room_cluttered_activity, target + pillar più fitti + armadi accanto alla divisoria + isola scrivania/armadio in mezzo al corridoio)
    dataset_unknown_room_cluttered_noris/     rx NLOS fisso, senza RIS
    dataset_unknown_room_cluttered_los/       rx LOS fisso,  con RIS
    dataset_unknown_room_cluttered_los_noris/ rx LOS fisso,  senza RIS

  ambiente_modificato_posizioni (stesse scene/mobilio di unknown_room_baseline
  e unknown_room_target, ma gNB spostato sulla parete sud (era nord) e RIS
  spostato sulla parete ovest della stanza grande (era parete est della
  piccola); UE LOS/NLOS spostati di conseguenza -- vedi TX/RIS/RX_POS_MODPOS
  in cima al file. Nessuna mesh nuova: le posizioni sono impostate a runtime):
    dataset_ambiente_modificato_posizioni_baseline/            rx NLOS fisso, con RIS      (scena: unknown_room_baseline_activity, nessun oggetto metallico extra)
    dataset_ambiente_modificato_posizioni_baseline_noris/      rx NLOS fisso, senza RIS
    dataset_ambiente_modificato_posizioni_baseline_los/        rx LOS fisso,  con RIS
    dataset_ambiente_modificato_posizioni_baseline_los_noris/  rx LOS fisso,  senza RIS
    dataset_ambiente_modificato_posizioni_target/              rx NLOS fisso, con RIS      (scena: unknown_room_target_activity, +oggetti metallici)
    dataset_ambiente_modificato_posizioni_target_noris/        rx NLOS fisso, senza RIS
    dataset_ambiente_modificato_posizioni_target_los/          rx LOS fisso,  con RIS
    dataset_ambiente_modificato_posizioni_target_los_noris/    rx LOS fisso,  senza RIS

  cross_validation_room (ambiente GENUINAMENTE diverso, non una
  riposizione di unknown_room_*: cartella indoor_envs/ dedicata, partition
  speculare -- stanza piccola/NLOS ora a ovest invece che a est --,
  arredamento diverso (scaffali/armadi/tavoli invece di scrivanie, colonne
  in cemento invece di pilastri metallici), e posizioni gNB/RIS/UE proprie,
  diverse sia dal target (36 posizioni, the rectangular room) che da unknown_room_*.
  Vedi TX/RIS/RX_POS_CVROOM in cima al file):
    dataset_cross_validation_room/              rx NLOS fisso, con RIS      (scena: cross_validation_room_activity)
    dataset_cross_validation_room_noris/        rx NLOS fisso, senza RIS
    dataset_cross_validation_room_los/          rx LOS fisso,  con RIS
    dataset_cross_validation_room_los_noris/    rx LOS fisso,  senza RIS

  --random-motion (ortogonale a tutto il resto: ogni dataset qui sopra ha un
  gemello dataset_*_rndmot/). Senza il flag i parametri di movimento sono
  costanti e identici in ogni ambiente -- WALK sempre periodo 20 step, RUN 10,
  JUMP 5 salti da 0.4 m, FALL una caduta di 37 step, STAND jitter i.i.d. in
  0.10 m -- e fra campioni cambia solo DOVE avviene l'attività, non COME. La
  firma temporale di ogni classe diventa così una costante invariante
  all'ambiente per costruzione, e il test cross-ambiente misura quella invece
  della generalizzazione (un albero di decisione su 4 scalari grezzi
  dell'inviluppo prende già 34-52% cross-stanza, contro un caso del 16.7%).
  Col flag, cadenza / ampiezza del salto / durata della caduta / oscillazione
  vengono estratte per campione. Le POSIZIONI restano identiche al caso fisso,
  così il confronto A/B fra dataset_x e dataset_x_rndmot isola il movimento.
  NB: person.velocity non c'entra ed è codice morto -- il worker chiama
  paths.cir() senza num_time_steps, quindi Sionna non applica mai il Doppler.
  Contano solo le posizioni.

  open_space_room (prima pianta NON a corridoio del progetto: 8.0 x 7.0 x 3.2 m,
  quadrata (aspect ratio 1.14 contro 2.3 del the rectangular room e 5.0 di unknown_room/
  cross_validation_room), e soprattutto con un tramezzo a L invece che dritto,
  quindi il cammino NLOS deve girare DUE angoli invece di uno. Arredo di tipi
  mai usati altrove (tavolo riunioni, divano, librerie, fioriere, vetrata) e
  materiali misti cemento/cartongesso/vetro/legno/metallo. Ha zone di attività
  E fasce Y proprie -- è l'unica stanza abbastanza profonda (7 m) da non poter
  riusare le fasce Y delle altre, tutte da 3 m. Vedi TX/RIS/RX_POS_OSROOM in
  cima al file e indoor_envs/open_space_room/generate_shell.py):
    dataset_open_space_room/              rx NLOS fisso, con RIS      (scena: open_space_room_activity)
    dataset_open_space_room_noris/        rx NLOS fisso, senza RIS
    dataset_open_space_room_los/          rx LOS fisso,  con RIS
    dataset_open_space_room_los_noris/    rx LOS fisso,  senza RIS

Esempi:
    # simulato (train) — ambiente semplificato, griglia 36 RX
    python run_acquisition_parallel_v2.py --sim  --dataset-version v3

    # reale classico — ambiente rectroom_furnished_real, rx8
    python run_acquisition_parallel_v2.py --real --dataset-version v3

    # reale senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --no-ris

    # reale posizione centro stanza
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --real-pos v4

    # reale con ambiente v3 (rectroom_furnished_v3, monitor/PC/finestre/porte), rx8
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env real_v3

    # reale con ambiente v3, posizione centro
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env real_v3 --real-pos v4

    # stanza metallica (stessa geometria di 'real', solo materiali diversi):
    # NLOS, senza RIS -> gemello di dataset_real_noris
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env materials_metal --real-pos out_of_grid --no-ris

    # stanza metallica: LOS (centro stanza), senza RIS -> gemello di dataset_real_v4_noris
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env materials_metal --real-pos v4 --no-ris

    # solo alcune attività
    python run_acquisition_parallel_v2.py --sim --dataset-version v3 --activities WALK,RUN

    # GPU specifiche, più parallelismo
    python run_acquisition_parallel_v2.py --sim --dataset-version v3 --gpus 1,2,3 --jobs-per-gpu 2

    # dry-run (stampa piano senza eseguire)
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env real_v3 --dry-run

    # unknown_room: baseline (sim, punto fisso NLOS, rx_idx ignorato -> sempre rx0)
    python run_acquisition_parallel_v2.py --sim  --dataset-version v3 --scene-env unknown_sim --rx 0

    # unknown_room: target (con oggetti metallici aggiuntivi), NLOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_real

    # unknown_room: target, NLOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_real --no-ris

    # unknown_room: target, LOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_real --real-pos los

    # unknown_room: target, LOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_real --real-pos los --no-ris

    # unknown_room: cluttered (target's clutter + pillar più fitti + armadi accanto alla parete divisoria), NLOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_cluttered

    # unknown_room: cluttered, NLOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_cluttered --no-ris

    # unknown_room: cluttered, LOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_cluttered --real-pos los

    # unknown_room: cluttered, LOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env unknown_cluttered --real-pos los --no-ris

    # ambiente_modificato_posizioni: baseline (gNB/RIS/UE spostati), NLOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env modpos_baseline

    # ambiente_modificato_posizioni: baseline, LOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env modpos_baseline --real-pos los --no-ris

    # ambiente_modificato_posizioni: target (+oggetti metallici), NLOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env modpos_target

    # ambiente_modificato_posizioni: target, LOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env modpos_target --real-pos los --no-ris

    # cross_validation_room (ambiente diverso, non riposizionato): NLOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env cross_validation_room

    # cross_validation_room: NLOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env cross_validation_room --no-ris

    # cross_validation_room: LOS, con RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env cross_validation_room --real-pos los

    # cross_validation_room: LOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env cross_validation_room --real-pos los --no-ris

    # open_space_room (stanza quadrata, tramezzo a L): NLOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env open_space_room --no-ris

    # open_space_room: LOS, senza RIS
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --scene-env open_space_room --real-pos los --no-ris

    # movimento randomizzato per campione (-> dataset_*_rndmot/): griglia di training
    python run_acquisition_parallel_v2.py --sim --dataset-version v3 --no-ris --random-motion

    # movimento randomizzato: un ambiente di test
    python run_acquisition_parallel_v2.py --real --dataset-version v3 --no-ris --random-motion --scene-env open_space_room
"""

import argparse
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from project_paths import dataset_path, DATASET_DIR, ACQ_LOG_DIR

# ─── Costanti condivise orchestratore + worker ────────────────────────────────
FREQ    = 1970e6          # Hz
TX_POS  = [-1.0, 1.89, 1.8]

RX_POSITIONS_SIM = [
    [4,  -1.0, 1.0],
    [4,   1.0, 1.0],
    [-4, -1.0, 1.0],
    [0,    0,  1.0],
]
RX_POS_REAL = [4, -1.0, 1.0]

RIS_POS        = [4.4, 1.0, 1.5]
RIS_ROWS       = 1
RIS_COLS       = 1
RIS_PANEL_ROWS = 4
RIS_PANEL_COLS = 4
N_ANT          = RIS_ROWS * RIS_COLS
N_PANELS       = RIS_PANEL_ROWS * RIS_PANEL_COLS

PERSON_H = 1.75
PERSON_Z = PERSON_H / 2

MAX_DEPTH_GNB    = 10
MAX_DEPTH_RELAY  = 5
PANEL_GROUP_SIZE = 4
SNR_DB           = 18.0
# Revisione 2 (M3/M4): frame per finestra, intervallo fra i frame e antenne RX
# viaggiano nell'ambiente come ACQ_OUT_SUFFIX, perche' il worker e' un processo
# separato. Default = comportamento storico (40 frame, passo non legato a una
# velocita', un'antenna). Con ACQ_FRAME_MS > 0 i parametri di movimento derivano
# da velocita' x intervallo (vedi _motion_params); con ACQ_RX_ANTENNAS = 2 il
# ricevitore e' un array 1x2 a lambda/2 e l'antenna 1 va nei file *_a1.csv.
N_STEPS          = int(os.environ.get('ACQ_N_STEPS', 40))
FRAME_MS         = float(os.environ.get('ACQ_FRAME_MS', 0) or 0) or None
RX_ANTENNAS      = int(os.environ.get('ACQ_RX_ANTENNAS', 1))
# Epoca 2 (4/11/2026): andatura di WALK e RUN (oscillazione verticale del busto a cadenza del
# passo e oscillazione laterale a meta' frequenza). Solo in modalita' temporizzata (ACQ_FRAME_MS):
# senza una durata del frame la cadenza in Hz non ha senso. Default acceso; --no-gait lo spegne.
GAIT             = os.environ.get('ACQ_GAIT', '1') == '1'
GAIT_KEYS        = ('f_step', 'A_z', 'A_x', 'phi_g', 'yaw_deg', 'pitch_deg')
GAIT_SCALE       = float(os.environ.get('ACQ_GAIT_SCALE', 1.0))   # moltiplica le ampiezze (test del 4/11)
# Arti (epoca 2): due gambe e due braccia come parallelepipedi aggiunti alla scena a runtime,
# attaccati al tronco; in WALK/RUN oscillano a frequenza di falcata (micro-Doppler), nelle altre
# classi sono rigidi e seguono l'orientamento del corpo. Il test del 4/11 ha mostrato che il solo
# dondolio/rotazione del tronco rigido non produce una firma di cadenza misurabile.
LIMBS            = os.environ.get('ACQ_LIMBS', '1') == '1'
LIMB_GEOM = {   # (semi-larghezza x, semi-larghezza y, lunghezza, offset laterale x, quota dell'articolazione dai piedi)
    'leg': (0.07, 0.07, 0.85, 0.12, 0.90),
    'arm': (0.045, 0.045, 0.60, 0.36, 1.45),
}
LIMB_NAMES = ('leg_l', 'leg_r', 'arm_l', 'arm_r')


def _limb_mesh_path(kind):
    """PLY di un parallelepipedo centrato nell'origine (asse lungo z), creato se manca."""
    d = BASE_DIR / 'scenes' / 'limbs'
    f = d / f'{kind}.ply'
    if f.exists():
        return f
    hx, hy, L = LIMB_GEOM[kind][:3]
    hz = L / 2
    V = [(sx * hx, sy * hy, sz * hz) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    # 6 facce, 2 triangoli ciascuna, vertici 0..7 = (x-,y-,z-),(x+,y-,z-),(x-,y+,z-),(x+,y+,z-),(x-,y-,z+),...
    F = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7),
         (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    d.mkdir(parents=True, exist_ok=True)
    with open(f, 'w') as fh:
        fh.write('ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\n'
                 f'element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n')
        for v in V:
            fh.write(f'{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n')
        for a, b, c in F:
            fh.write(f'3 {a} {b} {c}\n')
    return f


def _rot_zyx(alpha, beta, gamma):
    """Matrice di rotazione per (alpha=z, beta=y, gamma=x), la convenzione di SceneObject.orientation."""
    import numpy as np
    ca, sa, cb, sb, cg, sg = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta), np.cos(gamma), np.sin(gamma)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rx = np.array([[1, 0, 0], [0, cg, -sg], [0, sg, cg]])
    return Rz @ Ry @ Rx


def _limb_poses(activity, variant, xs, ys, zs, orients):
    """Per frame: {nome arto: (posizione, orientamento)} nel sistema del mondo.

    Il corpo e' posizionato dal centro (PERSON_Z sopra i piedi). L'arto e' un parallelepipedo con
    asse z che pende dall'articolazione (anca o spalla), ruotato di gamma attorno a x (piano
    sagittale: la marcia e' lungo y). In WALK/RUN gamma = Theta * sin(2 pi f_falcata t + phi), gambe
    in controfase fra loro e braccia in controfase con la gamba dello stesso lato; altrove gamma = 0.
    Posizione e orientamento dell'arto seguono la rotazione del corpo (caduta).
    """
    import numpy as np
    n = len(xs)
    t = np.arange(n) * ((FRAME_MS or 140.0) / 1000.0)
    swing = activity in ('WALK', 'RUN') and 'f_step' in variant
    if swing:
        w = np.pi * variant['f_step'] * t + 2.0 * np.pi * variant.get('phi_g', 0.0)   # f_falcata = f_step/2
        th_leg = np.deg2rad(variant.get('leg_deg', 0.0)) * np.sin(w)
        th_arm = np.deg2rad(variant.get('arm_deg', 0.0)) * np.sin(w)
    else:
        th_leg = th_arm = np.zeros(n)
    out = []
    for i in range(n):
        body = np.array([xs[i], ys[i], zs[i]], float)
        bo = orients[i] if orients[i] is not None else (0.0, 0.0, 0.0)
        Rb = _rot_zyx(*bo)
        poses = {}
        for name in LIMB_NAMES:
            kind, side = name.split('_')
            hx, hy, L, dx, zj = LIMB_GEOM[kind]
            sgn = 1.0 if side == 'r' else -1.0
            g = (sgn * th_leg[i]) if kind == 'leg' else (-sgn * th_arm[i])
            joint = np.array([sgn * dx, 0.0, zj - PERSON_Z])             # nel sistema del corpo (centro)
            center = joint + np.array([0.0, (L / 2) * np.sin(g), -(L / 2) * np.cos(g)])
            pos = body + Rb @ center
            poses[name] = ([float(v) for v in pos], (float(bo[0]), float(bo[1]), float(bo[2] + g)))
        out.append(poses)
    return out


def _ensure_limbs(scene, person):
    """Aggiunge gli arti alla scena (una volta per scena caricata), con il materiale della persona."""
    from sionna.rt import SceneObject
    new = [SceneObject(fname=str(_limb_mesh_path(name.split('_')[0])), name=name,
                       radio_material=person.radio_material)
           for name in LIMB_NAMES if scene.get(name) is None]
    if new:
        scene.edit(add=new)          # Sionna RT 2.0: gli oggetti si aggiungono con edit(), non con add()
N_SAMPLES        = 50
N_SC             = 1272

X_ZONES   = [(1.5, 2.7), (0.0, 1.3), (-3.0, -2.0)]
RNG_SEEDS = {'IDLE': 42, 'WALK': 123, 'RUN': 789, 'JUMP': 456, 'FALL': 123, 'STAND': 456}

# ── unknown_room: 15m x 3m x 4m "alien" room, deliberately different from
# the rectangular room, used to test generalization to an unseen room geometry (see
# indoor_envs/unknown_room_baseline/generate_shell.py for the full layout).
# gNB near the north wall of the large room; RIS on the east wall of the
# small room; RX target in NLOS, shielded by the partition (x=[2.5,2.7]).
TX_POS_UNKNOWN         = [-1.5, 1.2, 1.8]
RIS_POS_UNKNOWN        = [7.3, 0.8, 1.5]
RX_POS_UNKNOWN_NLOS    = [6.0, -1.0, 1.0]
RX_POS_UNKNOWN_LOS     = [1.0, -1.0, 1.0]   # reference LOS point, large room

# ── ambiente_modificato_posizioni: same room/furniture as unknown_room_baseline
# and unknown_room_target (no new meshes -- TX/RIS/RX are placed at runtime via
# the Sionna Python API, not baked into the scene XML, so moving them needs no
# mesh/XML changes at all), but TX and RIS moved to different walls and both UE
# points moved accordingly. gNB: south wall of the large room (was north).
# RIS: west wall of the large room (was east wall of the small room) -- kept on
# an X-facing wall deliberately, not moved to a Y-facing one: the RIS panel
# array (panel_positions below) is built varying Y/Z at a fixed X, which is
# only physically correct flush against an X-facing (east/west) wall.
# UE LOS: large room, north side, direct view of the new south-wall gNB.
# UE NLOS: small room, same spot as unknown_room's original NLOS point --
# still shielded by the partition, but now a harder RIS-relay path since RIS
# sits on the opposite (west) wall of the *other* room instead of right next
# to it.
#
# Clearance check against unknown_room_target's existing pillars/desks (the
# baseline scene has no pillars at all, so only target needs this):
#   - TX_POS_MODPOS x=-1.5: reuses the ONE x-strip with no wall pillars on
#     either the north or south band (wall_pillar_ranges() leaves a gap at
#     TX_X=-1.5 +/- TX_BUFFER=0.4 on BOTH bands, since pillar_spans() doesn't
#     know which wall the transmitter is actually on) -- moving TX to the
#     south wall at the same x reuses that pre-existing gap for free.
#   - RIS_POS_MODPOS y=0.22: between the two west-cluster desk rows (desks
#     span y=[-1.3,-0.3] and [0.3,1.3], see generate_furniture.py's ROW_Y)
#     and outside the wall-pillar y-bands ([1.4,1.5]/[-1.5,-1.4]) -- clear
#     regardless of x. The desk-row gap itself isn't fully empty though: an
#     initial y=0.0 placement was found (via an explicit point-vs-mesh-AABB
#     check against the loaded target scene, not just this arithmetic) to
#     land inside appendiabiti_1's bounding box -- the coat rack
#     generate_furniture_target.py plants at cx=COL_A_X+0.15=-7.15, cy=0.0,
#     base spanning y=[-0.15,0.15]. y=0.22 sits in the remaining slack
#     between that base and the north desk row (y=0.3).
#   - RX_POS_MODPOS_LOS y=1.0: also outside both pillar y-bands, and x=0.5 is
#     far from every desk cluster -- clear regardless of x.
#   - RX_POS_MODPOS_NLOS: identical to RX_POS_UNKNOWN_NLOS, already verified
#     clear in the original scene.
#   - All 4 points re-verified with an explicit point-vs-mesh-bounding-box
#     scan over every object in the loaded unknown_room_target scene (not
#     just hand arithmetic) -- see the verification steps in the summary of
#     this change.
TX_POS_MODPOS        = [-1.5, -1.2, 1.8]
RIS_POS_MODPOS        = [-7.3, 0.22, 1.5]   # y=0.22: clear of both the west
                       # desk row (starts y=0.3) and appendiabiti_1 (coat
                       # rack at cx=-7.15,cy=0.0, base spans y=[-0.15,0.15]) --
                       # found by an explicit point-vs-mesh-AABB scene load
                       # check, not just the desk/pillar arithmetic above.
RX_POS_MODPOS_NLOS    = [6.0, -1.0, 1.0]
RX_POS_MODPOS_LOS     = [0.5, 1.0, 1.0]

# ── cross_validation_room: a GENUINELY DIFFERENT room from unknown_room_*,
# not a repositioning of the same one -- own dedicated indoor_envs/ folder,
# own furniture (shelving+cabinets instead of desks, tables+stools instead
# of desks, concrete columns instead of metal pillars), and the partition is
# MIRRORED across x=0 (small/NLOS room on the WEST now, was east) -- see
# indoor_envs/cross_validation_room/generate_shell.py. TX/RIS/RX positions
# are therefore also new, not derived from TX_POS/RIS_POS/RX_POS_REAL_V4/
# RX_POS_REAL (the 36-position training/"target" environment, untouched) nor
# from TX_POS_UNKNOWN/RIS_POS_UNKNOWN (unknown_room's own positions).
#   - gNB: large room (east), north wall, toward the east end, away from the
#     partition -- mirrors unknown_room's "gNB near a short wall" pattern
#     but on the opposite side of a differently-shaped room.
#   - RIS: small room (west), WEST wall -- kept on an X-facing wall
#     deliberately (same panel-array constraint as ambiente_modificato_posizioni
#     above: panel_positions varies Y/Z at fixed X, only correct flush
#     against an east/west wall).
#   - UE LOS: large room (east), direct view of the gNB.
#   - UE NLOS: small room (west), shielded by the (now-west) partition.
# All 4 points verified with an explicit point-vs-mesh-bounding-box scan
# over every object in both loaded scenes (cross_validation_room and
# cross_validation_room_activity) -- zero collisions found on the first
# attempt (unlike ambiente_modificato_posizioni's RIS, which needed a
# post-hoc fix after that same check caught it clipping a coat rack).
TX_POS_CVROOM         = [5.0, 1.2, 1.8]
RIS_POS_CVROOM        = [-7.3, 0.0, 1.5]
RX_POS_CVROOM_NLOS    = [-5.0, -1.0, 1.0]
RX_POS_CVROOM_LOS     = [0.0, -1.0, 1.0]

# ── open_space_room: the first environment in this project that is NOT a long
# narrow corridor. 8.0 x 7.0 x 3.2 m (aspect ratio 1.14, vs 2.3 for the rectangular room and
# 5.0 for unknown_room/cross_validation_room) with an L-SHAPED partition, so the
# NLOS path has to turn two corners instead of one:
#   segment A  x=[0.9,1.1], y=[-3.5,2.6]   (from the south wall, stops short)
#   segment B  y=[2.6,2.8], x=[2.2,4.0]    (to the east wall)
#   doorway    x=[1.1,2.2] at y~2.7 -- the only way into the east pocket
# See indoor_envs/open_space_room/generate_shell.py for the full floor plan.
#
# gNB on the north wall of the main room; RIS on the EAST wall inside the NLOS
# pocket (must be an X-facing wall: panel_positions builds the array by varying
# Y and Z at fixed X -- same constraint that put RIS_POS_CVROOM on a west wall).
# Verified analytically before generating: the gNB->UE_NLOS segment crosses
# partition A at y=0.247, z=1.34 (inside the panel's y=[-3.5,2.6], z=[0,3.2]),
# so the NLOS point is genuinely shadowed; the gNB->UE_LOS segment stays at
# x=[-2.0,-1.5], well west of the partition, and passes above the meeting table
# (z=1.72 at the table's northern edge vs a 0.75 m tabletop).
TX_POS_OSROOM         = [-2.0, 3.35, 1.8]
RIS_POS_OSROOM        = [3.85, -1.0, 1.5]
RX_POS_OSROOM_NLOS    = [3.0, -2.0, 1.0]
RX_POS_OSROOM_LOS     = [-1.5, 0.0, 1.0]

# Activity zones for unknown_room: the room is only 3m deep, and a FALL's
# centre can move up to PERSON_H/2 (~0.875m) from its nominal (x,y) in *any*
# direction (see make_fall_trajectory below), so FALL needs a much larger
# clearance from walls/furniture than WALK/RUN/JUMP/STAND. Furniture is
# clustered near the short ends of the room (indoor_envs/unknown_room_baseline
# /generate_furniture.py), leaving these X ranges as clear, full-depth gaps:
X_ZONES_UNKNOWN        = [(-5.4, -1.0), (-1.0, 2.2), (3.0, 6.3)]
# Y range for WALK/RUN/JUMP/STAND: 0.3m clear of both walls (y=[-1.5,1.5])
ACTIVITY_Y_RANGE_UNKNOWN     = (-1.2, 1.2)
WALK_Y_START_RANGE_UNKNOWN   = (-1.0, -0.3)
WALK_Y_END_RANGE_UNKNOWN     = (0.3, 1.0)
# FALL needs its own, smaller X zones (>=0.875m + margin from furniture/
# partition) and a tight Y range centred in the room:
FALL_X_ZONES_UNKNOWN   = [(-4.75, 1.55), (3.65, 5.65)]
FALL_Y_RANGE_UNKNOWN   = (-0.4, 0.4)

# ── unknown_room_cluttered: same room/partition/TX/RIS/RX as unknown_room_target,
# but with 4 free-standing metal cabinets hugging the partition (x=[2.25,2.50]
# west face, x=[2.70,2.95] east face -- see
# indoor_envs/unknown_room_cluttered/generate_cabinets.py) and much denser wall
# pillars (PILLAR_GAP=0.15 vs target's 0.5). The cabinets narrow the safe
# margin near the partition below what X_ZONES_UNKNOWN/FALL_X_ZONES_UNKNOWN
# assume -- STAND's 0.10m radius and FALL's 0.875m radius can both reach into
# the existing buffer far enough to clip a cabinet edge (full arithmetic in
# generate_cabinets.py's docstring), hence the tightened zones below.
# ACTIVITY_Y_RANGE_UNKNOWN/FALL_Y_RANGE_UNKNOWN need no change: the cabinets'
# y-span [-1.35,0.40] fully contains both, so the x-tightening alone suffices.
#
# On top of the partition cabinets, there's also one genuinely free-standing,
# mid-corridor island (desk + wardrobe, x=[-4.10,-2.75] y=[-0.50,0.50] --
# see indoor_envs/unknown_room_cluttered/generate_midroom_furniture.py) --
# not against any wall/partition, unlike everything else in this scene.
# STAND margin (0.15m) splits the first X zone around it; FALL margin
# (0.975m) is wide enough that it eats the *entire* west portion of the
# first FALL zone (full arithmetic in generate_midroom_furniture.py's
# docstring) -- FALL zone1 shrinks from 6.0m to 3.025m, not eliminated.
# Only one island exists (large room only): the small room's FALL zone
# (3.95,5.65) is only 1.7m wide, narrower than 2*0.975m of required
# clearance alone, so any solid object placed there eliminates that FALL
# zone entirely regardless of exact position -- left untouched for now.
X_ZONES_UNKNOWN_CLUTTERED      = [(-5.4, -4.25), (-2.60, 2.00), (3.20, 6.3)]
FALL_X_ZONES_UNKNOWN_CLUTTERED = [(-1.775, 1.25), (3.95, 5.65)]

# ── cross_validation_room: own activity zones, recomputed from scratch for
# this room's mirrored geometry -- NOT a copy of X_ZONES_UNKNOWN/
# FALL_X_ZONES_UNKNOWN, whose exclusion ranges were tuned for the OLD
# partition position (x=[2.5,2.7]) and don't apply here (partition now at
# x=[-2.7,-2.5], furniture clusters in different spots, TX on the opposite
# side of the room). ACTIVITY_Y_RANGE_UNKNOWN/WALK_Y_*_RANGE_UNKNOWN/
# FALL_Y_RANGE_UNKNOWN ARE reused unchanged: same room depth (3m) and same
# wall-band geometry (columns at y=[1.4,1.5]/[-1.5,-1.4]), only the X-axis
# layout differs.
#
# X_ZONES_CVROOM (WALK/RUN/JUMP/STAND, ~0.1-0.4m margin from each obstacle,
# same convention as X_ZONES_UNKNOWN's margins around its own clusters):
#   - shelf/cabinet cluster ends x=-6.1 (+0.3m margin) -> zone starts -5.8
#   - partition x=[-2.7,-2.5] (+0.3m margin each side) -> -3.0 / -2.2
#   - TX buffer x=[4.6,5.4] (+0.1m margin each side, mirrors unknown_room's
#     0.1m TX-buffer margin) -> zone bound 4.5 / 5.5
#   - table cluster starts x=6.5 (-0.4m margin) -> zone ends 6.1
#
# On top of the above, there are also two genuinely free-standing, mid-
# corridor islands in the large room's open corridor, between the partition
# and the TX buffer -- not against any wall/partition, unlike everything
# else in this scene (see indoor_envs/cross_validation_room/
# generate_midroom_furniture.py):
#   - island 1: cabinet + shelf, x=[0.70,1.85] y=[-0.50,0.50]
#   - island 2: filing cabinet + shelf, x=[2.90,3.85] y=[-0.50,0.50]
# STAND margin (0.15m) carves both out of the middle X zone: exclude
# [0.55,2.00] (island 1) and [2.75,4.00] (island 2) from (-2.2,4.5) ->
# (-2.2,0.55), (2.00,2.75), (4.00,4.5).
X_ZONES_CVROOM = [(-5.8, -3.0), (-2.2, 0.55), (2.00, 2.75), (4.00, 4.5), (5.5, 6.1)]
#
# FALL_X_ZONES_CVROOM (FALL, PERSON_H/2=0.875m + 0.1m margin = 0.975m
# clearance from every obstacle edge, same methodology as
# FALL_X_ZONES_UNKNOWN/FALL_X_ZONES_UNKNOWN_CLUTTERED):
#   - shelf/cabinet end -6.1 -> FALL zone starts -6.1+0.975=-5.125 (round -5.1)
#   - partition start -2.7 -> FALL zone1 ends -2.7-0.975=-3.675 (round -3.7)
#   - partition end -2.5 -> FALL zone2 starts -2.5+0.975=-1.525 (round -1.5)
#   - island 1 x=[0.70,1.85]: exclude [-0.275,2.825] -> ends FALL zone2 at
#     -0.275 (remainder (-1.5,-0.275), non-empty).
#   - island 2 x=[2.90,3.85]: exclude [1.925,4.825] -- together with island
#     1's exclusion this fully swallows the (2.825,3.6) sliver that would
#     otherwise remain between the two islands (already narrower than 2x the
#     FALL margin on its own, so it was marginal even with just island 1 --
#     same "narrow gap eaten entirely" outcome seen for
#     unknown_room_cluttered's small-room FALL zone).
#   - TX buffer start 4.6, island 2's exclusion already ends at 4.825 > 4.6,
#     so no zone re-opens between island 2 and the TX buffer either.
#   - TX buffer end 5.4 (5.4+0.975=6.375) vs table cluster start 6.5
#     (6.5-0.975=5.525): 6.375 > 5.525, still fully consumed, no zone there.
FALL_X_ZONES_CVROOM = [(-5.1, -3.7), (-1.5, -0.275)]

# ── open_space_room: first room deep enough (7m) that the Y ranges above do
# NOT apply -- they were all written for 3m-deep corridors. Hence the
# _UNKNOWN_Y_RANGES table below.
#
# The Y ranges are deliberately IDENTICAL to the rectangular room's (the training grid):
# (-2.0,2.0) for WALK/RUN/JUMP/STAND, (-2.0,-0.5)/(0.5,2.0) for a WALK's
# endpoints. The velocity handed to Sionna is a fixed vector ([0,±1.2,0] for
# WALK, [0,±3.0,0] for RUN -- see make_walk_trajectory/make_run_trajectory),
# but the *positions* interpolate between y_start and y_end, so the length of
# a stride controls how fast the channel decorrelates from step to step.
# Keeping the training room's motion statistics means the accuracy drop
# measured on this room is attributable to the environment and not to the
# person moving differently. (unknown_room had to shorten them -- 0.6-2.0m
# strides vs the rectangular room's 1.0-4.0m -- because it is only 3m deep. At 7m there is
# no such constraint.)
ACTIVITY_Y_RANGE_OSROOM     = (-2.0, 2.0)
WALK_Y_START_RANGE_OSROOM   = (-2.0, -0.5)
WALK_Y_END_RANGE_OSROOM     = (0.5, 2.0)
# FALL is tightened to ±1.4 (not the rectangular room's ±2.0): with the 0.975m halo that
# reaches y=±2.375, which clears the furniture keep-out band at |y|=2.55 by
# 0.175m and partition B at y=2.6 by 0.225m. At ±2.0 it would clip the
# meeting-table chairs.
FALL_Y_RANGE_OSROOM         = (-1.4, 1.4)
#
# X zones. By construction (see generate_furniture.py / generate_pocket_
# furniture.py) the ONLY obstacle inside the activity band |y|<=2.21 is the
# bookshelf run against the west wall -- everything else is parked beyond
# |y|=2.55. So the arithmetic is short, unlike cross_validation_room's.
#
# The margins below are derived from the ACTUAL person mesh rather than from
# the 0.3m rule of thumb the older rooms used: person_silhouette.ply is 0.63m
# wide, i.e. a half-extent of 0.315m on X (and only 0.11m on Y), on top of
# which STAND wobbles within _STAND_RADIUS = 0.10m. So a standing person needs
# 0.415m of clearance on X, not 0.3m. The 0.3m rule is why a first cut of
# these zones had the person clipping the bookshelves and poking through the
# east wall -- caught by sweeping every trajectory of every variant against
# the mesh AABBs before generating anything.
#   - bookshelves end x=-3.5 (+0.415m, rounded)  -> zone 1 starts -3.0
#   - partition A x=[0.9,1.1] (+/-0.415m)        -> zone 1 ends 0.45,
#                                                   zone 2 starts 1.55
#   - east wall x=4.0 (-0.415m, rounded)         -> zone 2 ends 3.5
# No TX buffer: the gNB sits at y=3.35, far outside the band (unlike
# unknown_room/cvroom, whose gNB is inside it).
X_ZONES_OSROOM      = [(-3.0, 0.45), (1.55, 3.5)]
# FALL needs PERSON_H/2 = 0.875m (the body's centre translates that far while
# toppling, see make_fall_trajectory) PLUS the same 0.315m half-extent, so
# 1.19m, rounded to 1.2m -- not the 0.975m the older rooms assumed, which
# silently relied on their furniture being further away than advertised:
#   - bookshelves end -3.5   -> -3.5 + 1.2 = -2.3
#   - partition A starts 0.9 ->  0.9 - 1.2 = -0.3
#   - partition A ends 1.1   ->  1.1 + 1.2 =  2.3
#   - east wall 4.0          ->  4.0 - 1.2 =  2.8
# The pocket keeps a usable (if narrow) FALL zone precisely because no
# furniture was placed mid-pocket: a single island there would have swallowed
# it whole, as happened to unknown_room_cluttered's small room.
FALL_X_ZONES_OSROOM = [(-2.3, -0.3), (2.3, 2.8)]

# mode -> (x_zones, fall_x_zones) OVERRIDES, only for modes whose obstacle
# layout differs from the plain unknown_room_baseline/target geometry.
# build_variants() falls back to (X_ZONES_UNKNOWN, FALL_X_ZONES_UNKNOWN) via
# .get() for every mode not listed here (unknown_sim/unknown_real/
# modpos_baseline/modpos_target all share that same underlying room).
_UNKNOWN_ZONES = {
    'unknown_cluttered':     (X_ZONES_UNKNOWN_CLUTTERED, FALL_X_ZONES_UNKNOWN_CLUTTERED),
    'cross_validation_room': (X_ZONES_CVROOM, FALL_X_ZONES_CVROOM),
    'open_space_room':       (X_ZONES_OSROOM, FALL_X_ZONES_OSROOM),
}

# mode -> (activity_y_range, walk_y_start_range, walk_y_end_range,
# fall_y_range) OVERRIDES. Same .get()-with-fallback contract as
# _UNKNOWN_ZONES above: every mode NOT listed here keeps the original
# unknown_room values, so the trajectories of unknown_sim/unknown_real/
# unknown_cluttered/modpos_*/cross_validation_room are bit-identical to what
# they were before this table existed.
#
# It exists because open_space_room is 7m deep while every previous
# unknown-room is 3m deep, and the Y ranges used to be plain globals -- only
# the X axis had a per-mode override.
_UNKNOWN_Y_RANGES = {
    'open_space_room': (ACTIVITY_Y_RANGE_OSROOM, WALK_Y_START_RANGE_OSROOM,
                         WALK_Y_END_RANGE_OSROOM, FALL_Y_RANGE_OSROOM),
}
_UNKNOWN_Y_RANGES_DEFAULT = (ACTIVITY_Y_RANGE_UNKNOWN, WALK_Y_START_RANGE_UNKNOWN,
                              WALK_Y_END_RANGE_UNKNOWN, FALL_Y_RANGE_UNKNOWN)

# Single source of truth for "is this an unknown-room mode" checks (dataset
# resolution, TX/RIS/RX position selection, activity-zone selection).
UNKNOWN_ROOM_MODES = ('unknown_sim', 'unknown_real', 'unknown_cluttered',
                       'modpos_baseline', 'modpos_target',
                       'cross_validation_room', 'open_space_room')

SCENE_PATHS = {
    'sim': {
        'default': 'scenes/test/rectroom_furnished_sim/rectroom_furnished_sim.xml',
        'IDLE':    'scenes/test/rectroom_furnished/rectroom_furnished.xml',
    },
    'real': {
        'default': 'scenes/legacy/rectroom_furnished_real/rectroom_furnished_real.xml',
        'IDLE':    'scenes/legacy/rectroom_furnished_v2/rectroom_furnished_v2.xml',
    },
    'real_v3': {
        'default': 'scenes/legacy/rectroom_furnished_v3/rectroom_furnished_v3_activity.xml',
        'IDLE':    'scenes/legacy/rectroom_furnished_v3/rectroom_furnished_v3.xml',
    },
    # Stessa geometria di 'real' (le mesh sono le stesse, referenziate dalla
    # cartella di rectroom_furnished_real), solo materiali diversi: tutto metallo
    # tranne la persona. Vedi indoor_envs/rectroom_metal_room/generate_metal_room.py.
    'materials_metal': {
        'default': 'scenes/legacy/rectroom_metal_room/rectroom_metal_room_activity.xml',
        'IDLE':    'scenes/legacy/rectroom_metal_room/rectroom_metal_room.xml',
    },
    # Pilot A2: layout_base e' la scena di training invariata (stessi file di
    # 'sim'), le altre tre sono le varianti d'arredo generate da
    # indoor_envs/rectroom_layouts/generate_layouts.py.
    'layout_base': {
        'default': 'scenes/test/rectroom_furnished_sim/rectroom_furnished_sim.xml',
        'IDLE':    'scenes/test/rectroom_furnished/rectroom_furnished.xml',
    },
    'layout_a': {
        'default': 'scenes/legacy/rectroom_layouts/rectroom_layout_a/rectroom_layout_a_activity.xml',
        'IDLE':    'scenes/legacy/rectroom_layouts/rectroom_layout_a/rectroom_layout_a.xml',
    },
    'layout_b': {
        'default': 'scenes/legacy/rectroom_layouts/rectroom_layout_b/rectroom_layout_b_activity.xml',
        'IDLE':    'scenes/legacy/rectroom_layouts/rectroom_layout_b/rectroom_layout_b.xml',
    },
    'layout_c': {
        'default': 'scenes/legacy/rectroom_layouts/rectroom_layout_c/rectroom_layout_c_activity.xml',
        'IDLE':    'scenes/legacy/rectroom_layouts/rectroom_layout_c/rectroom_layout_c.xml',
    },
    'unknown_sim': {
        'default': 'scenes/legacy/unknown_room_baseline_activity/unknown_room_baseline_activity.xml',
        'IDLE':    'scenes/legacy/unknown_room_baseline/unknown_room_baseline.xml',
    },
    'unknown_real': {
        'default': 'scenes/legacy/unknown_room_target_activity/unknown_room_target_activity.xml',
        'IDLE':    'scenes/legacy/unknown_room_target/unknown_room_target.xml',
    },
    'unknown_cluttered': {
        'default': 'scenes/legacy/unknown_room_cluttered_activity/unknown_room_cluttered_activity.xml',
        'IDLE':    'scenes/legacy/unknown_room_cluttered/unknown_room_cluttered.xml',
    },
    # ambiente_modificato_posizioni: own indoor_envs/ folders, but byte-for-byte
    # copies of unknown_room_baseline's/unknown_room_target's mesh+XML content
    # -- kept as separate dirs (not shared with unknown_sim/unknown_real) so
    # the two can be renamed/edited independently later without affecting each
    # other. Only TX/RIS/RX positions actually differ (TX_POS_MODPOS/
    # RIS_POS_MODPOS/RX_POS_MODPOS_* above), set at runtime, not in the mesh.
    'modpos_baseline': {
        'default': 'scenes/legacy/ambiente_modificato_posizioni_baseline_activity/ambiente_modificato_posizioni_baseline_activity.xml',
        'IDLE':    'scenes/legacy/ambiente_modificato_posizioni_baseline/ambiente_modificato_posizioni_baseline.xml',
    },
    'modpos_target': {
        'default': 'scenes/legacy/ambiente_modificato_posizioni_target_activity/ambiente_modificato_posizioni_target_activity.xml',
        'IDLE':    'scenes/legacy/ambiente_modificato_posizioni_target/ambiente_modificato_posizioni_target.xml',
    },
    # cross_validation_room: genuinely different room (mirrored partition,
    # different furniture types/material story) in its own dedicated
    # indoor_envs/ folder -- not a shared/reused scene.
    'cross_validation_room': {
        'default': 'scenes/legacy/cross_validation_room_activity/cross_validation_room_activity.xml',
        'IDLE':    'scenes/legacy/cross_validation_room/cross_validation_room.xml',
    },
    # open_space_room: squarish 8x7x3.2m room with an L-shaped partition -- the
    # first non-corridor floor plan in the project. Own indoor_envs/ folder,
    # own furniture types (meeting table, sofa, bookshelves, planters, glazed
    # screen), own TX/RIS/RX and own activity zones AND Y ranges.
    'open_space_room': {
        'default': 'scenes/legacy/open_space_room_activity/open_space_room_activity.xml',
        'IDLE':    'scenes/legacy/open_space_room/open_space_room.xml',
    },
}

DIR_DATASET_REAL="dataset_real_v2"
DIR_DATASET="dataset_v2"

SIM_DIRS = {
    'IDLE':  f'{DIR_DATASET}/furnished_idle',
    'WALK':  f'{DIR_DATASET}/walk_furnished',
    'RUN':   f'{DIR_DATASET}/run_furnished',
    'JUMP':  f'{DIR_DATASET}/jump_furnished',
    'FALL':  f'{DIR_DATASET}/fall_furnished',
    'STAND': f'{DIR_DATASET}/stand_furnished',
}
REAL_DIRS = {
    'IDLE':  f'{DIR_DATASET_REAL}/furnished_idle',
    'WALK':  f'{DIR_DATASET_REAL}/walk_furnished',
    'RUN':   f'{DIR_DATASET_REAL}/run_furnished',
    'JUMP':  f'{DIR_DATASET_REAL}/jump_furnished',
    'FALL':  f'{DIR_DATASET_REAL}/fall_furnished',
    'STAND': f'{DIR_DATASET_REAL}/stand_furnished',
}

DIR_DATASET_V3      = "dataset_v3"
DIR_DATASET_REAL_V3 = "dataset_real_v3"

# Griglia 9×4, passo 1m, z=1.0m — 36 posizioni: rx0..rx35
# X: -4,-3,...,4  (9 valori centrati)
# Y: -1.5,-0.5,0.5,1.5  (4 valori centrati, 0.5m dai muri ±2.0m)
RX_POSITIONS_SIM_V3 = [
    [float(x), y, 1.0]
    for y in [-1.5, -0.5, 0.5, 1.5]
    for x in range(-4, 5)
]  # 36 posizioni

SIM_DIRS_V3 = {
    act: d.replace(DIR_DATASET, DIR_DATASET_V3)
    for act, d in SIM_DIRS.items()
}
REAL_DIRS_V3 = {
    act: d.replace(DIR_DATASET_REAL, DIR_DATASET_REAL_V3)
    for act, d in REAL_DIRS.items()
}

RX_POS_REAL_V3 = RX_POSITIONS_SIM_V3[8]   # [4, -1.5, 1.0] — rx8, allineato alla griglia v3

DIR_DATASET_REAL_V3_OOG = "dataset_real_v3_out_of_grid"
REAL_DIRS_V3_OOG = {
    act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V3_OOG)
    for act, d in REAL_DIRS_V3.items()
}

RX_POS_REAL_V4 = [0.5, 0.0, 1.0]   # centro del quadrato rx13,rx14,rx22,rx23

DIR_DATASET_REAL_V4 = "dataset_real_v4"
REAL_DIRS_V4 = {
    act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V4)
    for act, d in REAL_DIRS_V3.items()
}

# ── No-RIS: stessa griglia v3, senza relay RIS ───────────────────────────────
DIR_DATASET_V3_NORIS      = "dataset_v3_noris"
SIM_DIRS_V3_NORIS         = {act: d.replace(DIR_DATASET_V3, DIR_DATASET_V3_NORIS)
                              for act, d in SIM_DIRS_V3.items()}

DIR_DATASET_REAL_V3_NORIS = "dataset_real_v3_noris"   # rx8 grid + no RIS
REAL_DIRS_V3_NORIS        = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V3_NORIS)
                              for act, d in REAL_DIRS_V3.items()}

DIR_DATASET_REAL_NORIS    = "dataset_real_noris"       # out-of-grid (NLOS) + no RIS
REAL_DIRS_NORIS_OOG       = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_NORIS)
                              for act, d in REAL_DIRS_V3.items()}

DIR_DATASET_REAL_V4_NORIS = "dataset_real_v4_noris"   # centro quadrato + no RIS
REAL_DIRS_V4_NORIS        = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V4_NORIS)
                              for act, d in REAL_DIRS_V3.items()}

# ── Ambiente v3 (rectroom_furnished_v3): directory separate per scena più ricca ─
DIR_DATASET_REAL_V3_ENVV3     = "dataset_real_v3_envv3"       # rx8 grid
REAL_DIRS_V3_ENVV3            = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V3_ENVV3)
                                  for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_REAL_V3_OOG_ENVV3 = "dataset_real_v3_oog_envv3"   # out-of-grid
REAL_DIRS_V3_OOG_ENVV3        = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V3_OOG_ENVV3)
                                  for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_REAL_V4_ENVV3     = "dataset_real_v4_envv3"        # centro quadrato
REAL_DIRS_V4_ENVV3            = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V4_ENVV3)
                                  for act, d in REAL_DIRS_V3.items()}

# ── Stanza metallica (rectroom_metal_room): stessa identica geometria di
# rectroom_furnished_real -- stesse mesh, referenziate non copiate -- con tutti i
# materiali ambientali sostituiti da metallo (mat-human invariato). È l'unico
# ambiente del progetto che isola la variabile MATERIALI: ogni altro cambia
# anche geometria (unknown_room_*, cross_validation_room) o posizioni gNB/RIS/UE
# (ambiente_modificato_posizioni_*). Gemelli esatti dei baseline già su disco:
#   dataset_real_metal_noris    <-> dataset_real_noris     (NLOS, out-of-grid)
#   dataset_real_v4_metal_noris <-> dataset_real_v4_noris  (LOS, centro)
# Le due varianti con RIS sono definite per un eventuale seguito, non generate.
DIR_DATASET_REAL_METAL          = "dataset_real_metal"           # out-of-grid (NLOS)
REAL_DIRS_METAL                 = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_METAL)
                                    for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_REAL_METAL_NORIS    = "dataset_real_metal_noris"     # out-of-grid + no RIS
REAL_DIRS_METAL_NORIS           = {act: d.replace(DIR_DATASET_REAL_METAL, DIR_DATASET_REAL_METAL_NORIS)
                                    for act, d in REAL_DIRS_METAL.items()}
DIR_DATASET_REAL_V4_METAL       = "dataset_real_v4_metal"        # centro quadrato (LOS)
REAL_DIRS_V4_METAL              = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_REAL_V4_METAL)
                                    for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_REAL_V4_METAL_NORIS = "dataset_real_v4_metal_noris"  # centro + no RIS
REAL_DIRS_V4_METAL_NORIS        = {act: d.replace(DIR_DATASET_REAL_V4_METAL, DIR_DATASET_REAL_V4_METAL_NORIS)
                                    for act, d in REAL_DIRS_V4_METAL.items()}

# ── Pilot A2 "l'arredo conta?" (Punto di decisione A del §7 del documento di
# ricerca): quattro varianti della scena della GRIGLIA DI TRAINING
# (rectroom_furnished_sim), non di quella "real" -- e' su quella che il modello e'
# stato addestrato, quindi e' li' che la domanda ha senso. Guscio, tramezzo,
# materiali, TX/RIS/RX e traiettorie sono identici fra le quattro: cambia solo
# la disposizione dell'arredo. Vedi indoor_envs/rectroom_layouts/generate_layouts.py.
#   layout_base  arredo originale -- serve generarlo perche' il punto out-of-grid
#                non ha un dataset nella scena sim (esiste solo in quella real,
#                che ha materiali diversi e non sarebbe confrontabile)
#   layout_a     cluster traslati in y, stessa densita'
#   layout_b     meta' dell'arredo rimosso, in modo uniforme
#   layout_c     stanza grande svuotata, resta solo la piccola (riduzione di
#                densita' concentrata nello spazio, contro quella uniforme di b)
# RX in RX_POS_REAL: NLOS e fuori dalla griglia di training, quindi mai visto
# dal modello, ed e' lo stesso punto dell'esperimento sui materiali.
LAYOUT_ENVS = ('layout_base', 'layout_a', 'layout_b', 'layout_c')
LAYOUT_DIRS = {
    env: {act: d.replace(DIR_DATASET_REAL_V3, f'dataset_{env}')
          for act, d in REAL_DIRS_V3.items()}
    for env in LAYOUT_ENVS
}
LAYOUT_DIRS_NORIS = {
    env: {act: d.replace(f'dataset_{env}', f'dataset_{env}_noris')
          for act, d in dirs.items()}
    for env, dirs in LAYOUT_DIRS.items()
}

# Oltre al punto fisso out-of-grid, i layout possono girare su un SOTTOINSIEME
# della griglia di training (--sim --scene-env layout_a --rx 7,12,...): serve a
# verificare che l'invarianza misurata su un punto non sia un caso di quel
# punto. `layout_base` sulla griglia non va generato: sarebbe la scena di
# training con le stesse traiettorie e lo stesso RX, quindi CSI identica bit per
# bit a dataset_v3_noris_rndmot. Il confronto pulito e' fra a, b e c, che sono
# tre arredi diversi mai visti dal modello.
LAYOUT_GRID_DIRS = {
    env: {act: d.replace(DIR_DATASET_V3, f'dataset_{env}_grid')
          for act, d in SIM_DIRS_V3.items()}
    for env in LAYOUT_ENVS
}
LAYOUT_GRID_DIRS_NORIS = {
    env: {act: d.replace(f'dataset_{env}_grid', f'dataset_{env}_grid_noris')
          for act, d in dirs.items()}
    for env, dirs in LAYOUT_GRID_DIRS.items()
}

# ── unknown_room: baseline/target dataset directories (fixed-point eval,
# not a training grid -- see TX/RIS/RX_POS_UNKNOWN above). Four variants per
# side (sim/real): {NLOS,LOS} x {RIS,no-RIS} ─────────────────────────────────
DIR_DATASET_UNKNOWN_SIM  = "dataset_unknown_room_baseline"
DIR_DATASET_UNKNOWN_REAL = "dataset_unknown_room_target"
SIM_DIRS_UNKNOWN  = {act: d.replace(DIR_DATASET_V3, DIR_DATASET_UNKNOWN_SIM)
                      for act, d in SIM_DIRS_V3.items()}
REAL_DIRS_UNKNOWN = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_UNKNOWN_REAL)
                      for act, d in REAL_DIRS_V3.items()}

DIR_DATASET_UNKNOWN_SIM_NORIS  = "dataset_unknown_room_baseline_noris"
DIR_DATASET_UNKNOWN_REAL_NORIS = "dataset_unknown_room_target_noris"
SIM_DIRS_UNKNOWN_NORIS  = {act: d.replace(DIR_DATASET_UNKNOWN_SIM, DIR_DATASET_UNKNOWN_SIM_NORIS)
                            for act, d in SIM_DIRS_UNKNOWN.items()}
REAL_DIRS_UNKNOWN_NORIS = {act: d.replace(DIR_DATASET_UNKNOWN_REAL, DIR_DATASET_UNKNOWN_REAL_NORIS)
                            for act, d in REAL_DIRS_UNKNOWN.items()}

DIR_DATASET_UNKNOWN_SIM_LOS  = "dataset_unknown_room_baseline_los"
DIR_DATASET_UNKNOWN_REAL_LOS = "dataset_unknown_room_target_los"
SIM_DIRS_UNKNOWN_LOS  = {act: d.replace(DIR_DATASET_UNKNOWN_SIM, DIR_DATASET_UNKNOWN_SIM_LOS)
                          for act, d in SIM_DIRS_UNKNOWN.items()}
REAL_DIRS_UNKNOWN_LOS = {act: d.replace(DIR_DATASET_UNKNOWN_REAL, DIR_DATASET_UNKNOWN_REAL_LOS)
                          for act, d in REAL_DIRS_UNKNOWN.items()}

DIR_DATASET_UNKNOWN_SIM_LOS_NORIS  = "dataset_unknown_room_baseline_los_noris"
DIR_DATASET_UNKNOWN_REAL_LOS_NORIS = "dataset_unknown_room_target_los_noris"
SIM_DIRS_UNKNOWN_LOS_NORIS  = {act: d.replace(DIR_DATASET_UNKNOWN_SIM, DIR_DATASET_UNKNOWN_SIM_LOS_NORIS)
                                for act, d in SIM_DIRS_UNKNOWN.items()}
REAL_DIRS_UNKNOWN_LOS_NORIS = {act: d.replace(DIR_DATASET_UNKNOWN_REAL, DIR_DATASET_UNKNOWN_REAL_LOS_NORIS)
                                for act, d in REAL_DIRS_UNKNOWN.items()}

# ── unknown_room_cluttered: mirrors REAL_DIRS_UNKNOWN's structure exactly
# (single fixed point, no rx-grid -- always run with --real, same as
# unknown_room_target, never --sim) since this is a harder real/eval variant,
# not a training-grid variant like unknown_sim. ─────────────────────────────
DIR_DATASET_UNKNOWN_CLUTTERED = "dataset_unknown_room_cluttered"
CLUTTERED_DIRS_UNKNOWN = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_UNKNOWN_CLUTTERED)
                           for act, d in REAL_DIRS_V3.items()}

DIR_DATASET_UNKNOWN_CLUTTERED_NORIS = "dataset_unknown_room_cluttered_noris"
CLUTTERED_DIRS_UNKNOWN_NORIS = {act: d.replace(DIR_DATASET_UNKNOWN_CLUTTERED, DIR_DATASET_UNKNOWN_CLUTTERED_NORIS)
                                 for act, d in CLUTTERED_DIRS_UNKNOWN.items()}

DIR_DATASET_UNKNOWN_CLUTTERED_LOS = "dataset_unknown_room_cluttered_los"
CLUTTERED_DIRS_UNKNOWN_LOS = {act: d.replace(DIR_DATASET_UNKNOWN_CLUTTERED, DIR_DATASET_UNKNOWN_CLUTTERED_LOS)
                               for act, d in CLUTTERED_DIRS_UNKNOWN.items()}

DIR_DATASET_UNKNOWN_CLUTTERED_LOS_NORIS = "dataset_unknown_room_cluttered_los_noris"
CLUTTERED_DIRS_UNKNOWN_LOS_NORIS = {act: d.replace(DIR_DATASET_UNKNOWN_CLUTTERED, DIR_DATASET_UNKNOWN_CLUTTERED_LOS_NORIS)
                                     for act, d in CLUTTERED_DIRS_UNKNOWN.items()}

# ── ambiente_modificato_posizioni: same fixed-point structure as the
# unknown_room_* families above (always --real, no rx-grid), one per base
# room (baseline/target); only TX/RIS/RX differ, not the directory shape. ──
DIR_DATASET_MODPOS_BASELINE = "dataset_ambiente_modificato_posizioni_baseline"
MODPOS_BASELINE_DIRS = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_MODPOS_BASELINE)
                         for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_MODPOS_BASELINE_NORIS = "dataset_ambiente_modificato_posizioni_baseline_noris"
MODPOS_BASELINE_DIRS_NORIS = {act: d.replace(DIR_DATASET_MODPOS_BASELINE, DIR_DATASET_MODPOS_BASELINE_NORIS)
                               for act, d in MODPOS_BASELINE_DIRS.items()}
DIR_DATASET_MODPOS_BASELINE_LOS = "dataset_ambiente_modificato_posizioni_baseline_los"
MODPOS_BASELINE_DIRS_LOS = {act: d.replace(DIR_DATASET_MODPOS_BASELINE, DIR_DATASET_MODPOS_BASELINE_LOS)
                             for act, d in MODPOS_BASELINE_DIRS.items()}
DIR_DATASET_MODPOS_BASELINE_LOS_NORIS = "dataset_ambiente_modificato_posizioni_baseline_los_noris"
MODPOS_BASELINE_DIRS_LOS_NORIS = {act: d.replace(DIR_DATASET_MODPOS_BASELINE, DIR_DATASET_MODPOS_BASELINE_LOS_NORIS)
                                   for act, d in MODPOS_BASELINE_DIRS.items()}

DIR_DATASET_MODPOS_TARGET = "dataset_ambiente_modificato_posizioni_target"
MODPOS_TARGET_DIRS = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_MODPOS_TARGET)
                       for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_MODPOS_TARGET_NORIS = "dataset_ambiente_modificato_posizioni_target_noris"
MODPOS_TARGET_DIRS_NORIS = {act: d.replace(DIR_DATASET_MODPOS_TARGET, DIR_DATASET_MODPOS_TARGET_NORIS)
                             for act, d in MODPOS_TARGET_DIRS.items()}
DIR_DATASET_MODPOS_TARGET_LOS = "dataset_ambiente_modificato_posizioni_target_los"
MODPOS_TARGET_DIRS_LOS = {act: d.replace(DIR_DATASET_MODPOS_TARGET, DIR_DATASET_MODPOS_TARGET_LOS)
                           for act, d in MODPOS_TARGET_DIRS.items()}
DIR_DATASET_MODPOS_TARGET_LOS_NORIS = "dataset_ambiente_modificato_posizioni_target_los_noris"
MODPOS_TARGET_DIRS_LOS_NORIS = {act: d.replace(DIR_DATASET_MODPOS_TARGET, DIR_DATASET_MODPOS_TARGET_LOS_NORIS)
                                 for act, d in MODPOS_TARGET_DIRS.items()}

# ── cross_validation_room: same fixed-point structure as every other
# unknown-room family above (always --real, no rx-grid). ───────────────────
DIR_DATASET_CVROOM = "dataset_cross_validation_room"
CVROOM_DIRS = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_CVROOM)
               for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_CVROOM_NORIS = "dataset_cross_validation_room_noris"
CVROOM_DIRS_NORIS = {act: d.replace(DIR_DATASET_CVROOM, DIR_DATASET_CVROOM_NORIS)
                      for act, d in CVROOM_DIRS.items()}
DIR_DATASET_CVROOM_LOS = "dataset_cross_validation_room_los"
CVROOM_DIRS_LOS = {act: d.replace(DIR_DATASET_CVROOM, DIR_DATASET_CVROOM_LOS)
                    for act, d in CVROOM_DIRS.items()}
DIR_DATASET_CVROOM_LOS_NORIS = "dataset_cross_validation_room_los_noris"
CVROOM_DIRS_LOS_NORIS = {act: d.replace(DIR_DATASET_CVROOM, DIR_DATASET_CVROOM_LOS_NORIS)
                          for act, d in CVROOM_DIRS.items()}

# ── open_space_room: same fixed-point structure as every other unknown-room
# family above (always --real, no rx-grid). Only the two _noris variants are
# generated for the current experiment; the RIS ones are defined so the family
# is complete and a follow-up needs no code change. ────────────────────────
DIR_DATASET_OSROOM = "dataset_open_space_room"
OSROOM_DIRS = {act: d.replace(DIR_DATASET_REAL_V3, DIR_DATASET_OSROOM)
                for act, d in REAL_DIRS_V3.items()}
DIR_DATASET_OSROOM_NORIS = "dataset_open_space_room_noris"
OSROOM_DIRS_NORIS = {act: d.replace(DIR_DATASET_OSROOM, DIR_DATASET_OSROOM_NORIS)
                      for act, d in OSROOM_DIRS.items()}
DIR_DATASET_OSROOM_LOS = "dataset_open_space_room_los"
OSROOM_DIRS_LOS = {act: d.replace(DIR_DATASET_OSROOM, DIR_DATASET_OSROOM_LOS)
                    for act, d in OSROOM_DIRS.items()}
DIR_DATASET_OSROOM_LOS_NORIS = "dataset_open_space_room_los_noris"
OSROOM_DIRS_LOS_NORIS = {act: d.replace(DIR_DATASET_OSROOM, DIR_DATASET_OSROOM_LOS_NORIS)
                          for act, d in OSROOM_DIRS.items()}

# ── open_space_room: griglia di training dedicata ────────────────────────────
# La griglia del the rectangular room (RX_POSITIONS_SIM_V3) NON e' riutilizzabile qui: e'
# dimensionata su una stanza 9.1 x 4.0 m con pareti a x=+-4.55, mentre questa e'
# 8.0 x 7.0 m con pareti a x=+-4.0. Applicandola tale e quale, 12 punti su 36
# sarebbero inutilizzabili -- 8 cadrebbero esattamente sulle pareti est/ovest e
# 4 (x=1.0) finirebbero DENTRO la cavita' del tramezzo a L, fra le sue due facce
# a x=0.9 e x=1.1; quest'ultimo caso un test di collisione AABB non lo vede,
# perche' le pareti sono quad a spessore zero. In piu' coprirebbe solo y da -1.5
# a 1.5 su una stanza profonda 7 m, lasciando 2 m non campionati a nord e a sud.
#
# Griglia propria: 6x6 a passo 1.2 m su entrambi gli assi, da -3.0 a +3.0.
# A z=1.0 m gli unici ostacoli che contano sono gli arredi alti piu' di un metro
# (librerie, armadi archivio, monitor) e i tramezzi: sedie, divano, tavolo e
# scrivanie stanno tutti sotto. Tre punti sono spostati rispetto al reticolo
# regolare per evitarli -- marcati con (*) qui sotto. Verificata: 36/36 punti
# liberi con 0.25 m di margine da ogni mesh.
RX_POSITIONS_OSROOM = [
    [-3.0, -3.00, 1.0], [-1.8, -3.00, 1.0], [-0.6, -3.00, 1.0],
    [ 0.6, -3.00, 1.0], [ 1.8, -2.25, 1.0], [ 3.0, -2.25, 1.0],   # (*) armadi archivio, monitor
    [-3.0, -1.80, 1.0], [-1.8, -1.80, 1.0], [-0.6, -1.80, 1.0],
    [ 0.6, -1.80, 1.0], [ 1.8, -1.80, 1.0], [ 3.0, -1.80, 1.0],
    [-3.0, -0.60, 1.0], [-1.8, -0.60, 1.0], [-0.6, -0.60, 1.0],
    [ 0.6, -0.60, 1.0], [ 1.8, -0.60, 1.0], [ 3.0, -0.60, 1.0],
    [-3.0,  0.60, 1.0], [-1.8,  0.60, 1.0], [-0.6,  0.60, 1.0],
    [ 0.6,  0.60, 1.0], [ 1.8,  0.60, 1.0], [ 3.0,  0.60, 1.0],
    [-3.0,  1.80, 1.0], [-1.8,  1.80, 1.0], [-0.6,  1.80, 1.0],
    [ 0.6,  1.80, 1.0], [ 1.8,  1.80, 1.0], [ 3.0,  1.80, 1.0],
    [-3.0,  3.00, 1.0], [-1.8,  3.00, 1.0], [-0.6,  3.00, 1.0],
    [ 0.6,  3.00, 1.0], [ 1.8,  3.00, 1.0], [ 3.0,  3.15, 1.0],   # (*) tramezzo B
]

DIR_DATASET_OSROOM_GRID = "dataset_open_space_room_grid"
OSROOM_GRID_DIRS = {act: d.replace(DIR_DATASET_V3, DIR_DATASET_OSROOM_GRID)
                     for act, d in SIM_DIRS_V3.items()}
DIR_DATASET_OSROOM_GRID_NORIS = "dataset_open_space_room_grid_noris"
OSROOM_GRID_DIRS_NORIS = {act: d.replace(DIR_DATASET_OSROOM_GRID, DIR_DATASET_OSROOM_GRID_NORIS)
                           for act, d in OSROOM_GRID_DIRS.items()}

# mode -> (posizioni RX, dirs con RIS, dirs senza RIS) per gli ambienti che
# hanno una griglia di training oltre al punto fisso di valutazione. Consultata
# SOLO quando --sim: con --real questi stessi mode restano punti fissi e passano
# da _unknown_room_dirs() come prima.
_GRID_ENVS = {
    'open_space_room': (RX_POSITIONS_OSROOM, OSROOM_GRID_DIRS, OSROOM_GRID_DIRS_NORIS),
    # i layout del pilot A2 usano la griglia del the rectangular room, che e' la loro:
    # stesso guscio, stesso tramezzo, stessi TX/RIS della scena di training.
    **{env: (RX_POSITIONS_SIM_V3, LAYOUT_GRID_DIRS[env], LAYOUT_GRID_DIRS_NORIS[env])
       for env in LAYOUT_ENVS},
}


def _grid_env_dirs(mode, use_ris, rx_idx):
    """dirs e posizione RX per la griglia di training di un ambiente non-the rectangular room."""
    rx_positions, dirs_ris, dirs_noris = _GRID_ENVS[mode]
    return (dirs_noris if not use_ris else dirs_ris), rx_positions[rx_idx]


# mode -> (with-RIS, no-RIS, LOS+RIS, LOS+no-RIS) dict family. Single lookup
# table replaces the old is_sim: bool branching in _unknown_room_dirs() --
# adding a new unknown-room variant only needs a new entry here.
_UNKNOWN_DIR_FAMILIES = {
    'unknown_sim':      (SIM_DIRS_UNKNOWN,       SIM_DIRS_UNKNOWN_NORIS,
                          SIM_DIRS_UNKNOWN_LOS,   SIM_DIRS_UNKNOWN_LOS_NORIS),
    'unknown_real':      (REAL_DIRS_UNKNOWN,      REAL_DIRS_UNKNOWN_NORIS,
                           REAL_DIRS_UNKNOWN_LOS,  REAL_DIRS_UNKNOWN_LOS_NORIS),
    'unknown_cluttered': (CLUTTERED_DIRS_UNKNOWN, CLUTTERED_DIRS_UNKNOWN_NORIS,
                           CLUTTERED_DIRS_UNKNOWN_LOS, CLUTTERED_DIRS_UNKNOWN_LOS_NORIS),
    'modpos_baseline':   (MODPOS_BASELINE_DIRS, MODPOS_BASELINE_DIRS_NORIS,
                           MODPOS_BASELINE_DIRS_LOS, MODPOS_BASELINE_DIRS_LOS_NORIS),
    'modpos_target':     (MODPOS_TARGET_DIRS, MODPOS_TARGET_DIRS_NORIS,
                           MODPOS_TARGET_DIRS_LOS, MODPOS_TARGET_DIRS_LOS_NORIS),
    'cross_validation_room': (CVROOM_DIRS, CVROOM_DIRS_NORIS,
                               CVROOM_DIRS_LOS, CVROOM_DIRS_LOS_NORIS),
    'open_space_room':       (OSROOM_DIRS, OSROOM_DIRS_NORIS,
                               OSROOM_DIRS_LOS, OSROOM_DIRS_LOS_NORIS),
}

# mode -> (tx_pos, ris_pos, rx_los, rx_nlos). Single lookup table for
# per-mode TX/RIS/RX placement, replacing the old blanket
# "TX_POS_UNKNOWN/RIS_POS_UNKNOWN for every is_unknown mode" assumption now
# that ambiente_modificato_posizioni/cross_validation_room need their own.
_UNKNOWN_TX_RIS_RX = {
    'unknown_sim':       (TX_POS_UNKNOWN, RIS_POS_UNKNOWN, RX_POS_UNKNOWN_LOS, RX_POS_UNKNOWN_NLOS),
    'unknown_real':       (TX_POS_UNKNOWN, RIS_POS_UNKNOWN, RX_POS_UNKNOWN_LOS, RX_POS_UNKNOWN_NLOS),
    'unknown_cluttered':  (TX_POS_UNKNOWN, RIS_POS_UNKNOWN, RX_POS_UNKNOWN_LOS, RX_POS_UNKNOWN_NLOS),
    'modpos_baseline':    (TX_POS_MODPOS, RIS_POS_MODPOS, RX_POS_MODPOS_LOS, RX_POS_MODPOS_NLOS),
    'modpos_target':      (TX_POS_MODPOS, RIS_POS_MODPOS, RX_POS_MODPOS_LOS, RX_POS_MODPOS_NLOS),
    'cross_validation_room': (TX_POS_CVROOM, RIS_POS_CVROOM, RX_POS_CVROOM_LOS, RX_POS_CVROOM_NLOS),
    'open_space_room':       (TX_POS_OSROOM, RIS_POS_OSROOM, RX_POS_OSROOM_LOS, RX_POS_OSROOM_NLOS),
}



# ── Ensemble della Fase B: registrazione dinamica ──────────────────────────
# Ogni stanza generata da indoor_envs/ensemble/generate_ensemble.py ha un
# room_spec.json con tutto cio' che serve: scena, zone di attivita', TX/RIS/RX.
# Qui la si iscrive negli stessi sette registri delle stanze scritte a mano,
# cosi' ogni consumatore -- run_worker, build_variants, _expected_output_file,
# sp_indicator_analysis, generate_npz_datasets -- la tratta come le altre senza
# saperne niente. Funziona perche' tutti i registri sono consultati a
# run-time, non copiati all'import (verificato prima di scrivere questo).
#
# Una stanza `ens_NNN` e' un ambiente a griglia: si acquisisce con
#   --sim --dataset-version v3 --scene-env ens_NNN --no-ris --random-motion
# e finisce in dataset_ens_NNN_grid_noris_rndmot/<attivita>/rxK/.
SCENES_DIR = Path(__file__).resolve().parents[1] / 'scenes'
ENSEMBLE_DIR = SCENES_DIR / 'generated'      # generated rooms (ens_NNN) and the grids registered on them (pred_ens_*)
REGISTERED_DIR = SCENES_DIR / 'test'         # hand-modeled test rooms and the grids registered on them (pred_*)


def scene_dir(name):
    """folder of a registered scene (room_spec.json): scenes/generated/<name> or scenes/test/<name>."""
    for d in (ENSEMBLE_DIR, REGISTERED_DIR):
        if (d / name / 'room_spec.json').exists():
            return d / name
    return REGISTERED_DIR / name


# Ostacoli che non stanno nella scena ma che la persona deve evitare: le
# antenne. Nelle stanze scritte a mano i punti RX stanno fuori dalle zone di
# attivita' per costruzione; nell'ensemble gli RX sono un processo di punti
# sullo spazio libero e possono cadere dove la persona cammina. Con il corpo
# che attraversa il ricevitore il ray tracing restituisce numeri privi di
# senso fisico (RX dentro un dielettrico). Il box di mezzo lato 0.25 m, piu' il
# margine di 5 cm di trajectory_is_free, tiene il corpo ad almeno 30 cm.
_EXTRA_OBSTACLES = {}
_RX_KEEPOUT = {}            # mode -> [box per rx], usato solo con rx_keepout='per_rx'
# 17/11 (d10): stanze pred_* che devono usare zone e scena di un'altra stanza per la validazione delle
# traiettorie (campo 'zone_reference' nello spec, es. 'sim' per i punti di test nella training room: cosi'
# le 25 varianti sono identiche a quelle di dataset_v3). Dizionario separato da _ZONE_REFERENCE perche'
# quello e' definito piu' in basso, dopo _load_ensemble() (NameError se scritto da register_ensemble_room).
_ZONE_REFERENCE_SPEC = {}
_CURRENT_RX = None          # rx_idx del job in corso, impostato da run_worker
ANTENNA_KEEPOUT = 0.25


def register_ensemble_room(spec):
    """Iscrive una stanza dell'ensemble nei registri. Idempotente."""
    global UNKNOWN_ROOM_MODES
    rid = spec['room_id']
    SCENE_PATHS[rid] = dict(spec['scene'])
    if spec.get('zone_reference'):
        _ZONE_REFERENCE_SPEC[rid] = spec['zone_reference']
    if rid not in UNKNOWN_ROOM_MODES:
        UNKNOWN_ROOM_MODES = UNKNOWN_ROOM_MODES + (rid,)
    z = spec['zones']
    _UNKNOWN_ZONES[rid] = ([tuple(v) for v in z['x_zones']],
                           [tuple(v) for v in z['fall_x_zones']])
    _UNKNOWN_Y_RANGES[rid] = (tuple(z['y_range']), tuple(z['walk_y_start']),
                              tuple(z['walk_y_end']), tuple(z['fall_y_range']))
    rx = [list(map(float, r)) for r in spec['rx']]
    _UNKNOWN_TX_RIS_RX[rid] = (list(spec['tx']), list(spec['ris']), rx[0], rx[1])
    k = ANTENNA_KEEPOUT
    box = lambda nm, p: {'name': f'keepout_{nm}', 'lo': [p[0] - k, p[1] - k, 0.0], 'hi': [p[0] + k, p[1] + k, p[2] + k]}
    if spec.get('rx_keepout') == 'per_rx':
        # Stanze ad hoc di predict_accuracy.py: decine di candidate RX su tutta
        # la stanza. Vietarle tutte alle traiettorie bloccherebbe ogni
        # corridoio; e fisicamente in ogni job c'e' UN solo ricevitore nella
        # scena. Zona vietata solo per l'RX del job (vedi _CURRENT_RX).
        _EXTRA_OBSTACLES[rid] = [box('tx', spec['tx']), box('ris', spec['ris'])]
        _RX_KEEPOUT[rid] = [box(f'rx{i}', r) for i, r in enumerate(rx)]
    else:
        _EXTRA_OBSTACLES[rid] = [box(nm, p) for nm, p in
                                 [('tx', spec['tx']), ('ris', spec['ris'])] + [(f'rx{i}', r) for i, r in enumerate(rx)]]
    grid = {act: d.replace(DIR_DATASET_V3, f'dataset_{rid}_grid')
            for act, d in SIM_DIRS_V3.items()}
    grid_noris = {act: d.replace(f'dataset_{rid}_grid', f'dataset_{rid}_grid_noris')
                  for act, d in grid.items()}
    _GRID_ENVS[rid] = (rx, grid, grid_noris)
    # il ramo --real (punto fisso) non e' previsto per l'ensemble, ma la
    # famiglia va definita lo stesso: senza, un --real per sbaglio darebbe un
    # KeyError lontano dalla causa invece di finire in una dir riconoscibile
    fixed = {act: d.replace(DIR_DATASET_REAL_V3, f'dataset_{rid}')
             for act, d in REAL_DIRS_V3.items()}
    sub = lambda dirs, a, b: {k: v.replace(a, b) for k, v in dirs.items()}
    _UNKNOWN_DIR_FAMILIES[rid] = (
        fixed, sub(fixed, f'dataset_{rid}', f'dataset_{rid}_noris'),
        sub(fixed, f'dataset_{rid}', f'dataset_{rid}_los'),
        sub(fixed, f'dataset_{rid}', f'dataset_{rid}_los_noris'))


def _load_ensemble():
    import json as _json
    # ens_*: le stanze dell'ensemble. pred_*: stanze ad hoc registrate da
    # predict_accuracy.py (XML + TX dati dall'utente), stesso formato di spec.
    # Il prefisso diverso tiene gli script che enumerano l'ensemble (zeroshot,
    # registro npz, fold) lontani dalle stanze di predizione.
    for p in sorted(ENSEMBLE_DIR.glob('*/room_spec.json')) + sorted(REGISTERED_DIR.glob('*/room_spec.json')):
        register_ensemble_room(_json.loads(p.read_text()))


_load_ensemble()

MOTION_SUFFIX = '_rndmot'
OUT_SUFFIX = os.environ.get('ACQ_OUT_SUFFIX', '')

# I dataset NUOVI nascono sul disco grande: se il dataset non esiste ancora nel
# progetto, se ne crea la cartella in DATA_ROOT e al suo posto un symlink. Il
# resto del codice cerca i dati in <progetto>/dataset_*/ e non se ne accorge.
# Disattivabile con ACQ_DATA_ROOT='' ; se DATA_ROOT non e' scrivibile non fa
# niente (si scrive nel progetto come prima, senza errori).
DATA_ROOT = os.environ.get('ACQ_DATA_ROOT', '')   # public release: datasets are written under <repo>/dataset/; set ACQ_DATA_ROOT to redirect them to a large disk


def _ensure_data_link(dataset_dir_name):
    """Crea <progetto>/dataset/<nome> come symlink a DATA_ROOT/<nome> se non esiste
    (se dataset/ e' esso stesso un symlink a DATA_ROOT, la cartella e' gia' al suo posto)."""
    if not DATA_ROOT:
        return
    DATASET_DIR.mkdir(exist_ok=True)
    link = DATASET_DIR / dataset_dir_name
    if link.exists() or link.is_symlink():
        return                                    # gia' presente, reale o link
    root = Path(DATA_ROOT)
    try:
        if not (root.is_dir() and os.access(root, os.W_OK)):
            return
        (root / dataset_dir_name).mkdir(exist_ok=True)
        if DATASET_DIR.resolve() == root.resolve():
            return                                # epoca 2: dataset/ -> DATA_ROOT, la cartella e' gia' li'
        link.symlink_to(root / dataset_dir_name)
    except FileExistsError:
        pass                                      # un altro worker e' arrivato prima
    except OSError as e:
        print(f'  [WARN] symlink su {DATA_ROOT} non creato ({e}); scrivo nel progetto')


def _with_motion_suffix(dirs, random_motion):
    """dataset_x/walk_furnished -> dataset_x_rndmot/walk_furnished

    I dataset a movimento randomizzato vanno in directory proprie invece di
    sovrascrivere le esistenti, per due motivi: il check di resume è basato solo
    sul nome del file (_expected_output_file + lo skip in execute_job) e nessun
    file registra con quali parametri di movimento è stato prodotto, quindi
    rigenerare sopra salterebbe silenziosamente tutto; e serve poter
    confrontare A/B lo stesso ambiente col movimento vecchio e col nuovo, che è
    la misura di quanto dell'accuratezza veniva dalla firma temporale costante.
    """
    # OUT_SUFFIX: suffisso aggiuntivo (es. '_pred' per le acquisizioni ridotte
    # dello strumento di predizione). Senza, un'acquisizione a 3 varianti su una
    # stanza gia' acquisita finirebbe SOPRA il dataset di training, e il resume
    # per file la salterebbe in silenzio. Viaggia nell'ambiente (ACQ_OUT_SUFFIX)
    # perche' il worker e' un processo separato: cosi' lo vedono orchestratore,
    # worker e _expected_output_file senza toccare sei firme di funzione.
    suffix = (MOTION_SUFFIX if random_motion else '') + OUT_SUFFIX
    if not suffix:
        return dirs
    return {act: d.replace('/', suffix + '/', 1) for act, d in dirs.items()}


def _dump_motion_params(out_dir, activity, variants, random_motion):
    """Salva le 50 varianti accanto ai CSV, così il dataset si autodescrive.

    Serve perché il check di resume guarda solo il nome del file: senza questo,
    davanti a un dataset su disco non c'è modo di sapere con quali parametri di
    movimento è stato prodotto. Scrittura atomica (tmp + replace) perché i ~50
    job della stessa attività girano in parallelo e scrivono tutti lo stesso
    contenuto: una corsa è innocua, un file troncato no.
    """
    import json
    payload = {
        'activity':      activity,
        'random_motion': random_motion,
        'n_steps':       N_STEPS,
        'frame_ms':      FRAME_MS,
        'rx_antennas':   RX_ANTENNAS,
        'gait':          bool(GAIT and FRAME_MS),
        'limbs':         bool(LIMBS and FRAME_MS),
        'seed':          RNG_SEEDS[activity],
        'variants':      variants,
    }
    path = Path(out_dir) / 'motion_params.json'
    tmp  = path.with_suffix(f'.json.tmp{os.getpid()}')
    try:
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)      # diagnostica: non deve far fallire il job


def _unknown_room_dirs(mode, use_ris, real_pos):
    """Sceglie {SIM,REAL,CLUTTERED}_DIRS_UNKNOWN* e RX_POS_UNKNOWN* in base a
    mode/RIS/posizione. `mode` è uno dei valori di UNKNOWN_ROOM_MODES.

    Deve restare in sync fra run_worker() e _expected_output_file() (resume/
    skip-check): entrambi passano semplicemente `mode`/`scene_env` diretti a
    questa funzione, quindi l'unico posto che può disallinearsi è
    _UNKNOWN_DIR_FAMILIES stesso, non due branch booleani separati da tenere
    paralleli come nella versione precedente.
    """
    is_los = (real_pos == 'los')
    _, _, rx_los, rx_nlos = _UNKNOWN_TX_RIS_RX[mode]
    rx_pos = rx_los if is_los else rx_nlos
    base, noris, los, los_noris = _UNKNOWN_DIR_FAMILIES[mode]
    dirs = (los if use_ris else los_noris) if is_los else (base if use_ris else noris)
    return dirs, rx_pos

ACTIVITY_ORDER     = ['IDLE', 'WALK', 'RUN', 'JUMP', 'FALL', 'STAND']
PATH_CSI_D1        = 'csi_matlab/csirs_data_density1.mat'
DEFAULT_PYTHON_BIN = sys.executable
BASE_DIR           = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)

# ─── Materiali (necessari nel worker) ─────────────────────────────────────────
_MAT_COLORS = {
    'concrete':     [0.5,  0.5,  0.5],
    'metal':        [0.75, 0.75, 0.75],
    'wood':         [0.55, 0.27, 0.07],
    'human':        [0.8,  0.6,  0.4],
    'glass':        [0.6,  0.8,  0.9],
    'plasterboard': [0.9,  0.88, 0.85],
}


def _get_material_props(freq_hz):
    f = freq_hz / 1e9
    return {
        'itu-concrete': {'eps': 1.0,  'sig': 0},
        'itu-brick':    {'eps': 3.75, 'sig': 0.038},
        'itu-glass':    {'eps': 6.27, 'sig': 0.0043 * f ** 1.1925},
        'glass':        {'eps': 6.27, 'sig': 0.0043 * f ** 1.1925},
        'itu-wood':     {'eps': 1.99, 'sig': 0.0047 * f ** 1.0718},
        'itu-metal':    {'eps': 1.0,  'sig': 1e7},
        'itu-human':    {'eps': 60.0, 'sig': 1.5},
        'metal':        {'eps': 1.0,  'sig': 1e7},
        'concrete':     {'eps': 5.31, 'sig': 0.0326 * f ** 0.8095},
        'wood':         {'eps': 1.99, 'sig': 0.0047 * f ** 1.0718},
        # ITU-R P.2040 Tab. 3 -- used by open_space_room's partition A
        'plasterboard': {'eps': 2.94, 'sig': 0.0116 * f ** 0.7076},
        # ITU-R P.2040 Tab. 3, aggiunti per l'ensemble della Fase B. Senza queste
        # voci _apply_material_fix cadeva nel ramo di fallback, che legge i
        # parametri dal materiale Sionna e, se la lettura fallisce, assegna IN
        # SILENZIO eps=5.0 sig=0.01: una parete di mattoni o un pavimento in
        # parquet sarebbero diventati un dielettrico generico senza errori.
        'brick':         {'eps': 3.75, 'sig': 0.038},
        'ceiling_board': {'eps': 1.50, 'sig': 0.0005 * f ** 1.1634},
        'chipboard':     {'eps': 2.58, 'sig': 0.0217 * f ** 0.7800},
        # niente 'floorboard': in P.2040 e' definito solo fra 50 e 100 GHz
        'marble':       {'eps': 7.0,  'sig': 0.02},
        'human':        {'eps': 60.0, 'sig': 1.5},
    }


def _apply_material_fix(scene, freq_hz, RadioMaterial):
    fix_props = _get_material_props(freq_hz)
    old_names = list(scene.radio_materials.keys())
    m2m = {}
    for name in old_names:
        old  = scene.get(name)
        base = (name
                .replace('mat-itu_', '').replace('mat-itu-', '')
                .replace('itu_', '').replace('itu-', '')
                .replace('mat-', ''))
        lookup = name if name in fix_props else base
        if lookup in fix_props:
            eps, sig = fix_props[lookup]['eps'], fix_props[lookup]['sig']
        else:
            try:
                eps = float(old.relative_permittivity.numpy())
                sig = float(old.conductivity.numpy())
            except Exception:
                eps, sig = 5.0, 0.01
        nm = RadioMaterial(f'{name}_fix', relative_permittivity=eps, conductivity=sig)
        if base in _MAT_COLORS:
            nm.color = _MAT_COLORS[base]
        scene.add(nm)
        m2m[name] = nm
    for obj in scene.objects.values():
        if obj.radio_material.name in m2m:
            obj.radio_material = m2m[obj.radio_material.name]
    for name in old_names:
        scene.remove(name)


# ─── Traiettorie ──────────────────────────────────────────────────────────────
# Tutte restituiscono (xs, ys, zs, orients, vels):
#   xs, ys, zs  : np.array float (N_STEPS,)
#   orients     : list of (alpha, beta, gamma) o None (se orientazione fissa/verticale)
#   vels        : list of [vx, vy, vz]

def _sample_x(rng, zones=X_ZONES):
    lo, hi = zones[int(rng.integers(0, len(zones)))]
    return float(rng.uniform(lo, hi))


def _triangle_wave(n_cycles, phase, n_steps=None):
    """Onda triangolare 0 -> 1 -> 0, n_cycles periodi su n_steps campioni.

    Sostituisce il tiling a interi quando il movimento è randomizzato: la
    cadenza smette di dover dividere N_STEPS e diventa un parametro continuo.
    n_steps si legge al momento della chiamata (non come default della firma):
    frame_rate_check.py cambia N_STEPS dopo l'import.
    """
    import numpy as np
    if n_steps is None:
        n_steps = N_STEPS
    u = n_cycles * np.arange(n_steps) / n_steps + phase
    return 1.0 - np.abs(2.0 * (u - np.floor(u)) - 1.0)


def _gait_offsets(gait, n):
    """(dx, dz) per frame dell'andatura: busto a f_step (verticale), falcata a f_step/2 (laterale).

    Senza andatura WALK e RUN sono la stessa sagoma rigida che trasla, e differiscono solo per la
    velocita': a 140 ms la differenza e' invisibile (frame incoerenti) e a 10 ms la stima della
    velocita' dal Doppler e' schiacciata dal rumore (diagnosi del 4/11/2026, RECAP). Lo spostamento
    verticale del centro di massa durante il cammino (4-5 cm picco-picco a 1,6-2,1 passi/s) e la
    corsa (8-10 cm a 2,5-3,2 passi/s) e' documentato in biomeccanica ed e' la firma di cadenza che
    il riconoscimento reale sfrutta. Richiede FRAME_MS (durata fisica del frame).
    """
    import numpy as np
    t  = np.arange(n) * (FRAME_MS / 1000.0)
    ph = 2.0 * np.pi * gait['phi_g']
    dz = gait['A_z'] * np.sin(2.0 * np.pi * gait['f_step'] * t + ph)
    dx = gait['A_x'] * np.sin(np.pi * gait['f_step'] * t + ph)
    # Rotazione del tronco: imbardata (asse z) a frequenza di falcata (f_step/2, rotazione
    # assiale del tronco ±4-10 gradi) e beccheggio (asse y) a f_step (flessione ±1-3 gradi).
    # Per una sagoma piatta la rotazione sposta il lobo speculare: e' la modulazione piu' forte
    # del canale a cadenza del passo (lo smoke del 4/11 ha mostrato che il solo dondolio di 2 cm
    # modula poco). Angoli in radianti, convenzione (alpha=z, beta=y, gamma=x) come la caduta.
    yaw   = np.deg2rad(gait.get('yaw_deg', 0.0))   * np.sin(np.pi * gait['f_step'] * t + ph)
    pitch = np.deg2rad(gait.get('pitch_deg', 0.0)) * np.sin(2.0 * np.pi * gait['f_step'] * t + ph)
    orients = [(float(a), float(b), 0.0) for a, b in zip(yaw, pitch)]
    return dx, dz, orients


def _paced_walk(person_x, y_start, y_end, n_cycles, phase, speed, gait=None):
    """Ramo a cadenza continua condiviso da WALK e RUN (con andatura se `gait` e FRAME_MS)."""
    import numpy as np
    ys = y_start + (y_end - y_start) * _triangle_wave(n_cycles, phase)
    n  = len(ys)
    xs, zs = np.full(n, float(person_x)), np.full(n, PERSON_Z)
    orients = [None] * n
    if gait is not None and FRAME_MS:
        dx, dz, orients = _gait_offsets(gait, n)
        xs, zs = xs + dx, zs + dz
    # vels resta coerente col verso del moto. NB: è codice morto -- il worker
    # chiama paths.cir() senza num_time_steps, quindi Sionna non applica mai il
    # Doppler e person.velocity non influenza i dati. Lo si tiene sensato per
    # non lasciare un vettore palesemente sbagliato nella scena.
    dy   = np.diff(ys, append=ys[-1])
    vels = [[0., float(np.sign(d) * speed), 0.] for d in dy]
    return (xs, ys, zs, orients, vels)


def make_walk_trajectory(person_x, y_start, y_end, n_rounds=2, steps_per_half=10,
                          n_cycles=None, phase=0.0, gait=None):
    import numpy as np
    if n_cycles is not None:          # movimento randomizzato
        return _paced_walk(person_x, y_start, y_end, n_cycles, phase, 1.2, gait=gait)
    one_y = np.concatenate([
        np.linspace(y_start, y_end,   steps_per_half),
        np.linspace(y_end,   y_start, steps_per_half),
    ])
    one_v = [[0., 1.2, 0.]] * steps_per_half + [[0., -1.2, 0.]] * steps_per_half
    ys   = np.tile(one_y, n_rounds)
    vels = one_v * n_rounds
    n    = len(ys)
    xs   = np.full(n, float(person_x))
    zs   = np.full(n, PERSON_Z)
    return xs, ys, zs, [None] * n, vels


def make_run_trajectory(person_x, y_start, y_end, n_rounds=4, steps_per_half=5, velocity=3.0,
                         n_cycles=None, phase=0.0, gait=None):
    import numpy as np
    if n_cycles is not None:          # movimento randomizzato
        return _paced_walk(person_x, y_start, y_end, n_cycles, phase, velocity, gait=gait)
    one_y = np.concatenate([
        np.linspace(y_start, y_end,   steps_per_half),
        np.linspace(y_end,   y_start, steps_per_half),
    ])
    one_v = [[0., velocity, 0.]] * steps_per_half + [[0., -velocity, 0.]] * steps_per_half
    ys   = np.tile(one_y, n_rounds)
    vels = one_v * n_rounds
    n    = len(ys)
    xs   = np.full(n, float(person_x))
    zs   = np.full(n, PERSON_Z)
    return xs, ys, zs, [None] * n, vels


def make_jump_trajectory(person_x, person_y,
                          n_jumps=5, jump_height=0.4, phase=None):
    import numpy as np
    n_total = N_STEPS                           # 40
    if phase is not None:                       # movimento randomizzato
        # n_jumps continuo: |sin(pi*u)| dà n_jumps rimbalzi su n_total step
        # senza doverli far dividere esattamente
        u  = n_jumps * np.arange(n_total) / n_total + phase
        zs = PERSON_Z + jump_height * np.abs(np.sin(np.pi * u))
    else:
        n_per_jump = n_total // n_jumps         # 8 step per salto
        t_one  = np.linspace(0, np.pi, n_per_jump)
        z_one  = PERSON_Z + jump_height * np.sin(t_one)
        zs     = np.tile(z_one, n_jumps)[:n_total]
    xs     = np.full(n_total, float(person_x))
    ys     = np.full(n_total, float(person_y))
    orients = [(0., 0., 0.)] * n_total
    vels    = [[0., 0., float(zs[min(i + 1, n_total - 1)] - zs[i])]
               for i in range(n_total)]
    return xs, ys, zs, orients, vels


_FALL_Z_END = 0.15


def make_fall_trajectory(person_x, person_y, fall_phi,
                          z_end=_FALL_Z_END, n_stand=1, n_fall=37, n_ground=2):
    import numpy as np
    n_total = n_stand + n_fall + n_ground
    thetas  = np.concatenate([
        np.zeros(n_stand),
        np.linspace(0, np.pi / 2, n_fall),
        np.full(n_ground, np.pi / 2),
    ])
    xs      = person_x + PERSON_H / 2 * np.sin(thetas) * np.cos(fall_phi)
    ys      = person_y + PERSON_H / 2 * np.sin(thetas) * np.sin(fall_phi)
    zs      = z_end + (PERSON_H / 2 - z_end) * np.cos(thetas)
    orients = [(fall_phi, float(t), 0.) for t in thetas]
    vels    = [[0., 0., 0.]] * n_total
    return xs, ys, zs, orients, vels


_STAND_RADIUS = 0.10


def make_stand_trajectory(center_x, center_y, radius=_STAND_RADIUS,
                           n_steps=None, seed=None, ar_alpha=0.0):
    import numpy as np
    if n_steps is None:
        n_steps = N_STEPS                 # letto alla chiamata, come in _triangle_wave
    rng   = np.random.default_rng(seed)
    r     = radius * np.sqrt(rng.uniform(0, 1, n_steps))
    theta = rng.uniform(0, 2 * np.pi, n_steps)
    dx    = r * np.cos(theta)
    dy    = r * np.sin(theta)
    if ar_alpha:
        # Passeggiata AR(1) invece del jitter i.i.d.: l'oscillazione acquista
        # una correlazione temporale, che con ar_alpha=0 non ha affatto (il
        # suo spettro bianco è di per sé una firma di classe costante).
        # Combinazione convessa di punti del disco -> resta dentro il disco,
        # quindi il raggio massimo non cambia e i margini delle zone di
        # attività (calcolati su _STAND_RADIUS) restano validi.
        for i in range(1, n_steps):
            dx[i] = ar_alpha * dx[i - 1] + (1.0 - ar_alpha) * dx[i]
            dy[i] = ar_alpha * dy[i - 1] + (1.0 - ar_alpha) * dy[i]
    xs    = center_x + dx
    ys    = center_y + dy
    zs    = np.full(n_steps, PERSON_Z)
    vels  = [[0., 0., 0.]] * n_steps
    return xs, ys, zs, [None] * n_steps, vels


# ─── Validazione geometrica delle traiettorie ────────────────────────────────
# Le zone di attivita' scritte a mano lasciavano passare traiettorie che
# attraversano l'arredo: nel the rectangular room il corpo compenetra un mobile nel 56% dei
# campioni della griglia di training, con punte di 22 cm (una persona dentro una
# sedia). La causa e' che le zone tenevano conto delle scrivanie ma non delle
# sedie, e che un solo insieme di zone serviva due vincoli diversi (WALK/RUN
# attraversano la fascia Y a x fisso; JUMP/STAND/FALL sono puntuali).
#
# Invece di ricalcolare zone piu' strette -- che sarebbero comunque conservative,
# perche' ogni variante percorre solo il proprio [y_start, y_end] e non tutta la
# fascia -- si valida la TRAIETTORIA EFFETTIVA e si ricampiona quando collide.
# Le zone restano come distribuzione di proposta. Tassi di accettazione misurati:
# the rectangular room 33-38%, cross_validation_room 74%, unknown_room 77-92%,
# open_space_room 99.6% -- al peggio ~3 tentativi per variante.
_ZONE_CACHE = {}
MAX_ZONE_ATTEMPTS = 300


# Ambienti che devono validare le traiettorie contro la geometria di UN'ALTRA
# scena. Serve al pilot A2: le quattro varianti d'arredo devono vedere
# traiettorie IDENTICHE, altrimenti il confronto misura insieme l'arredo e il
# movimento. Validarle contro il baseline le rende identiche per costruzione, e
# non introduce collisioni: verificato che tutte le 250 varianti accettate sul
# baseline restano libere in layout_a, layout_b e layout_c (gli spostamenti sono
# in y dentro i cluster, e le altre due varianti solo rimuovono arredo).
# E' anche il motivo per cui i corridoi piu' larghi di layout_c non sono un
# problema: lo spazio in piu' c'e' ma non viene usato.
_ZONE_REFERENCE = {env: 'sim' for env in LAYOUT_ENVS}


def _scene_obstacles(mode):
    """(ostacoli, estensione stanza) della scena di `mode`, in cache."""
    mode = _ZONE_REFERENCE.get(mode, _ZONE_REFERENCE_SPEC.get(mode, mode))
    key = mode if mode in SCENE_PATHS else ('sim' if mode is None else mode)
    rx_box = []
    if key in _RX_KEEPOUT and _CURRENT_RX is not None:
        rx_box = [_RX_KEEPOUT[key][_CURRENT_RX]]
    ckey = (key, _CURRENT_RX if rx_box else None)
    if ckey not in _ZONE_CACHE:
        import activity_zones as az
        xml = BASE_DIR / SCENE_PATHS[key]['default']
        obstacles, room = az.obstacles_from_scene(xml)
        # vuoto per ogni stanza che non sia dell'ensemble: comportamento invariato
        _ZONE_CACHE[ckey] = (obstacles + _EXTRA_OBSTACLES.get(key, []) + rx_box, room)
    return _ZONE_CACHE[ckey]


def _variant_is_free(activity, variant, mode):
    import activity_zones as az
    obstacles, room = _scene_obstacles(mode)
    xs, ys, _zs, _o, _v = make_trajectory(activity, variant)
    return az.trajectory_is_free(xs, ys, obstacles, room)


def _accept(activity, draw, mode, zone_check):
    """Estrae una variante finche' la sua traiettoria non e' libera."""
    if not zone_check:
        return draw()
    for _ in range(MAX_ZONE_ATTEMPTS):
        v = draw()
        if _variant_is_free(activity, v, mode):
            return v
    raise RuntimeError(
        f'{activity} in {mode}: nessuna traiettoria libera in {MAX_ZONE_ATTEMPTS} tentativi. '
        f'Le zone di proposta non intersecano spazio libero: vanno riviste con '
        f'`python activity_zones.py --env <ambiente> --dry-run`.')


def build_variants(activity, rng, mode=None, random_motion=False, zone_check=True):
    # unknown_room is much narrower (3m) than the rectangular room (4m) and uses its own,
    # more conservative activity zones -- see X_ZONES_UNKNOWN and
    # FALL_X_ZONES_UNKNOWN/FALL_Y_RANGE_UNKNOWN above for the geometric
    # rationale (FALL needs extra clearance because the body's centre can
    # move up to PERSON_H/2 from its nominal position while falling).
    is_unknown = mode in UNKNOWN_ROOM_MODES
    # unknown_room_cluttered narrows the X zones near the partition (its
    # free-standing cabinets need more clearance than X_ZONES_UNKNOWN/
    # FALL_X_ZONES_UNKNOWN assume -- see generate_cabinets.py);
    # cross_validation_room has its own geometry entirely (mirrored
    # partition, different furniture) so it gets its own zones too; every
    # other unknown-room mode uses the original unknown_room_baseline/target
    # zones (same underlying room, no obstacles near the activity corridor).
    x_zones, fall_x_zones = _UNKNOWN_ZONES.get(mode, (X_ZONES_UNKNOWN, FALL_X_ZONES_UNKNOWN))
    # open_space_room is 7m deep, every other unknown-room is 3m: the Y ranges
    # need a per-mode override too, not just the X zones. Modes absent from
    # _UNKNOWN_Y_RANGES fall back to the original unknown_room values.
    y_range, walk_y_start_rng, walk_y_end_rng, fall_y_range = _UNKNOWN_Y_RANGES.get(
        mode, _UNKNOWN_Y_RANGES_DEFAULT)
    zones      = x_zones if is_unknown else X_ZONES
    y_lo, y_hi = y_range if is_unknown else (-2.0, 2.0)
    walk_y_start = walk_y_start_rng if is_unknown else (-2.0, -0.5)
    walk_y_end   = walk_y_end_rng   if is_unknown else (0.5, 2.0)
    fall_zones   = fall_x_zones if is_unknown else X_ZONES
    fall_y_lo, fall_y_hi = fall_y_range if is_unknown else (-2.0, 2.0)

    import numpy as np
    if activity in ('WALK', 'RUN'):
        def draw():
            return {'x':       _sample_x(rng, zones),
                    'y_start': float(rng.uniform(*walk_y_start)),
                    'y_end':   float(rng.uniform(*walk_y_end))}
    elif activity == 'JUMP':
        def draw():
            return {'x': _sample_x(rng, zones),
                    'y': float(rng.uniform(y_lo, y_hi))}
    elif activity == 'FALL':
        def draw():
            return {'x':   _sample_x(rng, fall_zones),
                    'y':   float(rng.uniform(fall_y_lo, fall_y_hi)),
                    'phi': float(rng.uniform(0, 2 * np.pi))}
    elif activity == 'STAND':
        def draw():
            return {'cx':   _sample_x(rng, zones),
                    'cy':   float(rng.uniform(y_lo, y_hi)),
                    'seed': int(rng.integers(0, 10000))}
    else:
        raise ValueError(f'Attività sconosciuta: {activity}')

    # I parametri di movimento vanno assegnati PRIMA di validare: cambiano la
    # traiettoria (durata e istante della caduta, cadenza, altezza del salto) e
    # quindi cambiano se collide.
    children = rng.spawn(N_SAMPLES) if random_motion else [None] * N_SAMPLES

    variants = []
    for child in children:
        def draw_full(_child=child):
            v = draw()
            if _child is not None:
                v.update(_motion_params(activity, _child.spawn(1)[0], v))
            return v
        variants.append(_accept(activity, draw_full, mode, zone_check))

    return variants


def _motion_params_timed(activity, rng, v, dt):
    """Parametri di movimento quando il frame ha una durata fisica dt [s] (ACQ_FRAME_MS).

    Nel dataset storico il passo per frame non deriva da una velocita' (la cadenza
    n_cycles e' estratta su 40 frame, e il frame interval equivalente, ~140 ms, si
    ricava solo a posteriori: frame_rate_check.py). Qui invece ogni parametro viene
    da velocita' x intervallo: la finestra dura N_STEPS*dt secondi e il corpo si
    sposta di v*dt per frame, cosi' il cambio di fase fra frame resta sotto pi
    (niente aliasing) se dt e' abbastanza corto (10 ms per la corsa a 3 m/s).
    """
    T = N_STEPS * dt
    if activity in ('WALK', 'RUN'):
        D = abs(float(v['y_end']) - float(v['y_start']))
        speed = float(rng.uniform(1.0, 1.5)) if activity == 'WALK' else float(rng.uniform(2.5, 3.5))
        # un ciclo dell'onda triangolare = andata e ritorno = 2D
        phase = float(rng.uniform(0.0, 1.0))
        out = {'n_cycles': speed * T / (2.0 * max(D, 0.3)),
               'speed':    speed,
               'phase':    phase}
        if GAIT:
            # Epoca 2: andatura. I draw stanno DOPO quelli storici, cosi' n_cycles/speed/phase di
            # una variante restano identici con o senza andatura (stesso stream figlio).
            # Falcata = speed/f_step: WALK 0,48-0,94 m, RUN 0,78-1,4 m.
            if activity == 'WALK':
                out['f_step'] = float(rng.uniform(1.6, 2.1))      # passi/s
                out['A_z']    = float(rng.uniform(0.015, 0.025))  # m, picco verticale (4-5 cm p-p)
                out['A_x']    = float(rng.uniform(0.015, 0.030))  # m, oscillazione laterale
            else:
                out['f_step'] = float(rng.uniform(2.5, 3.2))
                out['A_z']    = float(rng.uniform(0.035, 0.050))  # 8-10 cm p-p
                out['A_x']    = float(rng.uniform(0.010, 0.020))
            out['phi_g'] = float(rng.uniform(0.0, 1.0))
            # rotazione del tronco (gradi di picco): imbardata a f_step/2, beccheggio a f_step
            out['yaw_deg']   = float(rng.uniform(4.0, 8.0)) if activity == 'WALK' else float(rng.uniform(6.0, 10.0))
            out['pitch_deg'] = float(rng.uniform(1.0, 3.0))
            if GAIT_SCALE != 1.0:
                for k in ('A_z', 'A_x', 'yaw_deg', 'pitch_deg'):
                    out[k] *= GAIT_SCALE
                out['gait_scale'] = GAIT_SCALE
            if LIMBS:
                # oscillazione degli arti (gradi di picco) a frequenza di falcata
                out['leg_deg'] = float(rng.uniform(20.0, 30.0)) if activity == 'WALK' else float(rng.uniform(30.0, 45.0))
                out['arm_deg'] = float(rng.uniform(15.0, 25.0)) if activity == 'WALK' else float(rng.uniform(25.0, 40.0))
        return out
    if activity == 'JUMP':
        period = float(rng.uniform(0.5, 0.8))              # s per salto
        return {'n_jumps':     T / period,
                'jump_height': float(rng.uniform(0.20, 0.55)),
                'phase':       float(rng.uniform(0.0, 1.0))}
    if activity == 'FALL':
        n_fall = int(round(float(rng.uniform(0.5, 0.8)) / dt))      # caduta di 0,5-0,8 s
        n_fall = max(2, min(n_fall, N_STEPS - 3))
        n_stand_max = max(1, N_STEPS - n_fall - 2)
        n_stand = int(rng.integers(1, min(n_stand_max, int(round(0.8 / dt))) + 1))
        return {'n_stand':  n_stand,
                'n_fall':   n_fall,
                'n_ground': N_STEPS - n_stand - n_fall,   # >= 2 per costruzione
                'z_end':    float(rng.uniform(0.10, 0.25))}
    if activity == 'STAND':
        return {'radius':   float(rng.uniform(0.04, _STAND_RADIUS)),
                'ar_alpha': float(rng.uniform(0.0, 0.8))}
    raise ValueError(f'Attività sconosciuta: {activity}')


def _motion_params(activity, rng, v=None):
    """Parametri di movimento randomizzati per una singola variante.

    Esistono perché con i valori fissi la firma temporale di ogni classe è una
    costante identica in ogni ambiente (WALK sempre periodo 20 step, RUN 10,
    JUMP 8, FALL una caduta di 37): l'etichetta finisce codificata in una
    grandezza che non dipende dalla stanza, e il test cross-ambiente misura
    quella invece della generalizzazione.
    `v` e' la variante gia' estratta (posizione, y_start/y_end): serve solo al
    ramo a frame temporizzati (ACQ_FRAME_MS), che lega la cadenza alla distanza.
    """
    if FRAME_MS:
        return _motion_params_timed(activity, rng, v, FRAME_MS / 1000.0)
    if activity == 'WALK':
        return {'n_cycles': float(rng.uniform(1.2, 3.0)),
                'phase':    float(rng.uniform(0.0, 1.0))}
    if activity == 'RUN':
        return {'n_cycles': float(rng.uniform(3.0, 6.0)),
                'phase':    float(rng.uniform(0.0, 1.0))}
    if activity == 'JUMP':
        return {'n_jumps':     float(rng.uniform(3.0, 7.0)),
                'jump_height': float(rng.uniform(0.20, 0.55)),
                'phase':       float(rng.uniform(0.0, 1.0))}
    if activity == 'FALL':
        n_stand = int(rng.integers(1, 9))        # step in piedi prima di cadere
        # Il limite superiore dipende da n_stand: n_stand + n_fall + n_ground deve
        # fare esattamente N_STEPS, con almeno 2 step a terra. Senza il vincolo
        # n_ground poteva uscire negativo (1..8 + 18..34 arriva a 42 > 40) e
        # make_fall_trajectory falliva su np.full con dimensione negativa.
        n_fall = int(rng.integers(18, min(35, N_STEPS - n_stand - 1)))
        return {'n_stand':  n_stand,
                'n_fall':   n_fall,
                'n_ground': N_STEPS - n_stand - n_fall,   # >= 2 per costruzione
                'z_end':    float(rng.uniform(0.10, 0.25))}
    if activity == 'STAND':
        # radius <= _STAND_RADIUS: i margini di X_ZONES_*/FALL_X_ZONES_* di OGNI
        # stanza sono calcolati su quel valore, allargarlo li renderebbe troppo
        # stretti ovunque, anche negli ambienti che non stiamo rigenerando.
        return {'radius':   float(rng.uniform(0.04, _STAND_RADIUS)),
                'ar_alpha': float(rng.uniform(0.0, 0.8))}
    raise ValueError(f'Attività sconosciuta: {activity}')


def make_trajectory(activity, variant):
    """Un `variant` senza parametri di movimento si comporta esattamente come
    prima che la randomizzazione esistesse: i .get() cadono sui default dei
    generatori, che sono le costanti storiche."""
    gait = {k: variant[k] for k in GAIT_KEYS} if 'f_step' in variant else None   # epoca 2
    if activity == 'WALK':
        return make_walk_trajectory(variant['x'], variant['y_start'], variant['y_end'],
                                     n_cycles=variant.get('n_cycles'),
                                     phase=variant.get('phase', 0.0), gait=gait)
    if activity == 'RUN':
        return make_run_trajectory(variant['x'], variant['y_start'], variant['y_end'],
                                    n_cycles=variant.get('n_cycles'),
                                    phase=variant.get('phase', 0.0), gait=gait)
    if activity == 'JUMP':
        return make_jump_trajectory(variant['x'], variant['y'],
                                     n_jumps=variant.get('n_jumps', 5),
                                     jump_height=variant.get('jump_height', 0.4),
                                     phase=variant.get('phase'))
    if activity == 'FALL':
        return make_fall_trajectory(variant['x'], variant['y'], variant['phi'],
                                     z_end=variant.get('z_end', _FALL_Z_END),
                                     n_stand=variant.get('n_stand', 1),
                                     n_fall=variant.get('n_fall', 37),
                                     n_ground=variant.get('n_ground', 2))
    if activity == 'STAND':
        return make_stand_trajectory(variant['cx'], variant['cy'],
                                      radius=variant.get('radius', _STAND_RADIUS),
                                      seed=variant['seed'],
                                      ar_alpha=variant.get('ar_alpha', 0.0))
    raise ValueError(f'Attività sconosciuta: {activity}')


# ─── Worker — logica Sionna (tutti gli import pesanti qui dentro) ─────────────

def run_worker(activity, rx_idx, real, variant_idx=None, dataset_version='v2', real_pos='grid', use_ris=True, scene_env=None, random_motion=False, zone_check=True):
    """Eseguito nel sottoprocesso. Importa Sionna e genera i CSV per un job."""
    import numpy as np
    import scipy.io
    import torch
    from scipy.interpolate import interp1d
    import sionna.rt
    from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                            PathSolver, RadioMaterial, subcarrier_frequencies)
    from sionna.phy.channel import ApplyOFDMChannel, cir_to_ofdm_channel
    from sionna.phy.ofdm import ResourceGrid, PilotPattern, ResourceGridMapper

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[{activity} rx{rx_idx}{"r" if real else "s"}] Device: {device}')

    # ── Percorsi ───────────────────────────────────────────────────────────
    mode     = scene_env if scene_env else ('real' if real else 'sim')
    is_unknown = mode in UNKNOWN_ROOM_MODES
    if is_unknown:
        tx_pos, ris_pos, _, _ = _UNKNOWN_TX_RIS_RX[mode]
    else:
        tx_pos, ris_pos = TX_POS, RIS_POS
    if (not real) and mode in _GRID_ENVS:
        # griglia di training di un ambiente non-the rectangular room (--sim): il punto fisso
        # di valutazione dello stesso ambiente resta gestito dal ramo sotto.
        # Deve restare in sync con lo stesso ramo in _expected_output_file().
        dirs, rx_pos = _grid_env_dirs(mode, use_ris, rx_idx)
    elif mode in UNKNOWN_ROOM_MODES:
        # unknown_room: fixed-point baseline/target/cluttered/modpos family
        # (not a training grid), single receiver -- see TX/RIS/RX_POS_UNKNOWN
        # and _UNKNOWN_TX_RIS_RX above. --real-pos los selects the LOS point
        # instead of the default NLOS one; --no-ris routes to *_noris/ dirs.
        dirs, rx_pos = _unknown_room_dirs(mode, use_ris, real_pos)
    elif dataset_version == 'v3':
        if real:
            if scene_env == 'real_v3':
                if real_pos == 'out_of_grid':
                    dirs, rx_pos = REAL_DIRS_V3_OOG_ENVV3, RX_POS_REAL
                elif real_pos == 'v4':
                    dirs, rx_pos = REAL_DIRS_V4_ENVV3, RX_POS_REAL_V4
                else:
                    dirs, rx_pos = REAL_DIRS_V3_ENVV3, RX_POS_REAL_V3
            elif scene_env in LAYOUT_ENVS:
                # Pilot A2. Stesso punto RX dei baseline dataset_real_noris:
                # out-of-grid e NLOS, quindi mai visto in addestramento. Deve
                # restare in sync con lo stesso ramo in _expected_output_file().
                dirs = LAYOUT_DIRS_NORIS[scene_env] if not use_ris else LAYOUT_DIRS[scene_env]
                rx_pos = RX_POS_REAL
            elif scene_env == 'materials_metal':
                # Deve restare in sync con lo stesso ramo in
                # _expected_output_file(), o il check di resume/skip cerca nella
                # dir sbagliata. I punti RX sono gli stessi dei baseline
                # dataset_real_noris (out_of_grid) e dataset_real_v4_noris (v4):
                # è ciò che rende il confronto attribuibile ai soli materiali.
                if real_pos == 'v4':
                    dirs, rx_pos = (REAL_DIRS_V4_METAL_NORIS if not use_ris else REAL_DIRS_V4_METAL), RX_POS_REAL_V4
                else:
                    dirs, rx_pos = (REAL_DIRS_METAL_NORIS    if not use_ris else REAL_DIRS_METAL),    RX_POS_REAL
            elif real_pos == 'out_of_grid':
                dirs, rx_pos = (REAL_DIRS_NORIS_OOG if not use_ris else REAL_DIRS_V3_OOG), RX_POS_REAL
            elif real_pos == 'v4':
                dirs, rx_pos = (REAL_DIRS_V4_NORIS  if not use_ris else REAL_DIRS_V4), RX_POS_REAL_V4
            else:
                dirs, rx_pos = (REAL_DIRS_V3_NORIS  if not use_ris else REAL_DIRS_V3), RX_POS_REAL_V3
        else:
            dirs   = SIM_DIRS_V3_NORIS if not use_ris else SIM_DIRS_V3
            rx_pos = RX_POSITIONS_SIM_V3[rx_idx]
    else:
        dirs   = REAL_DIRS if real else SIM_DIRS
        rx_pos = RX_POS_REAL if real else RX_POSITIONS_SIM[rx_idx]
    # Unico punto in cui il suffisso viene applicato, qualunque ramo abbia
    # scelto `dirs`. Deve restare in sync con _expected_output_file().
    dirs = _with_motion_suffix(dirs, random_motion)
    scene_key = SCENE_PATHS[mode]
    scene_path = str(BASE_DIR / scene_key.get(activity, scene_key['default']))

    if real:
        out_dir  = str(dataset_path(dirs[activity]))
        idle_dir = str(dataset_path(dirs['IDLE']))
    else:
        out_dir  = str(dataset_path(dirs[activity]) / f'rx{rx_idx}')
        idle_dir = str(dataset_path(dirs['IDLE'])    / f'rx{rx_idx}')
    _ensure_data_link(Path(dirs[activity]).parts[0])
    os.makedirs(out_dir, exist_ok=True)

    # ── Panel positions ────────────────────────────────────────────────────
    _lambda  = 3e8 / FREQ
    _d_elem  = 0.25 * _lambda
    _pitch_y = RIS_COLS * _d_elem
    _pitch_z = RIS_ROWS * _d_elem
    panel_positions = []
    for _row in range(RIS_PANEL_ROWS):
        for _col in range(RIS_PANEL_COLS):
            _y = ris_pos[1] + (_col - (RIS_PANEL_COLS - 1) / 2) * _pitch_y
            _z = ris_pos[2] + (_row - (RIS_PANEL_ROWS - 1) / 2) * _pitch_z
            panel_positions.append([ris_pos[0], float(_y), float(_z)])

    # ── ResourceGrid ───────────────────────────────────────────────────────
    tx_D1        = scipy.io.loadmat(str(BASE_DIR / PATH_CSI_D1))['txGrid'].T.astype(np.complex64)
    mask_D1_np   = (np.abs(tx_D1) > 1e-10)
    csirs_mask   = mask_D1_np.copy()
    PILOT_SYMBOL_INDICES = np.where(csirs_mask.any(axis=1))[0].tolist()

    mask_t   = torch.tensor(csirs_mask, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
    pilots_t = torch.tensor(tx_D1[csirs_mask], dtype=torch.complex64).unsqueeze(0).unsqueeze(0)
    pilot_pattern = PilotPattern(mask=mask_t, pilots=pilots_t)

    rg = ResourceGrid(
        num_ofdm_symbols=14, fft_size=N_SC, subcarrier_spacing=15e3,
        num_tx=1, num_streams_per_tx=1, cyclic_prefix_length=90,
        pilot_pattern=pilot_pattern,
    )
    rg_mapper  = ResourceGridMapper(rg)
    x_payload  = torch.zeros(1, 1, 1, rg.num_data_symbols, dtype=torch.complex64).to(device)
    x_rg_final = rg_mapper(x_payload)

    snr_linear    = 10 ** (SNR_DB / 10)
    no            = 1.0 / snr_linear
    frequencies   = torch.tensor(subcarrier_frequencies(rg.fft_size, rg.subcarrier_spacing),
                                  dtype=torch.float32)
    channel_apply = ApplyOFDMChannel(add_awgn=True)
    sc_all        = np.arange(N_SC)

    # ── Helper: stima LS + interpolazione per ogni antenna RX ──────────────
    # Restituisce (RX_ANTENNAS, N_SC): con un'antenna e' la vecchia (N_SC,) con
    # un asse in piu'. Il rumore di ApplyOFDMChannel e' indipendente per antenna,
    # come in un ricevitore vero; il canale e' normalizzato per link (la media
    # di |h|^2 su antenne e sottoportanti), quindi le due antenne condividono la
    # stessa costante e il loro rapporto ha senso.
    def _H_from_yw(y_w):
        tx_np = x_rg_final[0, 0, 0].cpu().numpy()
        out = np.zeros((RX_ANTENNAS, N_SC), dtype=np.complex64)
        for ant in range(RX_ANTENNAS):
            y_np  = y_w[0, 0, ant].cpu().numpy()
            H_parts = []
            for sym in PILOT_SYMBOL_INDICES:
                m    = csirs_mask[sym]
                H_ls = y_np[sym, m] / tx_np[sym, m]
                sc_p = np.where(m)[0]
                f_amp = interp1d(sc_p, np.abs(H_ls),             kind='linear', fill_value='extrapolate')
                f_pha = interp1d(sc_p, np.unwrap(np.angle(H_ls)), kind='linear', fill_value='extrapolate')
                H_parts.append(f_amp(sc_all) * np.exp(1j * f_pha(sc_all)))
            out[ant] = np.mean(H_parts, axis=0).astype(np.complex64)
        return out

    # ── Helper: estrai H (RX_ANTENNAS, N_SC) da un paths object ────────────
    def _compute_H_step_from_paths(paths):
        a, tau = paths.cir(normalize_delays=False, out_type='numpy')
        if a.ndim == 5 and a.shape[3] > 1:
            a = a.sum(axis=3, keepdims=True) / np.sqrt(a.shape[3])
            if tau.ndim == 4 and tau.shape[2] > 1:
                tau = tau[:, :, :1, :]
        a_t   = torch.tensor(a,   dtype=torch.complex64).unsqueeze(0).to(device)
        tau_t = torch.tensor(tau, dtype=torch.float32).unsqueeze(0).to(device)
        h_f   = cir_to_ofdm_channel(frequencies, a_t, tau_t, normalize=True)
        y_w   = channel_apply(x_rg_final, h_f, no)
        return _H_from_yw(y_w)

    # ── Helper: H (RX_ANTENNAS, N_SC) da h_f già calcolato (AWGN-only loop) ─
    def _compute_H_step_from_hf(h_f):
        y_w   = channel_apply(x_rg_final, h_f, no)
        return _H_from_yw(y_w)

    # ── Helper: CSV row ────────────────────────────────────────────────────
    def H_to_row(H_cx):
        return ';'.join(
            f"{H_cx[i].real:.6f},{H_cx[i].imag:.6f},"
            f"{np.abs(H_cx[i]):.6f},{np.angle(H_cx[i]):.6f}"
            for i in range(len(H_cx))
        )

    sc_header = ';'.join(str(i) for i in range(N_SC))

    # ── Helper: scrive H (n_steps, RX_ANTENNAS, N_SC) ──────────────────────
    # Antenna 0 nel file storico (<stem>_v<k>.csv, formato invariato: tutta la
    # pipeline a un'antenna legge quello); antenna a >= 1 in <stem>_v<k>_a<a>.csv.
    def write_H(stem, v_idx, H):
        paths_out = []
        for ant in range(RX_ANTENNAS):
            name = f'{stem}_v{v_idx}.csv' if ant == 0 else f'{stem}_v{v_idx}_a{ant}.csv'
            out_path = os.path.join(out_dir, name)
            with open(out_path, 'w') as fout:
                fout.write(f'step;{sc_header}\n')
                for step in range(H.shape[0]):
                    fout.write(f'{step};{H_to_row(H[step, ant])}\n')
            paths_out.append(out_path)
        return paths_out[0]

    # ── GNB variant per-step ───────────────────────────────────────────────
    def run_gnb_variant(scene, p_solver, xs, ys, zs, orients, vels, label='', limbs=None):
        person  = scene.get('person')
        if limbs:
            _ensure_limbs(scene, person)
            limb_objs = {name: scene.get(name) for name in LIMB_NAMES}
        n_steps = len(ys)
        H_list  = []
        for i, (px, py, pz, orient, vel) in enumerate(zip(xs, ys, zs, orients, vels)):
            if orient is not None:
                person.orientation = orient
            person.position = [float(px), float(py), float(pz)]
            person.velocity = vel
            if limbs:
                for name, (lp, lo) in limbs[i].items():
                    limb_objs[name].orientation = lo
                    limb_objs[name].position = lp
            paths = p_solver(
                scene=scene, max_depth=MAX_DEPTH_GNB,
                los=True, specular_reflection=True,
                diffuse_reflection=True, refraction=True,
                synthetic_array=False, seed=41,
            )
            H_list.append(_compute_H_step_from_paths(paths))
            print(f'  [{label}] gNB step {i+1:3d}/{n_steps}', end='\r')
        print()
        return np.array(H_list)

    # ── Relay variant per-step ─────────────────────────────────────────────
    def run_relay_variant(scene, p_solver, xs, ys, zs, orients, vels, label='', limbs=None):
        person  = scene.get('person')
        if limbs:
            _ensure_limbs(scene, person)
            limb_objs = {name: scene.get(name) for name in LIMB_NAMES}
        n_steps = len(ys)
        H_list  = []
        for i, (px, py, pz, orient, vel) in enumerate(zip(xs, ys, zs, orients, vels)):
            if orient is not None:
                person.orientation = orient
            person.position = [float(px), float(py), float(pz)]
            person.velocity = vel
            if limbs:
                for name, (lp, lo) in limbs[i].items():
                    limb_objs[name].orientation = lo
                    limb_objs[name].position = lp
            H_step = np.zeros((RX_ANTENNAS, N_SC), dtype=np.complex64)
            for group_start in range(0, len(panel_positions), PANEL_GROUP_SIZE):
                group = list(range(group_start,
                                   min(group_start + PANEL_GROUP_SIZE, len(panel_positions))))
                for idx in group:
                    scene.add(Transmitter(name=f'TX_RIS_{idx:02d}',
                                          position=panel_positions[idx]))
                paths = p_solver(
                    scene=scene, max_depth=MAX_DEPTH_RELAY,
                    los=True, specular_reflection=True,
                    diffuse_reflection=True, refraction=True,
                    synthetic_array=True, seed=41,
                )
                a, tau = paths.cir(normalize_delays=False, out_type='numpy')
                for local_i in range(len(group)):
                    a_i   = a[:, :, local_i:local_i + 1, :, :]
                    if a_i.shape[3] > 1:
                        a_i = a_i.sum(axis=3, keepdims=True) / np.sqrt(N_ANT)
                    tau_i = (tau[:, local_i:local_i + 1, :1, :] if tau.ndim == 4
                             else tau[:, local_i:local_i + 1, :])
                    a_t   = torch.tensor(a_i,   dtype=torch.complex64).unsqueeze(0).to(device)
                    tau_t = torch.tensor(tau_i, dtype=torch.float32).unsqueeze(0).to(device)
                    h_f   = cir_to_ofdm_channel(frequencies, a_t, tau_t, normalize=True)
                    H_step += _compute_H_step_from_hf(h_f)
                for idx in group:
                    scene.remove(f'TX_RIS_{idx:02d}')
                torch.cuda.empty_cache()
            H_list.append(H_step)
            print(f'  [{label}] RIS step {i+1:3d}/{n_steps}', end='\r')
        print()
        return np.array(H_list)

    # ── load_H_prior: legge v0 e fa media sugli step ──────────────────────
    def load_H_prior(idle_dir_path):
        """H_s (RX_ANTENNAS, N_SC): media sugli step del v0 IDLE di ogni antenna."""
        prior = []
        for ant in range(RX_ANTENNAS):
            name = 'H_activity_v0.csv' if ant == 0 else f'H_activity_v0_a{ant}.csv'
            with open(os.path.join(idle_dir_path, name)) as f:
                f.readline()
                H_steps = []
                for line in f:
                    parts = line.strip().split(';')
                    H_steps.append(np.array([
                        complex(float(v.split(',')[0]), float(v.split(',')[1]))
                        for v in parts[1:]
                    ], dtype=np.complex64))
            prior.append(np.mean(H_steps, axis=0))
        return np.stack(prior)

    # ── Carica scena helper ────────────────────────────────────────────────
    def load_and_setup_scene(scene_path_str):
        scene = load_scene(scene_path_str, merge_shapes=False)
        _apply_material_fix(scene, FREQ, RadioMaterial)
        scene.frequency = FREQ
        # RX_ANTENNAS > 1: array lineare orizzontale a lambda/2 (CSI ratio, M3)
        scene.rx_array  = PlanarArray(num_rows=1, num_cols=RX_ANTENNAS,
                                      vertical_spacing=0.5, horizontal_spacing=0.5,
                                      pattern='dipole', polarization='V')
        scene.add(Receiver(name='RX', position=rx_pos))
        return scene

    # ══════════════════════════════════════════════════════════════════════
    # IDLE: paths calcolati UNA VOLTA, loop N_SAMPLES × N_STEPS solo AWGN
    # ══════════════════════════════════════════════════════════════════════
    if activity == 'IDLE':
        print('Caricamento scena IDLE...')
        scene_ris = load_and_setup_scene(scene_path)
        p_solver  = PathSolver()

        # ── PathSolver gNB — una volta sola ───────────────────────────────
        print('PathSolver gNB...')
        scene_ris.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                          pattern='dipole', polarization='V')
        scene_ris.add(Transmitter(name='TX', position=tx_pos))
        paths_gnb = p_solver(
            scene=scene_ris, max_depth=MAX_DEPTH_GNB,
            los=True, specular_reflection=True,
            diffuse_reflection=True, refraction=True,
            synthetic_array=False, seed=41,
        )
        a_gnb, tau_gnb = paths_gnb.cir(normalize_delays=False, out_type='numpy')
        if a_gnb.ndim == 5 and a_gnb.shape[3] > 1:
            a_gnb = a_gnb.sum(axis=3, keepdims=True) / np.sqrt(a_gnb.shape[3])
            if tau_gnb.ndim == 4 and tau_gnb.shape[2] > 1:
                tau_gnb = tau_gnb[:, :, :1, :]
        a_t   = torch.tensor(a_gnb,   dtype=torch.complex64).unsqueeze(0).to(device)
        tau_t = torch.tensor(tau_gnb, dtype=torch.float32).unsqueeze(0).to(device)
        hf_gnb = cir_to_ofdm_channel(frequencies, a_t, tau_t, normalize=True)
        scene_ris.remove('TX')
        torch.cuda.empty_cache()
        print('  hf_gnb calcolato')

        # ── PathSolver RIS — a gruppi per evitare OOM ─────────────────────
        hf_panels = []
        if use_ris:
            print('PathSolver RIS panels (a gruppi)...')
            scene_ris.tx_array = PlanarArray(num_rows=RIS_ROWS, num_cols=RIS_COLS,
                                              pattern='dipole', polarization='V')
            for group_start in range(0, N_PANELS, PANEL_GROUP_SIZE):
                group_end = min(group_start + PANEL_GROUP_SIZE, N_PANELS)
                group     = list(range(group_start, group_end))
                print(f'  Gruppo panel {group_start}..{group_end - 1}', end='\r')
                for idx in group:
                    scene_ris.add(Transmitter(name=f'TX_RIS_{idx:02d}',
                                               position=panel_positions[idx]))
                paths_ris = p_solver(
                    scene=scene_ris, max_depth=MAX_DEPTH_RELAY,
                    los=True, specular_reflection=True,
                    diffuse_reflection=True, refraction=True,
                    synthetic_array=True, seed=41,
                )
                a_ris, tau_ris = paths_ris.cir(normalize_delays=False, out_type='numpy')
                for local_i in range(len(group)):
                    a_i   = a_ris[:, :, local_i:local_i + 1, :, :]
                    if a_i.shape[3] > 1:
                        a_i = a_i.sum(axis=3, keepdims=True) / np.sqrt(N_ANT)
                    tau_i = (tau_ris[:, local_i:local_i + 1, :1, :] if tau_ris.ndim == 4
                             else tau_ris[:, local_i:local_i + 1, :])
                    a_t   = torch.tensor(a_i,   dtype=torch.complex64).unsqueeze(0).to(device)
                    tau_t = torch.tensor(tau_i, dtype=torch.float32).unsqueeze(0).to(device)
                    hf_panels.append(cir_to_ofdm_channel(frequencies, a_t, tau_t, normalize=True))
                for idx in group:
                    scene_ris.remove(f'TX_RIS_{idx:02d}')
                torch.cuda.empty_cache()
            print(f'\n  {len(hf_panels)} panel h_f calcolati')

        # ── Loop N_SAMPLES — solo AWGN varia ──────────────────────────────
        print(f'\nGenerazione {N_SAMPLES} sample × {N_STEPS} step...')
        for sample_id in range(N_SAMPLES):
            H_sample = np.zeros((N_STEPS, RX_ANTENNAS, N_SC), dtype=np.complex64)
            for step in range(N_STEPS):
                H_row = _compute_H_step_from_hf(hf_gnb).copy()
                for hf in hf_panels:
                    H_row += _compute_H_step_from_hf(hf)
                H_sample[step] = H_row

            out_path = write_H('H_activity', sample_id, H_sample)
            print(f'  sample {sample_id + 1:3d}/{N_SAMPLES} salvato → {out_path}', end='\r')

        print(f'\nIDLE: {N_SAMPLES} sample salvati in {out_dir}/')
        return

    # ══════════════════════════════════════════════════════════════════════
    # Attività con traiettoria: WALK, RUN, JUMP, FALL, STAND
    # ══════════════════════════════════════════════════════════════════════
    rng      = np.random.default_rng(RNG_SEEDS[activity])
    global _CURRENT_RX
    _CURRENT_RX = rx_idx
    variants = build_variants(activity, rng, mode=mode, random_motion=random_motion,
                               zone_check=zone_check)
    _dump_motion_params(out_dir, activity, variants, random_motion)

    H_prior = load_H_prior(idle_dir)
    print(f'H_prior caricato da {idle_dir}/H_activity_v0.csv')

    iter_indices = [variant_idx] if variant_idx is not None else range(N_SAMPLES)
    for v_idx in iter_indices:
        variant = variants[v_idx]
        print(f'\n── {activity} Variant {v_idx + 1}/{N_SAMPLES}  {variant}')

        xs, ys, zs, orients, vels = make_trajectory(activity, variant)
        n_steps = len(ys)
        limbs = _limb_poses(activity, variant, xs, ys, zs, orients) if (LIMBS and FRAME_MS) else None

        scene_v = load_and_setup_scene(scene_path)
        p_solver_v = PathSolver()

        scene_v.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                        pattern='dipole', polarization='V')
        scene_v.add(Transmitter(name='TX', position=tx_pos))
        H_base = run_gnb_variant(scene_v, p_solver_v, xs, ys, zs, orients, vels,
                                  label=f'gnb_{activity.lower()}_v{v_idx}', limbs=limbs)
        scene_v.remove('TX')
        torch.cuda.empty_cache()

        if use_ris:
            scene_v.tx_array = PlanarArray(num_rows=RIS_ROWS, num_cols=RIS_COLS,
                                            pattern='dipole', polarization='V')
            H_ris = run_relay_variant(scene_v, p_solver_v, xs, ys, zs, orients, vels,
                                       label=f'ris_{activity.lower()}_v{v_idx}', limbs=limbs)
            H_cx_combined = H_base + H_ris
        else:
            H_cx_combined = H_base
        del scene_v, p_solver_v
        torch.cuda.empty_cache()
        H_activity    = H_cx_combined - H_prior          # (n_steps, A, SC) - (A, SC)

        write_H('H_combined', v_idx, H_cx_combined)
        out_activity = write_H('H_activity', v_idx, H_activity)

        print(f'  Salvato: {out_activity}')

    print(f'\n{activity}: {N_SAMPLES} variant salvati in {out_dir}/')


# ─── Orchestratore ────────────────────────────────────────────────────────────

@dataclass
class Job:
    name:        str
    activity:    str
    real:        bool
    rx_idx:      int
    variant_idx: int = None   # None = tutte (solo IDLE); intero = singola variante
    depends_on:  str = None


def build_jobs(activities, rx_indices, do_sim, do_real, max_variants=None, regenerate_idle=True):
    jobs = []
    if do_sim:
        for rx in rx_indices:
            idle_name = f'IDLE_sim_rx{rx}' if regenerate_idle else None
            if regenerate_idle:
                jobs.append(Job(idle_name, 'IDLE', False, rx))
            for act in activities:
                if act == 'IDLE':
                    continue
                for v in range(N_SAMPLES if max_variants is None else min(max_variants, N_SAMPLES)):
                    jobs.append(Job(f'{act}_sim_rx{rx}_v{v:03d}', act, False, rx,
                                    variant_idx=v, depends_on=idle_name))
    if do_real:
        idle_name = 'IDLE_real' if regenerate_idle else None
        if regenerate_idle:
            jobs.append(Job(idle_name, 'IDLE', True, 0))
        for act in activities:
            if act == 'IDLE':
                continue
            for v in range(N_SAMPLES if max_variants is None else min(max_variants, N_SAMPLES)):
                jobs.append(Job(f'{act}_real_v{v:03d}', act, True, 0,
                                variant_idx=v, depends_on=idle_name))
    return jobs


def detect_free_gpus(threshold_mib=8000):
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
            text=True,
        )
    except Exception as e:
        print(f'[WARN] nvidia-smi non disponibile ({e}), uso GPU 0 di default')
        return [0]
    gpus = []
    for line in out.strip().splitlines():
        idx, free = line.split(',')
        if int(free.strip()) >= threshold_mib:
            gpus.append(int(idx.strip()))
    return gpus or [0]


def _expected_output_file(job, dataset_version, real_pos, use_ris=True, scene_env=None,
                           random_motion=False):
    """Ritorna il Path del CSV atteso per questo job (per il check di resume)."""
    if (not job.real) and scene_env in _GRID_ENVS:
        # Mirror del ramo _GRID_ENVS in run_worker() sopra.
        dirs, _ = _grid_env_dirs(scene_env, use_ris, job.rx_idx)
    elif scene_env in UNKNOWN_ROOM_MODES:
        # Must mirror the mode in UNKNOWN_ROOM_MODES branch in run_worker()
        # above, or resume/skip-check will look in the wrong dir.
        dirs, _ = _unknown_room_dirs(scene_env, use_ris, real_pos)
    elif dataset_version == 'v3':
        if job.real:
            if scene_env == 'real_v3':
                if real_pos == 'out_of_grid':
                    dirs = REAL_DIRS_V3_OOG_ENVV3
                elif real_pos == 'v4':
                    dirs = REAL_DIRS_V4_ENVV3
                else:
                    dirs = REAL_DIRS_V3_ENVV3
            elif scene_env in LAYOUT_ENVS:
                # Mirror del ramo LAYOUT_ENVS in run_worker() sopra.
                dirs = LAYOUT_DIRS_NORIS[scene_env] if not use_ris else LAYOUT_DIRS[scene_env]
            elif scene_env == 'materials_metal':
                # Mirror del ramo materials_metal in run_worker() sopra.
                if real_pos == 'v4':
                    dirs = REAL_DIRS_V4_METAL_NORIS if not use_ris else REAL_DIRS_V4_METAL
                else:
                    dirs = REAL_DIRS_METAL_NORIS    if not use_ris else REAL_DIRS_METAL
            elif real_pos == 'out_of_grid':
                dirs = REAL_DIRS_NORIS_OOG if not use_ris else REAL_DIRS_V3_OOG
            elif real_pos == 'v4':
                dirs = REAL_DIRS_V4_NORIS  if not use_ris else REAL_DIRS_V4
            else:
                dirs = REAL_DIRS_V3_NORIS  if not use_ris else REAL_DIRS_V3
        else:
            dirs = SIM_DIRS_V3_NORIS if not use_ris else SIM_DIRS_V3
    else:
        dirs = REAL_DIRS if job.real else SIM_DIRS
    # Mirror di run_worker(): stesso helper, stesso punto della catena.
    dirs = _with_motion_suffix(dirs, random_motion)
    v = (N_SAMPLES - 1) if job.activity == 'IDLE' else job.variant_idx
    act_dir = Path(dirs[job.activity])
    if job.real:
        return dataset_path(act_dir) / f'H_activity_v{v}.csv'
    else:
        return dataset_path(act_dir) / f'rx{job.rx_idx}' / f'H_activity_v{v}.csv'


def execute_job(job, gpu, log_dir, python_bin, dataset_version='v2', real_pos='grid', use_ris=True, scene_env=None, random_motion=False, zone_check=True):
    out_file = _expected_output_file(job, dataset_version, real_pos, use_ris, scene_env, random_motion)
    if out_file.exists():
        print(f'[SKIP] {job.name:<24} (già presente)')
        return True

    cmd = [python_bin, str(BASE_DIR / 'twin' / 'run_acquisition_parallel_v2.py'),
           '--worker', job.activity, str(job.rx_idx)]
    if job.variant_idx is not None:
        cmd += ['--variant-idx', str(job.variant_idx)]
    if job.real:
        cmd.append('--real')
    cmd += ['--dataset-version', dataset_version]
    cmd += ['--real-pos', real_pos]
    if not use_ris:
        cmd.append('--no-ris')
    if scene_env:
        cmd += ['--scene-env', scene_env]
    if random_motion:
        cmd.append('--random-motion')
    if not zone_check:
        cmd.append('--no-zone-check')

    log_path = log_dir / f'{job.name}.log'
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)

    t0 = time.time()
    with open(log_path, 'w') as logf:
        proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env,
                               stdout=logf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    ok = proc.returncode == 0
    status = 'OK  ' if ok else f'FAIL(rc={proc.returncode})'
    print(f'[{status}] {job.name:<24} gpu={gpu}  {dt / 60:.1f} min  log={log_path.name}')
    return ok


def run_job(job, gpu_queue, dep_future, log_dir, python_bin, dataset_version='v2', real_pos='grid', use_ris=True, scene_env=None, random_motion=False, zone_check=True):
    if dep_future is not None:
        if not dep_future.result():
            print(f'[SKIP] {job.name}: dipendenza {job.depends_on} fallita')
            return False
    gpu = gpu_queue.get()
    try:
        return execute_job(job, gpu, log_dir, python_bin, dataset_version, real_pos, use_ris, scene_env, random_motion, zone_check)
    finally:
        gpu_queue.put(gpu)


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    # ── Modalità worker ───────────────────────────────────────────────────
    if '--worker' in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument('--worker',          required=True)
        p.add_argument('rx_idx',            type=int, nargs='?', default=0)
        p.add_argument('--variant-idx',     type=int, default=None)
        p.add_argument('--real',            action='store_true')
        p.add_argument('--dataset-version', default='v2')
        p.add_argument('--real-pos',        default='grid', choices=['grid', 'out_of_grid', 'v4', 'los'])
        p.add_argument('--no-ris',          action='store_true', default=False)
        p.add_argument('--scene-env',       default=None,
                        help='scena override (es. real_v3); default: real o sim in base a --real')
        p.add_argument('--random-motion',   action='store_true', default=False)
        p.add_argument('--no-zone-check',   action='store_true', default=False)
        args = p.parse_args()
        run_worker(args.worker.upper(), args.rx_idx, args.real, args.variant_idx,
                   args.dataset_version, args.real_pos, use_ris=not args.no_ris,
                   scene_env=args.scene_env, random_motion=args.random_motion,
                   zone_check=not args.no_zone_check)
        return

    # ── Modalità orchestratore ────────────────────────────────────────────
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sim',  action='store_true', help='genera posizioni RX simulate')
    p.add_argument('--real', action='store_true', help='genera la posizione RX reale (fissa)')
    p.add_argument('--activities', default=','.join(ACTIVITY_ORDER),
                    help='sottoinsieme attività, es. WALK,RUN')
    p.add_argument('--rx', default=None,
                    help='sottoinsieme indici RX simulati, es. 0,1,2; default: tutti')
    p.add_argument('--dataset-version', choices=['v2', 'v3'], default='v2',
                    help='v2: 4 RX fissi; v3: griglia 9×4 (36 RX)')
    p.add_argument('--real-pos', default='grid', choices=['grid', 'out_of_grid', 'v4', 'los'],
                    help='grid: rx8 [4,-1.5,1.0] → dataset_real_v3/; out_of_grid: [4,-1.0,1.0] → dataset_real_v3_out_of_grid/; v4: [0.5,0.0,1.0] → dataset_real_v4/; '
                         'con --scene-env materials_metal: out_of_grid → punto NLOS, v4 → punto LOS; '
                         'con --scene-env layout_*: out_of_grid → RX_POS_REAL, l\'unico punto previsto dal pilot A2; '
                         'los: solo con --scene-env unknown_sim/unknown_real/unknown_cluttered/modpos_baseline/modpos_target/cross_validation_room/open_space_room → usa il punto LOS invece di quello NLOS di default')
    p.add_argument('--no-ris', action='store_true',
                    help='disabilita relay RIS: usa solo percorso diretto gNB→RX (→ dataset_*_noris/)')
    p.add_argument('--no-zone-check', action='store_true',
                    help='disabilita la validazione geometrica delle traiettorie. Di default ogni variante viene ricampionata finche il corpo non attraversa arredo o pareti; senza il controllo si riproduce il comportamento storico, in cui nel the rectangular room il 56%% dei campioni aveva il corpo dentro un mobile')
    p.add_argument('--random-motion', action='store_true',
                    help='randomizza i parametri di movimento per campione (cadenza, ampiezza del salto, durata della caduta, oscillazione dello STAND) invece di usare le costanti fisse, e scrive in dataset_*_rndmot/. Senza il flag il comportamento e i dati sono identici a prima')
    p.add_argument('--scene-env', default=None,
                    help='scena Sionna RT override, es. real_v3 (→ rectroom_furnished_v3), '
                         'materials_metal (→ rectroom_metal_room: geometria di real, materiali tutti metallici) o '
                         'open_space_room (→ stanza quadrata 8x7x3.2m con tramezzo a L) o '
                         'layout_base/layout_a/layout_b/layout_c (pilot A2: la scena della griglia '
                         'di training con l\'arredo ridisposto, da usare con --real --real-pos out_of_grid); '
                         'default: real o sim')
    p.add_argument('--gpus', default=None, help='es. 1,2,3 — default: auto-detect GPU libere')
    p.add_argument('--gpu-mem-threshold', type=int, default=8000,
                    help='MiB liberi minimi per GPU utilizzabile (default 8000)')
    p.add_argument('--jobs-per-gpu', type=int, default=3)
    p.add_argument('--skip-idle', action='store_true',
                    help='non rigenerare IDLE, assume già presente su disco')
    p.add_argument('--python-bin', default=DEFAULT_PYTHON_BIN)
    p.add_argument('--out-suffix', default='',
                    help='suffisso aggiuntivo delle directory di output, es. _pred: le acquisizioni '
                         'ridotte della predizione non devono finire sopra i dataset di training')
    p.add_argument('--max-variants', type=int, default=None,
                    help='genera solo le prime K varianti per attivita (default: tutte le 50). '
                         'Serve alla predizione, non al training: S(p) si stima bene con 3-5 varianti '
                         '(rho con l accuratezza 0.719 a k=3 contro 0.720 a k=50). Le prime K sono '
                         'le stesse del dataset completo, perche derivano dallo stesso seed')
    p.add_argument('--frame-ms', type=float, default=None,
                    help='durata fisica del frame in ms (revisione 2, M4): i parametri di movimento '
                         'derivano da velocita x intervallo (WALK 1-1,5 m/s, RUN 2,5-3,5 m/s, salto '
                         '0,5-0,8 s, caduta 0,5-0,8 s). Con 10 ms la fase fra frame resta sotto pi anche '
                         'per la corsa. Default: passo storico, non legato a una velocita (~140 ms)')
    p.add_argument('--n-steps', type=int, default=None,
                    help='frame per finestra (default 40). Con --frame-ms 10 servono 200 frame per una '
                         'finestra di 2 s; il ray tracing costa in proporzione')
    p.add_argument('--rx-antennas', type=int, default=None,
                    help='antenne del ricevitore (default 1). Con 2: array 1x2 a lambda/2, antenna 1 '
                         'nei file *_a1.csv (CSI ratio, M3). I file dell antenna 0 restano identici nel formato')
    p.add_argument('--no-gait', action='store_true',
                    help='epoca 2: spegne l andatura di WALK/RUN (oscillazione verticale del busto a '
                         'cadenza del passo + laterale), che e accesa per default con --frame-ms')
    p.add_argument('--no-limbs', action='store_true',
                    help='epoca 2: senza gambe e braccia aggiunte alla scena (accese per default con --frame-ms)')
    p.add_argument('--allow-standard-names', action='store_true',
                    help='epoca 2: permette --frame-ms/--n-steps/--rx-antennas SENZA --out-suffix, '
                         'cioe scrive i nomi standard dataset_<env>_grid_noris_rndmot nella radice '
                         'dati corrente (dataset/ -> radice versionata). Guardia: si ferma se nella '
                         'destinazione c e gia un motion_params.json con frame_ms/n_steps diversi')
    p.add_argument('--dry-run', action='store_true', help='stampa solo il piano dei job')
    args = p.parse_args()
    global GAIT, LIMBS
    if args.no_gait:
        GAIT = False; os.environ['ACQ_GAIT'] = '0'
    if args.no_limbs:
        LIMBS = False; os.environ['ACQ_LIMBS'] = '0'

    # Revisione 2: come ACQ_OUT_SUFFIX, i tre parametri passano ai worker via ambiente
    global N_STEPS, FRAME_MS, RX_ANTENNAS
    if args.n_steps:
        N_STEPS = args.n_steps; os.environ['ACQ_N_STEPS'] = str(args.n_steps)
    if args.frame_ms:
        FRAME_MS = args.frame_ms; os.environ['ACQ_FRAME_MS'] = str(args.frame_ms)
    if args.rx_antennas:
        RX_ANTENNAS = args.rx_antennas; os.environ['ACQ_RX_ANTENNAS'] = str(args.rx_antennas)
    if FRAME_MS or N_STEPS != 40 or RX_ANTENNAS != 1:
        print(f'Revisione 2: N_STEPS={N_STEPS}  frame={FRAME_MS} ms  antenne RX={RX_ANTENNAS}'
              f'  andatura={bool(GAIT and FRAME_MS)}  arti={bool(LIMBS and FRAME_MS)}'
              + ('' if (args.out_suffix or args.allow_standard_names) else
                 '  [ATTENZIONE: senza --out-suffix i file finirebbero sopra il dataset storico; '
                 'il resume per nome li salterebbe]'))
        if not args.out_suffix and not args.allow_standard_names:
            raise SystemExit('--frame-ms/--n-steps/--rx-antennas richiedono --out-suffix '
                             '(o --allow-standard-names con la radice dati commutata)')

    if not args.sim and not args.real:
        args.sim = True
    if args.scene_env and args.scene_env not in SCENE_PATHS:
        # senza questo controllo un ambiente sconosciuto produceva un piano di
        # job plausibile (griglia the rectangular room di default) e falliva solo nei worker
        raise SystemExit(f"--scene-env {args.scene_env!r} non registrato. Validi: {sorted(SCENE_PATHS)}")
    if args.out_suffix:
        global OUT_SUFFIX
        OUT_SUFFIX = args.out_suffix
        os.environ['ACQ_OUT_SUFFIX'] = args.out_suffix     # ereditato dai worker

    activities = [a.strip().upper() for a in args.activities.split(',') if a.strip()]
    if args.rx is not None:
        rx_indices = [int(r) for r in args.rx.split(',') if r.strip()]
    else:
        if args.sim and args.scene_env in _GRID_ENVS:
            n = len(_GRID_ENVS[args.scene_env][0])
        elif args.dataset_version == 'v3':
            n = len(RX_POSITIONS_SIM_V3)
        else:
            n = len(RX_POSITIONS_SIM)
        rx_indices = list(range(n))

    jobs = build_jobs(activities, rx_indices, args.sim, args.real,
                       max_variants=args.max_variants,
                       regenerate_idle=not args.skip_idle)

    if args.allow_standard_names:
        # Guardia dell'epoca 2: un symlink dataset/ non commutato farebbe scrivere i frame nuovi
        # sopra i dati storici (il resume per nome li salterebbe in silenzio). Si confrontano
        # frame_ms/n_steps/gait dei motion_params.json gia' presenti nelle cartelle di destinazione.
        import json as _json
        seen, bad = set(), []
        for j in jobs:
            out = _expected_output_file(j, args.dataset_version, args.real_pos, not args.no_ris,
                                        args.scene_env, args.random_motion)
            for d in (out.parent, out.parent.parent):
                mp = d / 'motion_params.json'
                if mp in seen or not mp.exists():
                    continue
                seen.add(mp)
                try:
                    m = _json.loads(mp.read_text())
                except Exception:
                    continue
                if (m.get('frame_ms') != FRAME_MS or m.get('n_steps') != N_STEPS
                        or m.get('gait', False) != bool(GAIT and FRAME_MS)
                        or m.get('limbs', False) != bool(LIMBS and FRAME_MS)):
                    bad.append(f'{mp}: frame_ms={m.get("frame_ms")} n_steps={m.get("n_steps")} '
                               f'gait={m.get("gait")}')
        if bad:
            raise SystemExit('--allow-standard-names: la destinazione contiene dati con parametri '
                             'diversi (radice dati non commutata?). Mi fermo:\n  ' + '\n  '.join(bad))

    gpus = ([int(g) for g in args.gpus.split(',')]
            if args.gpus else detect_free_gpus(args.gpu_mem_threshold))

    print(f'GPU selezionate: {gpus}  (jobs-per-gpu={args.jobs_per_gpu}, '
          f'capacità parallela={len(gpus) * args.jobs_per_gpu})')
    print(f'Totale job: {len(jobs)}')
    for j in jobs:
        dep = f'  (dopo {j.depends_on})' if j.depends_on else ''
        print(f'  - {j.name:<26} activity={j.activity:<5} real={j.real}  rx_idx={j.rx_idx}{dep}')

    if args.dry_run:
        return

    log_dir = ACQ_LOG_DIR
    log_dir.mkdir(exist_ok=True)

    gpu_queue = queue.Queue()
    for g in gpus:
        for _ in range(args.jobs_per_gpu):
            gpu_queue.put(g)

    use_ris = not args.no_ris
    t_start = time.time()
    futures = {}
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as executor:
        for job in jobs:
            dep_future = futures.get(job.depends_on) if job.depends_on else None
            futures[job.name] = executor.submit(
                run_job, job, gpu_queue, dep_future, log_dir, args.python_bin,
                args.dataset_version, args.real_pos, use_ris, args.scene_env,
                args.random_motion, not args.no_zone_check)
        results = {name: f.result() for name, f in futures.items()}

    dt_total = time.time() - t_start
    ok  = [n for n, v in results.items() if v]
    bad = [n for n, v in results.items() if not v]
    print(f'\nCompletati: {len(ok)}/{len(results)}  in {dt_total / 60:.1f} min')
    if bad:
        print('Falliti:')
        for n in bad:
            print(f'  - {n}  (log: logs/{n}.log)')
        sys.exit(1)


if __name__ == '__main__':
    main()
