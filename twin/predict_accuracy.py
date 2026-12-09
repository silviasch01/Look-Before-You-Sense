#!/usr/bin/env python3
"""
Predizione dell'accuratezza HAR in una stanza nuova: una MAPPA, senza addestrare.

Input: la scena della stanza (XML Mitsuba con i materiali) e la posizione del
trasmettitore. Nient'altro: niente CSI misurato, niente etichette, niente
addestramento. Lo strumento:

  1. registra la stanza come ambiente ad hoc (pred_<nome>): stanza e ostacoli
     letti dall'XML, cella in cui la persona si muove = il rettangolo libero
     piu' grande, griglia di candidate RX a passo fisso nello spazio libero;
  2. fa un ray tracing RIDOTTO su tutta la griglia -- 3 traiettorie per
     attivita' invece di 50: S si stima con la stessa precisione (rho con
     l'accuratezza 0.719 contro 0.720), a un decimo del costo;
  3. calcola S(p) per ogni punto della griglia (stessa definizione dello
     stadio A di sp_indicator_analysis: energia dinamica / rumore);
  4. applica la legge acc = g(S) calibrata sull'ensemble (fit_g.py);
  5. disegna la heatmap dell'accuratezza attesa sulla pianta, con il contorno
     della soglia tau e la frazione di stanza coperta.

Con --truth (un results.json con l'accuratezza misurata sulla stessa griglia)
aggiunge la mappa misurata, quella dell'errore, RMSE e rho: e' la verifica.

Uso:
    python predict_accuracy.py --xml indoor_envs/x/x_activity.xml --tx=-1.0,1.89,1.8 --name mia_stanza
    (con coordinate negative serve la forma --tx=..., altrimenti argparse legge -1.0 come opzione)
    python predict_accuracy.py --scene-env open_space_room              # ambiente registrato: la sua griglia
    python predict_accuracy.py --scene-env ens_030 --truth figs/.../results.json   # sulle 4 RX registrate
    python predict_accuracy.py --scene-env ens_030 --dense                             # mappa su tutta la stanza
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from project_paths import dataset_path, ACQ_LOG_DIR

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)
sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository


ACTS = sorted(os.environ.get('ACTS', 'FALL,IDLE,JUMP,RUN,STAND,WALK').split(','))   # epoca 2: 6 classi; ACTS=FALL,IDLE,JUMP,RUN,WALK per i run storici
MOVING = [a for a in ACTS if a != 'IDLE']
ACT_DIR = {'FALL': 'fall_furnished', 'IDLE': 'furnished_idle', 'JUMP': 'jump_furnished',
           'RUN': 'run_furnished', 'STAND': 'stand_furnished', 'WALK': 'walk_furnished'}   # STAND: epoca 2, 6 classi
OUT_SUFFIX = '_pred'
PRED_ROOT = BASE_DIR / 'results' / 'predict'


def sionna_python():
    """L'interprete con cui lanciare il ray tracing.

    L'acquisizione e' un subprocess e i suoi worker importano sionna: se questo
    script e' stato avviato da un terminale senza l'ambiente `sionna` attivo,
    sys.executable non ce l'ha e i 468 worker muoiono tutti con
    ModuleNotFoundError (successo il 14/10). Si verifica prima e si ripiega
    sull'interprete dell'ambiente conda, se esiste.
    """
    import importlib.util
    if importlib.util.find_spec('sionna') is not None:
        return sys.executable
    for cand in (Path.home() / 'miniconda3/envs/kwtl/bin/python',
                 Path.home() / 'anaconda3/envs/kwtl/bin/python'):
        if cand.exists():
            print(f'  AVVISO: sionna non e\' importabile da {sys.executable}; uso {cand}')
            return str(cand)
    raise SystemExit('sionna non e\' importabile e non trovo l\'ambiente conda `sionna`: '
                     'attiva l\'ambiente (conda activate sionna) e rilancia')
GRID_MARGIN_WALL = 0.3
GRID_MARGIN_TX = 1.5
GRID_MARGIN_OBST = 0.15       # da un ostacolo che arriva all'altezza dell'antenna
RX_Z = 1.0


# ═══════════════════════════════════════════════════════════════════════════
#  Registrazione di una stanza ad hoc
# ═══════════════════════════════════════════════════════════════════════════

def scene_pair(xml, pred_dir):
    """Dall'XML dato, le due scene che l'acquisizione vuole: con e senza persona.

    I percorsi delle mesh nell'XML sono relativi alla sua cartella: copiando
    l'XML in pred_dir vanno riscritti, altrimenti Mitsuba non trova i file.
    """
    import activity_zones as az
    xml = Path(xml).resolve()
    src = xml.read_text()

    def retarget(m):
        p = (xml.parent / m.group(2)).resolve()
        return f'{m.group(1)}{os.path.relpath(p, pred_dir)}"'
    src = re.sub(r'(filename"\s+value=")([^"]+)"', retarget, src)

    person_block = re.search(r'\n[^\n]*<!--[^\n]*person[^\n]*-->\n\s*<shape\b.*?</shape>\n|\n\s*<shape\b[^>]*id="person".*?</shape>\n', src, re.S | re.I)
    if person_block:
        idle = src.replace(person_block.group(0), '\n')
        act = src
    else:
        idle = src
        person_mesh = os.path.relpath(BASE_DIR / 'scenes/test/rectroom_furnished_sim/meshes/person_silhouette.ply', pred_dir)
        block = ('\n<!-- Shape — person (posizione impostata a runtime) -->\n'
                 '\t<shape type="ply" id="person" name="person">\n'
                 f'\t\t<string name="filename" value="{person_mesh}"/>\n'
                 '\t\t<boolean name="face_normals" value="true"/>\n'
                 '\t\t<ref id="mat-human" name="bsdf"/>\n\t</shape>\n')
        if 'mat-human' not in src:
            block = ('\t<bsdf type="radio-material" id="mat-human" name="mat-human">\n'
                     '\t\t<float name="relative_permittivity" value="60.0"/>\n'
                     '\t\t<float name="conductivity" value="1.5"/>\n\t</bsdf>\n' + block)
        act = src.replace('</scene>', block + '</scene>')
    name = pred_dir.name
    (pred_dir / f'{name}.xml').write_text(idle)
    (pred_dir / f'{name}_activity.xml').write_text(act)
    obstacles, room = az.obstacles_from_scene(pred_dir / f'{name}_activity.xml')
    return obstacles, room


def largest_free_rectangle(obstacles, room, step=0.25, z_lo=0.0, z_hi=1.75):
    """Il rettangolo libero piu' grande in pianta (istogramma massimale su una
    griglia a passo `step`): la cella in cui la persona si muove."""
    (rlo, rhi) = room
    xs = np.arange(rlo[0], rhi[0], step); ys = np.arange(rlo[1], rhi[1], step)
    free = np.ones((len(ys), len(xs)), bool)
    for o in obstacles:
        if o['hi'][2] < z_lo or o['lo'][2] > z_hi:
            continue
        ix = (xs + step > o['lo'][0]) & (xs < o['hi'][0])
        iy = (ys + step > o['lo'][1]) & (ys < o['hi'][1])
        free[np.ix_(iy, ix)] = False
    best, h = (0, None), np.zeros(len(xs), int)
    for j in range(len(ys)):
        h = np.where(free[j], h + 1, 0)
        stack = []
        for i in range(len(xs) + 1):
            cur = h[i] if i < len(xs) else 0
            start = i
            while stack and stack[-1][1] >= cur:
                s0, hh = stack.pop()
                area = hh * (i - s0)
                if area > best[0]:
                    best = (area, (xs[s0], xs[i - 1] + step, ys[j - hh + 1], ys[j] + step))
                start = s0
            stack.append((start, cur))
    return best[1]


def eligible(x, y, obstacles, room, tx, rx_z):
    """17/11 (d10): il predicato di make_grid, da solo, cosi' i punti di test casuali (sample_positions.py)
    usano lo stesso dominio ammissibile della griglia: dentro i margini dalle pareti, a >= GRID_MARGIN_TX dal TX,
    fuori dall'arredo che arriva all'altezza dell'antenna (+ GRID_MARGIN_OBST)."""
    (rlo, rhi) = room
    if not (rlo[0] + GRID_MARGIN_WALL - 1e-9 <= x <= rhi[0] - GRID_MARGIN_WALL + 1e-9 and
            rlo[1] + GRID_MARGIN_WALL - 1e-9 <= y <= rhi[1] - GRID_MARGIN_WALL + 1e-9):
        return False
    if np.hypot(x - tx[0], y - tx[1]) < GRID_MARGIN_TX:
        return False
    # un'antenna sopra un mobile basso (scrivania 0.8 m, RX a 1.0 m) e'
    # lecita: conta solo l'arredo che arriva all'altezza dell'antenna
    return not any(o['hi'][2] > rx_z - 0.05 and
                   o['lo'][0] - GRID_MARGIN_OBST < x < o['hi'][0] + GRID_MARGIN_OBST and
                   o['lo'][1] - GRID_MARGIN_OBST < y < o['hi'][1] + GRID_MARGIN_OBST for o in obstacles)


def make_grid(obstacles, room, tx, cell, pitch, rx_z):
    """Candidate RX: punti a passo `pitch` nello spazio libero, lontani da pareti,
    arredo e TX. Anche dentro la cella di attivita': una mappa copre tutta la
    stanza; l'acquisizione vieta alla persona solo l'RX del job in corso."""
    (rlo, rhi) = room
    pts = []
    for x in np.arange(rlo[0] + GRID_MARGIN_WALL, rhi[0] - GRID_MARGIN_WALL + 1e-9, pitch):
        for y in np.arange(rlo[1] + GRID_MARGIN_WALL, rhi[1] - GRID_MARGIN_WALL + 1e-9, pitch):
            if eligible(x, y, obstacles, room, tx, rx_z):
                pts.append([round(float(x), 3), round(float(y), 3), rx_z])
    return pts


def register_adhoc(name, xml, tx, pitch, rx_z, rx_override, cell_override):
    import generate_ensemble as ge
    import run_acquisition_parallel_v2 as acq
    rid = f'pred_{name}'
    pred_dir = acq.REGISTERED_DIR / rid
    pred_dir.mkdir(parents=True, exist_ok=True)
    obstacles, room = scene_pair(xml, pred_dir)
    (rlo, rhi) = room
    cell = cell_override or largest_free_rectangle(obstacles, room)
    if cell is not None and cell[1] - cell[0] >= ge.ACTIVITY_CELL_MIN['x'] and cell[3] - cell[2] >= ge.ACTIVITY_CELL_MIN['y']:
        zones = ge.activity_zones_for(cell)
    else:
        # Stanza arredata a corridoi (il the rectangular room): nessun rettangolo vuoto da
        # 3x2.6 m, ma fasce x in cui si attraversa tutta la stanza in y. E'
        # cio' che WALK e RUN richiedono; STAND, JUMP e FALL usano le stesse
        # fasce come proposta e il campionamento per rifiuto dell'acquisizione
        # valida ogni traiettoria contro l'arredo vero (the rectangular room: 33-38% accettate).
        import activity_zones as az
        y_rng = (rlo[1] + 0.5, rhi[1] - 0.5)
        corr = az.corridor_zones(obstacles, room, y_rng, az.HALO['walk'])
        if not corr:
            raise SystemExit('nessun rettangolo libero da 3x2.6 m e nessun corridoio che attraversi la '
                             'stanza in y: indica la cella con --activity-cell x0,x1,y0,y1')
        ym = (y_rng[0] + y_rng[1]) / 2
        zones = {'x_zones': [list(c) for c in corr], 'fall_x_zones': [list(c) for c in corr],
                 'y_range': list(y_rng), 'walk_y_start': [y_rng[0], ym - 0.4],
                 'walk_y_end': [ym + 0.4, y_rng[1]], 'fall_y_range': [y_rng[0] + 0.6, y_rng[1] - 0.6]}
        cell = (min(c[0] for c in corr) - 0.3, max(c[1] for c in corr) + 0.3, y_rng[0], y_rng[1])
        print(f'  cella: corridoi x={[(round(a,2), round(b,2)) for a, b in corr]}, y={tuple(round(v,2) for v in y_rng)}')
    rx = rx_override or make_grid(obstacles, room, tx, cell, pitch, rx_z)
    if len(rx) < 2:
        raise SystemExit(f'solo {len(rx)} candidate RX: riduci --grid-pitch o indica --rx')
    # RIS fittizia su una parete x: l'acquisizione la registra ma con --no-ris non la usa
    ris = [rhi[0] - 0.15, (rlo[1] + rhi[1]) / 2, 1.5]
    spec = {
        'room_id': rid, 'source_xml': str(Path(xml).resolve()),
        'Lx': rhi[0] - rlo[0], 'Ly': rhi[1] - rlo[1], 'Lz': rhi[2] - rlo[2], 'room': [list(rlo), list(rhi)],
        'activity_cell': list(map(float, cell)), 'zones': zones,
        'tx': list(map(float, tx)), 'ris': ris, 'rx': rx, 'grid_pitch': pitch,
        'rx_keepout': 'per_rx',      # la persona evita solo l'RX del job, non tutti i candidati
        'n_obstacles': len(obstacles),
        'scene': {'default': str((pred_dir / f'{rid}_activity.xml').relative_to(BASE_DIR)),
                  'IDLE': str((pred_dir / f'{rid}.xml').relative_to(BASE_DIR))},
    }
    (pred_dir / 'room_spec.json').write_text(json.dumps(spec, indent=1))
    acq.register_ensemble_room(spec)
    return spec, obstacles


def registered_spec(env):
    """Spec minimale per un ambiente gia' registrato (griglia esistente)."""
    import run_acquisition_parallel_v2 as acq
    import activity_zones as az
    if env == 'sim':
        rx = acq.RX_POSITIONS_SIM_V3; tx = acq.TX_POS
    elif env in acq._GRID_ENVS:
        rx = acq._GRID_ENVS[env][0]; tx = acq._UNKNOWN_TX_RIS_RX[env][0] if env in acq._UNKNOWN_TX_RIS_RX else acq.TX_POS
    else:
        raise SystemExit(f'{env}: non e\' un ambiente a griglia registrato ({list(acq._GRID_ENVS)} o sim)')
    xml = BASE_DIR / acq.SCENE_PATHS[env]['default']
    obstacles, room = az.obstacles_from_scene(xml)
    spec_file = acq.scene_dir(env) / 'room_spec.json'
    cell = json.loads(spec_file.read_text())['activity_cell'] if spec_file.exists() else None
    return {'room_id': env, 'room': [list(room[0]), list(room[1])], 'tx': list(tx), 'rx': [list(r) for r in rx],
            'activity_cell': cell, 'Lx': room[1][0] - room[0][0], 'Ly': room[1][1] - room[0][1],
            'Lz': room[1][2] - room[0][2]}, obstacles


# ═══════════════════════════════════════════════════════════════════════════
#  Acquisizione ridotta e S
# ═══════════════════════════════════════════════════════════════════════════

def dataset_dir(env):
    import run_acquisition_parallel_v2 as acq
    if env == 'sim':
        base = acq.DIR_DATASET_V3 + '_noris'
    else:
        base = acq._GRID_ENVS[env][2][ACTS[0]].split('/')[0]
    return dataset_path(f'{base}{acq.MOTION_SUFFIX}{OUT_SUFFIX}')


def acquire(env, n_rx, variants, gpus):
    ds = dataset_dir(env)
    # 11/11: si controllano TUTTI i file attesi del punto, non solo l'ultima variante: dopo un'interruzione
    # (kill della catena) la validation room 1 aveva rx2/run v0 e v2 ma non v1, e il punto passava per completo.
    n_ant = int(os.environ.get('ACQ_RX_ANTENNAS', 1))
    # file troncato (kill a meta' scrittura: l'11/11 walk/rx30/v1_a1 aveva 58 righe su 200) = incompleto.
    # Un CSV completo pesa ~46 byte per sottoportante e frame; soglia a 18.
    min_bytes = int(os.environ.get('ACQ_N_STEPS', 40)) * 1272 * 18
    def _ok(f):
        return f.exists() and f.stat().st_size >= min_bytes
    def _complete(k):
        return all(_ok(ds / ACT_DIR[a] / f'rx{k}' / f'H_activity_v{v}{suf}.csv')
                   for a in ACTS for v in (range(50) if a == 'IDLE' else range(variants))
                   for suf in [''] + [f'_a{j}' for j in range(1, n_ant)])
    missing = [k for k in range(n_rx) if not _complete(k)]
    if missing and len(missing) < n_rx:
        print(f'  punti incompleti da rifare: {missing}')
    if not missing:
        print(f'  acquisizione gia\' presente in {ds.name}/ per tutti i {n_rx} punti')
        return ds
    py = sionna_python()
    # 12/11/2026: stessa fisica del dataset completo. Senza --frame-ms il worker non ha durata del frame e
    # spegne andatura e arti (gait = GAIT and FRAME_MS): le mappe uscivano con S piu' basso di 2-7 dB rispetto
    # allo stadio A (bias -8 della predizione). Default 10 ms / 200 frame / 2 antenne, come run_epoch2.sh.
    frame_ms = os.environ.get('ACQ_FRAME_MS', '10')
    cmd = [py, str(BASE_DIR / 'twin' / 'run_acquisition_parallel_v2.py'), '--sim', '--dataset-version', 'v3',
           '--scene-env', env, '--no-ris', '--random-motion', '--activities', ','.join(ACTS),
           '--max-variants', str(variants), '--out-suffix', OUT_SUFFIX, '--rx', ','.join(map(str, missing)),
           '--frame-ms', frame_ms, '--n-steps', os.environ.get('ACQ_N_STEPS', '200'), '--rx-antennas', str(n_ant),
           '--python-bin', py]
    if gpus:
        cmd += ['--gpus', gpus]
    print(f'  acquisizione ridotta: {len(missing)} punti x ({len(MOVING)}x{variants} + IDLE) job -> {ds.name}/')
    print('  ' + ' '.join(cmd[1:]))
    log = PRED_ROOT / env / 'acquisition.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'w') as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=BASE_DIR)
    # 11/11: l'orchestratore stampa OK quando il worker ha salvato l'antenna 0; l'antenna 1 e' chiusa un secondo
    # dopo. Si aspetta che i file siano tutti presenti e di dimensione stabile prima di leggerli.
    import time
    for _ in range(12):
        if all(_complete(k) for k in missing):
            break
        time.sleep(5)
    time.sleep(5)
    n_ok = sum(1 for k in missing if (ds / ACT_DIR['IDLE'] / f'rx{k}' / 'H_activity_v49.csv').exists())
    if rc != 0 or n_ok < len(missing):
        hint = ''
        first = sorted(ACQ_LOG_DIR.glob('IDLE_sim_rx*.log'), key=lambda f: f.stat().st_mtime)
        if first:
            tail = first[-1].read_text().strip().splitlines()[-1:]
            hint = f'\n  ultimo log worker ({first[-1].name}): {tail[0] if tail else ""}'
        raise SystemExit(f'acquisizione incompleta (rc={rc}, {n_ok}/{len(missing)} punti), vedi {log}{hint}')
    return ds


def _read_csv(path):
    """H_activity CSV, in chiaro o compresso (.csv.gz, come i dataset archiviati)."""
    import gzip, tempfile
    from generate_npz_datasets import _raw_csv_to_array
    path = Path(path)
    if path.exists():
        return _raw_csv_to_array(path)
    gz = path.with_suffix(path.suffix + '.gz')
    if not gz.exists():
        raise FileNotFoundError(f'{path} (ne\' .gz)')
    with gzip.open(gz, 'rt') as fh, tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as tmp:
        tmp.write(fh.read()); name = tmp.name
    try:
        return _raw_csv_to_array(Path(name))
    finally:
        os.unlink(name)


def S_from_csv(ds, k, variants):
    """S_gm di un punto, come lo stadio A: sigma^2 dal residuo dei campioni IDLE,
    ||Hd||^2 = varianza temporale di H_activity, media geometrica sulle attivita'."""
    _raw_csv_to_array = _read_csv
    idle = np.stack([_raw_csv_to_array(ds / ACT_DIR['IDLE'] / f'rx{k}' / f'H_activity_v{v}.csv') for v in range(50)])
    Hi = idle[..., 0] + 1j * idle[..., 1]
    sig2 = float(np.mean(np.abs(Hi - Hi.mean(axis=0, keepdims=True)) ** 2))
    hd2 = {}
    for a in MOVING:
        arr = np.stack([_raw_csv_to_array(ds / ACT_DIR[a] / f'rx{k}' / f'H_activity_v{v}.csv') for v in range(variants)])
        H = arr[..., 0] + 1j * arr[..., 1]
        hd2[a] = float(np.mean(np.abs(H - H.mean(axis=1, keepdims=True)) ** 2))
    S = {a: v / sig2 for a, v in hd2.items()}
    return float(np.exp(np.mean(np.log(list(S.values()))))), sig2, S


def remove_dataset(ds):
    """Cancella una cartella di dataset, che sia reale o un symlink al disco dati.

    shutil.rmtree su un symlink rifiuta di operare, e con ignore_errors=True lo fa
    in silenzio: dal 16/10, quando i dataset sono diventati symlink verso
    /mnt/nvme0n1, le acquisizioni ridotte non venivano piu' cancellate (4 GB a
    stanza densa). Qui si cancella la cartella vera e poi il link.
    """
    import shutil
    ds = dataset_path(ds)
    if ds.is_symlink():
        target = ds.resolve()
        ds.unlink()
        if target.is_dir():
            shutil.rmtree(target)
    elif ds.is_dir():
        shutil.rmtree(ds)


# La legge e' in accuracy_law.py (due forme: 'logS' storica, 'snrb' della revisione).
from accuracy_law import g_eval, g_inv, describe as law_describe, snr_body  # noqa: E402,F401


# ═══════════════════════════════════════════════════════════════════════════
#  La figura
# ═══════════════════════════════════════════════════════════════════════════

def plot_prediction_map(spec, obstacles, grid, tau, out, truth=None, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from scipy.interpolate import griddata

    (rlo, rhi) = spec['room']
    Lx, Ly = rhi[0] - rlo[0], rhi[1] - rlo[1]
    panels = [('Accuratezza HAR attesa', 'acc_pred', 0.2, 1.0, 'viridis'),
              ('SNR del corpo (dB)', 'snrb_db', None, None, 'magma')]
    if truth is not None:
        panels += [('Accuratezza misurata', 'acc_true', 0.2, 1.0, 'viridis'),
                   ('Errore: predetta − misurata (punti)', 'err', -15, 15, 'RdBu_r')]
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.2 * Ly / Lx + 1.6), squeeze=False)
    gx = np.linspace(rlo[0], rhi[0], 160); gy = np.linspace(rlo[1], rhi[1], int(160 * Ly / Lx) + 1)
    GX, GY = np.meshgrid(gx, gy)
    px, py = grid.x.values, grid.y.values
    for ax, (ttl, col, vmin, vmax, cmap) in zip(axes[0], panels):
        vals = grid[col].values * (100 if col in ('acc_pred', 'acc_true', 'err') else 1)
        if col in ('acc_pred', 'acc_true'):
            vmin, vmax = 20, 100
        Z = griddata((px, py), vals, (GX, GY), method='linear') if len(px) >= 4 else np.full(GX.shape, np.nan)
        im = ax.imshow(Z, origin='lower', extent=(rlo[0], rhi[0], rlo[1], rhi[1]), cmap=cmap,
                       vmin=vmin, vmax=vmax, alpha=0.85, aspect='equal')
        for o in obstacles:
            ax.add_patch(Rectangle((o['lo'][0], o['lo'][1]), o['hi'][0] - o['lo'][0], o['hi'][1] - o['lo'][1],
                                   fc='white', ec='k', lw=0.4, alpha=0.9))
        ax.add_patch(Rectangle((rlo[0], rlo[1]), Lx, Ly, fill=False, lw=2.2, ec='k'))
        if spec.get('activity_cell'):
            c = spec['activity_cell']
            ax.add_patch(Rectangle((c[0], c[2]), c[1] - c[0], c[3] - c[2], fill=False, ls='--', lw=1.2, ec='lime'))
        ax.plot(spec['tx'][0], spec['tx'][1], 'r^', ms=10, mec='k')
        if col in ('acc_pred', 'acc_true') and not np.all(np.isnan(Z)):
            ax.contour(GX, GY, Z, levels=[100 * tau], colors='red', linewidths=1.6)
        sc = ax.scatter(px, py, c=vals, cmap=cmap, vmin=vmin, vmax=vmax, s=46, edgecolors='k', linewidths=0.5)
        for xx, yy, v in zip(px, py, vals):
            ax.annotate(f'{v:.0f}', (xx, yy), textcoords='offset points', xytext=(0, 6), fontsize=6, ha='center')
        ax.set_xlim(rlo[0] - 0.2, rhi[0] + 0.2); ax.set_ylim(rlo[1] - 0.2, rhi[1] + 0.2)
        ax.set_title(ttl, fontsize=10); ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cov = float((grid.acc_pred >= tau).mean())
    sup = f'{title}  —  attesa: media {100*grid.acc_pred.mean():.1f}%, min {100*grid.acc_pred.min():.0f}, max {100*grid.acc_pred.max():.0f};  copertura a τ={tau:.2f}: {100*cov:.0f}% dei punti'
    if truth is not None:
        err = grid.acc_pred - grid.acc_true
        from scipy import stats
        sup += f'\nmisurata: media {100*grid.acc_true.mean():.1f}%;  RMSE {100*np.sqrt((err**2).mean()):.1f} punti, ρ = {stats.pearsonr(grid.acc_pred, grid.acc_true)[0]:+.2f}'
    fig.suptitle(sup, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=140); fig.savefig(out.with_suffix('.pdf'))
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--xml', help='scena della stanza (con o senza la persona)')
    src.add_argument('--scene-env', help='ambiente gia\' registrato: usa la sua griglia (sim, open_space_room, ens_NNN)')
    ap.add_argument('--tx', help='x,y,z del trasmettitore (obbligatorio con --xml)')
    ap.add_argument('--name', help='nome della stanza ad hoc (default: dal file XML)')
    ap.add_argument('--grid-pitch', type=float, default=1.0)
    ap.add_argument('--dense', action='store_true',
                    help='con --scene-env: griglia fitta su tutta la stanza (mappa) invece delle RX registrate')
    ap.add_argument('--rx-z', type=float, default=RX_Z)
    ap.add_argument('--rx', help='candidate RX esplicite: "x1,y1;x2,y2;..."')
    ap.add_argument('--activity-cell', help='x0,x1,y0,y1 della cella in cui si muove la persona')
    ap.add_argument('--variants', type=int, default=3, help='traiettorie per attivita\' (3 bastano)')
    ap.add_argument('--tau', type=float, default=0.75, help='soglia di accuratezza per la copertura')
    ap.add_argument('--params', default='results/revision/g_params_g60w_lbf.json')   # 17/11: legge del paper (il default storico non esiste piu')
    ap.add_argument('--linkgain-ref', default=None,
                    help='17/11 (d10): linkgain.csv di riferimento per l\'ancora di snr_link_db (max del path gain), es. la griglia di train; default: max del dataset stesso')
    ap.add_argument('--truth', help='verita\' misurata sulla stessa griglia: results.json del benchmark (per_group) o CSV di ensemble_zeroshot.py')
    ap.add_argument('--gpus', default=None, help='es. 1,2 (default: auto-detect)')
    ap.add_argument('--no-acquire', action='store_true', help='solo registrazione e griglia, senza ray tracing')
    ap.add_argument('--keep-csv', action='store_true', help='non cancellare i CSV dell\'acquisizione ridotta dopo il calcolo di S')
    ap.add_argument('--force', action='store_true', help='rifai il ray tracing anche se map.csv esiste')
    args = ap.parse_args()

    P = json.loads((BASE_DIR / args.params).read_text())
    p = P['fits'][P['default']]
    print(f'legge g: {P["default"]}  {law_describe(p)}  RMSE LORO {100*p["rmse_loro"]:.1f} punti')

    if args.xml:
        if not args.tx:
            raise SystemExit('--tx x,y,z e\' obbligatorio con --xml')
        tx = [float(v) for v in args.tx.split(',')]
        name = args.name or Path(args.xml).stem.replace('_activity', '')
        rx_over = [[float(v) for v in pt.split(',')] + [args.rx_z] for pt in args.rx.split(';')] if args.rx else None
        cell_over = [float(v) for v in args.activity_cell.split(',')] if args.activity_cell else None
        spec, obstacles = register_adhoc(name, args.xml, tx, args.grid_pitch, args.rx_z, rx_over, cell_over)
        env = spec['room_id']
    elif args.dense:
        # Ambiente registrato ma griglia FITTA su tutta la stanza: le 4 RX
        # registrate di una stanza dell'ensemble sono la griglia di training,
        # non una mappa. Si costruisce una stanza ad hoc dalla stessa scena e
        # dallo stesso TX, con la stessa cella di attivita' (traiettorie uguali).
        import run_acquisition_parallel_v2 as acq
        base, _ = registered_spec(args.scene_env)
        xml = BASE_DIR / acq.SCENE_PATHS[args.scene_env]['default']
        spec, obstacles = register_adhoc(f'{args.scene_env}_dense', xml, base['tx'], args.grid_pitch, args.rx_z,
                                         None, base.get('activity_cell'))
        env = spec['room_id']
    else:
        env = args.scene_env
        spec, obstacles = registered_spec(env)
    rx = spec['rx']
    out_dir = PRED_ROOT / env
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'stanza {env}: {spec["Lx"]:.1f} x {spec["Ly"]:.1f} x {spec["Lz"]:.1f} m, {len(obstacles)} ostacoli, '
          f'TX {spec["tx"]}, cella di attivita\' {spec.get("activity_cell")}, {len(rx)} candidate RX')
    v = P['validity']
    for k in ('Lx', 'Ly', 'Lz'):
        if not (v[k][0] - 0.5 <= spec[k] <= v[k][1] + 0.5):
            print(f'  AVVISO: {k}={spec[k]:.1f} m fuori dal dominio di calibrazione [{v[k][0]:.1f}, {v[k][1]:.1f}]')
    if args.no_acquire:
        print('  --no-acquire: mi fermo qui'); return

    # S gia' calcolato in un run precedente: si riusa map.csv e non si rifa' il
    # ray tracing. Serve perche' l'acquisizione ridotta viene CANCELLATA dopo
    # il calcolo (vedi sotto): 60-80 punti x (50 IDLE + 12) CSV da 2.4 MB sono
    # 9-12 GB per stanza di intermedi che servono solo a produrre 39-79 numeri.
    # Il 16/10 cinque mappe dense hanno riempito il disco e ucciso
    # un'acquisizione lunga.
    prev = out_dir / 'map.csv'
    if prev.exists() and not args.force:
        grid = pd.read_csv(prev)
        if len(grid) == len(rx) and 'S' in grid:
            grid = grid[['rx', 'x', 'y', 'S', 'S_db', 'sigma2'] + [c for c in grid.columns if c.startswith('S_') and c not in ('S_db',)]]
            print(f'  S letto da {prev.relative_to(BASE_DIR)} ({len(grid)} punti); --force per rifare il ray tracing')
        else:
            grid = None
    else:
        grid = None
    if grid is None:
        ds = acquire(env, len(rx), args.variants, args.gpus)
        rows = []
        for k, pos in enumerate(rx):
            S, sig2, Sa = S_from_csv(ds, k, args.variants)
            rows.append({'rx': k, 'x': pos[0], 'y': pos[1], 'S': S, 'S_db': 10 * np.log10(S), 'sigma2': sig2,
                         **{f'S_{a}': Sa[a] for a in MOVING}})
        grid = pd.DataFrame(rows)
        grid.to_csv(out_dir / 'map.csv', index=False)          # subito, prima di cancellare
        if not args.keep_csv:
            remove_dataset(ds)
            print(f'  acquisizione ridotta cancellata ({ds.name}/): S e\' in map.csv. --keep-csv per tenerla')
    grid['snrb_db'] = 10 * np.log10(snr_body(grid.S))     # S - 1 corretto (accuracy_law.CORR)
    grid['acc_pred'] = g_eval(grid.S, p)
    grid['acc_lo'] = (grid.acc_pred - p['rmse_loro']).clip(lower=p.get('floor', p['A_chance']))
    grid['acc_hi'] = (grid.acc_pred + p['rmse_loro']).clip(upper=1.0)
    # Link budget per posizione (stadio G di sp_indicator_analysis, se gia' calcolato): SNR del link
    # ancorato al massimo del guadagno di tratta (18 dB al punto migliore), come in link_budget.py --anchor max
    # 11/11: il guadagno di tratta sta sotto il dataset COMPLETO della griglia (stadio G), non sotto
    # l'acquisizione ridotta '<dataset>_pred': senza questa riga le mappe uscivano senza acc_pred_lb.
    lg_file = BASE_DIR / 'results' / 'sp_indicator' / dataset_dir(env).name.removesuffix(OUT_SUFFIX) / 'linkgain.csv'
    if lg_file.exists():
        from accuracy_law import CORR
        lg = pd.read_csv(lg_file).set_index('rx')
        pg = np.array([lg.path_gain_db.get(k, np.nan) for k in grid.rx])
        grid['path_gain_db'] = pg
        anchor = float(pd.read_csv(BASE_DIR / args.linkgain_ref).path_gain_db.max()) if args.linkgain_ref else float(np.nanmax(pg))
        grid['snr_link_db'] = np.minimum(18.0 + pg - anchor, 18.0)     # 17/11: ancora esterna possibile; mai sopra i 18 dB del riferimento
        grid['anchor_db'] = anchor
        snrb_lb = snr_body(grid.S) * 10 ** ((grid.snr_link_db - 18.0) / 10)
        grid['acc_pred_lb'] = g_eval((1 + snrb_lb) / CORR, p)
        grid['acc_lo_lb'] = (grid.acc_pred_lb - p['rmse_loro']).clip(lower=p.get('floor', p['A_chance']))
        grid['acc_hi_lb'] = (grid.acc_pred_lb + p['rmse_loro']).clip(upper=1.0)
        print(f'  link budget da {lg_file.relative_to(BASE_DIR)}: SNR_link {grid.snr_link_db.min():.1f}..{grid.snr_link_db.max():.1f} dB, '
              f'acc_pred_lb media {100*grid.acc_pred_lb.mean():.1f}%')
    vS = v.get('S_gm4') or v['S_gm']
    out_of_dom = ((grid.S < vS[0]) | (grid.S > vS[1])).sum()
    if out_of_dom:
        print(f'  AVVISO: {out_of_dom} punti con S fuori dal dominio di calibrazione [{vS[0]:.2f}, {vS[1]:.2f}]')

    truth = None
    if args.truth:
        if args.truth.endswith('.csv'):
            # tabella per posizione di ensemble_zeroshot.py (room, rx, acc6)
            t = pd.read_csv(BASE_DIR / args.truth)
            t = t[t.room == env].set_index('rx')['acc6'] if 'room' in t else t.set_index('rx')['acc6']
            grid['acc_true'] = [t.get(k, np.nan) for k in grid.rx]
        else:
            j = json.loads((BASE_DIR / args.truth).read_text())
            if 'windows' in j:
                # JSON di src/eval_cm.py (per finestra: rx, true, pred); con suffisso _lb e' la verita'
                # con il rumore del link budget per posizione -> si confronta con acc_pred_lb
                w = pd.DataFrame(j['windows'])
                acc = (w.true == w.pred).groupby(w.rx).mean()
                grid['acc_true'] = [acc.get(k, np.nan) for k in grid.rx]
            else:
                r = j['results']['doppler']['CNN']['zeroshot_real_detail']['per_group']
                grid['acc_true'] = [r[str(k)][0] if str(k) in r else np.nan for k in grid.rx]
        pred_col = 'acc_pred_lb' if ('_lb' in Path(args.truth).name and 'acc_pred_lb' in grid) else 'acc_pred'
        grid['err'] = grid[pred_col] - grid.acc_true
        if pred_col == 'acc_pred_lb':
            print('  verita\' con link budget: errore calcolato contro acc_pred_lb')
        truth = grid.dropna(subset=['acc_true'])
        from scipy import stats
        print(f'\n  VERIFICA su {len(truth)} punti: RMSE {100*np.sqrt((truth.err**2).mean()):.2f} punti, '
              f'MAE {100*truth.err.abs().mean():.2f}, bias {100*truth.err.mean():+.2f}, '
              f'rho = {stats.pearsonr(truth.acc_pred, truth.acc_true)[0]:+.3f}  '
              f'(senza descrittore: {100*truth.acc_true.std():.2f})')

    grid.to_csv(out_dir / 'map.csv', index=False)
    print(f'\n  {"rx":>3s} {"x":>6s} {"y":>6s} {"S":>7s} {"attesa":>7s} {"intervallo":>12s}' + ('  misurata' if truth is not None else ''))
    for _, g in grid.iterrows():
        line = f'  {int(g.rx):3d} {g.x:6.2f} {g.y:6.2f} {g.S:7.2f} {100*g.acc_pred:6.1f}% [{100*g.acc_lo:4.0f},{100*g.acc_hi:4.0f}]'
        if truth is not None and not np.isnan(g.get('acc_true', np.nan)):
            line += f'   {100*g.acc_true:5.1f}%'
        print(line)
    cov = (grid.acc_pred >= args.tau).mean()
    best = grid.nlargest(3, 'acc_pred')
    print(f'\n  attesa: media {100*grid.acc_pred.mean():.1f}%, min {100*grid.acc_pred.min():.1f}, max {100*grid.acc_pred.max():.1f}')
    print(f'  copertura del riconoscimento a tau={args.tau}: {100*cov:.0f}% dei punti  (S minimo per tau: {g_inv(args.tau, p):.2f})')
    print(f'  i 3 punti migliori: ' + ', '.join(f'rx{int(b.rx)} ({b.x:.1f},{b.y:.1f}) {100*b.acc_pred:.0f}%' for _, b in best.iterrows()))
    plot_prediction_map(spec, obstacles, grid, args.tau, out_dir / 'map.png', truth=truth, title=env)
    print(f'-> {(out_dir / "map.csv").relative_to(BASE_DIR)}, map.png, map.pdf')


if __name__ == '__main__':
    main()
