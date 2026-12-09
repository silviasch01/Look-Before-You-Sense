#!/usr/bin/env python3
"""
Fase B — generatore stocastico di stanze per l'ensemble.

Ogni stanza e' una realizzazione di un modello di ambiente con quattro
componenti casuali. Il modello NON e' quello previsto in origine dal §7/B1 del
documento di ricerca (pareti deterministiche + arredo come processo di Matern):
il pilot A2 ha mostrato che la disposizione dell'arredo non sposta
l'accuratezza (scarto di 1 punto su 7 posizioni RX), mentre cambiare stanza
costa 8,6 punti e cambiare i soli materiali 7. La diversita' va quindi messa
dove l'effetto c'e':

  1. GUSCIO  — Lx, Ly, Lz uniformi su intervalli che contengono tutte le stanze
     reali del progetto (the rectangular room 9.1x4.0x3.0, unknown/cross_validation
     15x3x4, open_space_room 8x7x3.2), cosi' che queste cadano DENTRO la
     distribuzione e non ai margini (§7/B5).

  2. TRAMEZZI — processo di linee di Manhattan troncato alla stanza: ogni
     tramezzo e' un segmento perpendicolare a un asse che attraversa una
     cella da parete a parete, con un varco. La cella da dividere e' scelta
     con probabilita' proporzionale all'area e l'asse con probabilita'
     proporzionale al lato attraversato -- che e' la proprieta' del Manhattan
     Poisson line process isotropo: le linee perpendicolari a x colpiscono un
     rettangolo con intensita' proporzionale alla sua estensione in x. Le celle
     restano rettangoli, come nelle partizioni edilizie reali.

  3. MATERIALI — pareti, pavimento, soffitto, tramezzi e arredo da
     distribuzioni categoriche su classi ITU-R P.2040; la frazione di arredo
     metallico rho_metal e' un parametro della stanza.

  4. ANTENNE — TX su una parete perimetrale, RIS su una parete a normale x
     (vincolo del codice di acquisizione), 4 RX come processo binomiale di
     punti nello spazio libero.

L'arredo resta, come processo hard-core di Matern di tipo II su rettangoli con
bias di allineamento alle pareti (§9.2), perche' una stanza vuota non e'
realistica e perche' la sua densita' va loggata (§8.3). Ma e' un fattore
secondario, non la leva.

Ogni stanza e' interamente determinata dal suo seed: si rigenera identica.

Uscite, per ogni stanza indoor_envs/ensemble/ens_NNN/:
    ens_NNN.xml            scena IDLE (senza persona)
    ens_NNN_activity.xml   scena con la persona
    meshes/*.ply           guscio e tramezzi (l'arredo riusa le mesh delle
                           stanze esistenti via to_world, non le copia)
    room_spec.json         parametri della realizzazione (§8.3, livello
                           stanza) + tutto cio' che serve a registrarla in
                           run_acquisition_parallel_v2.py
e la tabella indoor_envs/ensemble/rooms.csv, una riga per stanza.

Uso:
    python generate_ensemble.py                   # le 30 stanze del disegno, ens_000..ens_029
    python generate_ensemble.py --n 1             # solo ens_000 (smoke test)
    python generate_ensemble.py --start 5 --n 3   # ens_005..ens_007
    python generate_ensemble.py --start 35 --n 30 # blocco 2 (v2: angoli mangiati e pilastri), ens_035..ens_064
    python generate_ensemble.py --seed-check      # rigenera ens_000/007/030 in una cartella temporanea e confronta

Versione 2 (13/11/2026, blocchi >= 2, ens_035..): alla famiglia di forme si aggiungono 0-2 ANGOLI MANGIATI
(blocchi pieni a tutta altezza in un angolo, di taglia casuale: coprono piante a L, a T e intermedie; la
regione libera resta un'unione di rettangoli, i tramezzi la suddividono come prima) e 0-3 PILASTRI interni
(box chiusi). Le stanze dei blocchi 0 e 1 si rigenerano byte per byte uguali (stesse estrazioni del rng).
"""

import argparse
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent
ROOMS_DIR = BASE_DIR / 'scenes' / 'generated'      # where the generated rooms live
MESH_LIB = BASE_DIR / 'scenes' / 'meshes'          # shared furniture meshes, referenced by the rooms as ../../meshes/<lib>/meshes/<file>.ply
sys.path.insert(0, str(BASE_DIR / 'twin'))

GENERATOR_VERSION = 'ensemble-1.0'
BASE_SEED = 20261002


def generator_version(block):
    """Blocchi 0 e 1 (ens_000-034): 'ensemble-1.0', involucro rettangolare; dal blocco 2 (ens_035..):
    'ensemble-2.0', con angoli mangiati e pilastri. Le stanze vecchie si rigenerano identiche."""
    return GENERATOR_VERSION if block < 2 else 'ensemble-2.0'


# ── v2 (13/11/2026): famiglia di forme piu' ampia, solo per i blocchi >= 2 ──
FIRST_V2_IDX = 35                  # ens_035 = prima stanza del blocco 2 (il blocco 1 resta ens_030-034)
CORNER_CUT_FRAC = {'x': (0.25, 0.60), 'y': (0.25, 0.60)}   # lato del taglio come frazione di Lx, Ly
CUT_MIN_SIDE = 1.0                 # m: sotto non e' un taglio ma un pilastro
ARM_MIN_WIDTH = 2.0                # m: larghezza minima di ogni braccio residuo
CUT_SHRINK_EVERY = 10              # tentativi: poi il taglio si restringe (0.85^k); dopo CUT_DROP_AFTER cade
CUT_DROP_AFTER = 60
PILLAR_SIDE = (0.30, 0.60)         # m, pilastri quadrati a tutta altezza
PILLAR_WALL_MIN = 0.5              # m dai bordi della cella
PILLAR_CLEARANCE = 0.3             # m dalle antenne
PILLAR_GAP = 0.5                   # m fra pilastri
PILLAR_MATERIAL = 'concrete'
MAX_PILLAR_TRIES = 50
N_PILLARS_CHOICES = (1, 2, 3)
# strati di forma del blocco 2 (conteggi su 30 stanze): 16 su 30 non rettangolari
SHAPE_STRATA_V2 = {'rect': 14, 'cut1': 6, 'cut2': 3, 'pillars': 4, 'cut1+pillars': 3}

# ═══════════════════════════════════════════════════════════════════════════
#  Parametri del modello. Sono loggati in room_spec.json insieme alla
#  realizzazione: §8.3 chiede di loggare anche cio' che si tiene fisso.
# ═══════════════════════════════════════════════════════════════════════════

# unknown_room e cross_validation_room sono larghe 3,0 m e alte 4,0: con la
# prima versione (Ly >= 3,0, Lz <= 4,2, cella di attivita' >= 3,2 m in y)
# cadevano SUL bordo della distribuzione o fuori, contro il requisito B5.
SHELL = {'Lx': (5.0, 17.0), 'Ly': (2.6, 8.5), 'Lz': (2.5, 4.5)}

N_PARTITIONS_P = {0: 0.30, 1: 0.50, 2: 0.20}
MIN_CELL = 2.0                     # m, lato minimo di una cella dopo un taglio
PARTITION_THICKNESS = (0.10, 0.15, 0.20)
DOOR_WIDTH = (0.9, 1.8)
DOOR_END_MARGIN = 0.3              # m, il varco non tocca le estremita' del tramezzo

# La persona si muove nella cella piu' grande, sempre lungo y (e' cosi' che
# make_walk_trajectory e' scritto). Servono spazio per la traversata e per la
# caduta, che sposta il baricentro di PERSON_H/2 in direzione casuale.
ACTIVITY_CELL_MIN = {'x': 3.0, 'y': 2.6}
# Il vincolo rifiuta ~15% delle stanze campionate, preferenzialmente quelle con
# due tramezzi: la distribuzione effettiva del numero di tramezzi e' quindi un
# po' spostata verso il basso rispetto a N_PARTITIONS_P (misurato su 20000
# stanze con la versione precedente: 33/51/16% invece di 30/50/20%). Il conteggio
# dei rifiuti e' loggato per stanza in room_spec.json.

MATERIALS = {
    'wall':      {'concrete': 0.45, 'brick': 0.30, 'plasterboard': 0.25},
    # parquet come 'wood': il floorboard di ITU-R P.2040 e' definito solo fra
    # 50 e 100 GHz, e Sionna rifiuta di caricarlo a 1.97 GHz. Tutte le altre
    # classi qui sono valide alla nostra frequenza (brick 1-10 GHz, marble 1-60,
    # le altre 1-100 o piu' larghe).
    'floor':     {'concrete': 0.40, 'wood': 0.35, 'marble': 0.25},
    'ceiling':   {'ceiling_board': 0.50, 'concrete': 0.30, 'plasterboard': 0.20},
    'partition': {'plasterboard': 0.40, 'brick': 0.20, 'glass': 0.20,
                  'wood': 0.10, 'concrete': 0.10},
}
RHO_METAL = (0.0, 0.6)             # frazione di arredo metallico, per stanza

LAMBDA_FURNITURE = (0.15, 0.80)    # oggetti/m^2, intensita' del processo padre
HARDCORE_RH = (0.20, 0.60)         # m, distanza minima fra ingombri

# Catalogo: mesh esistenti, riusate. dims = ingombro nativo (x, y, z) della
# mesh, p_wall = probabilita' di essere addossato a una parete, mat = materiale
# non metallico.
CATALOGUE = {
    'desk':          ('rectroom_furnished_sim/meshes/scrivania_g1.ply', 0.22, 0.6, 'wood'),
    'chair':         ('open_space_room/meshes/sedia_r1.ply',          0.20, 0.1, 'wood'),
    'bookshelf':     ('open_space_room/meshes/libreria_1.ply',        0.10, 0.9, 'wood'),
    'cabinet':       ('open_space_room/meshes/armadio_arch_1.ply',    0.08, 0.9, 'chipboard'),
    'shelf':         ('cross_validation_room_activity/meshes/scaffale_s1.ply',    0.06, 0.9, 'chipboard'),
    'drawer':        ('cross_validation_room_activity/meshes/cassettiera_mid.ply', 0.05, 0.9, 'chipboard'),
    'table':         ('cross_validation_room_activity/meshes/tavolo_t1.ply',      0.08, 0.2, 'wood'),
    'sofa':          ('open_space_room/meshes/divano.ply',            0.04, 0.7, 'wood'),
    'planter':       ('open_space_room/meshes/fioriera_1.ply',        0.05, 0.5, 'wood'),
    'coffee_table':  ('open_space_room/meshes/tavolino.ply',          0.03, 0.1, 'wood'),
    'meeting_table': ('open_space_room/meshes/tavolo_riunioni.ply',   0.03, 0.2, 'wood'),
    'coat_stand':    ('unknown_room_cluttered_activity/meshes/appendiabiti_1.ply', 0.06, 0.6, 'wood'),
}
WALL_GAP = 0.03                    # m fra mobile e parete: niente facce complanari
DOOR_CLEARANCE = 1.0               # m liberi da arredo davanti e dietro ogni varco

N_RX = 4
RX_Z = 1.0
RX_WALL_MARGIN = 0.5
RX_TX_MIN = 1.5
RX_RX_MIN = 1.0
ANTENNA_FURNITURE_CLEARANCE = 0.3
TX_Z = (1.8, 2.6)
TX_WALL_OFFSET = 0.15
RIS_Z = 1.5

MAX_ROOM_TRIES = 200

# ── Disegno dell'ensemble ──────────────────────────────────────────────────
# Con 30 stanze il campionamento indipendente lascia buchi: la prima versione
# estraeva il numero di tramezzi a caso, e i 30 seed davano 16/11/3 stanze con
# 0/1/2 tramezzi invece delle 9/15/6 attese -- un'estrazione con probabilita'
# 0,6%, ma pur sempre quella che si sarebbe usata, con il fattore che dopo il
# pilot A2 e' la leva principale sotto-rappresentato. Quindi:
#   - numero di tramezzi STRATIFICATO: esattamente le quote di N_PARTITIONS_P,
#     assegnate alle stanze in ordine permutato dal seed;
#   - parametri continui (Lx, Ly, Lz, lambda, r_h, rho_metal) da un LATIN
#     HYPERCUBE: ogni parametro copre tutti i suoi 30 intervalli equiprobabili
#     esattamente una volta, che con 30 punti e' molto meglio del campionamento
#     indipendente.
# Il disegno dipende da DESIGN_SIZE: allargare l'ensemble significa cambiarlo
# e cambiare GENERATOR_VERSION, perche' le stanze gia' generate cambierebbero.
DESIGN_SIZE = 30
_DESIGN_KEYS = [('Lx', SHELL['Lx']), ('Ly', SHELL['Ly']), ('Lz', SHELL['Lz']),
                ('lambda_furniture', LAMBDA_FURNITURE), ('hardcore_rh', HARDCORE_RH),
                ('rho_metal', RHO_METAL)]
_DESIGN_KEYS_V2 = [('cut_fx', CORNER_CUT_FRAC['x']), ('cut_fy', CORNER_CUT_FRAC['y'])]   # blocchi >= 2


def ensemble_design(block=0):
    """Il blocco 0 e' l'ensemble di calibrazione (30 stanze); i blocchi successivi
    sono stanze di VALIDAZIONE fuori dall'ensemble (ens_030.. = blocco 1), con lo
    stesso disegno ma un altro seed: mai viste ne' dal fit di g ne' dai modelli."""
    from scipy.stats import qmc
    seed = BASE_SEED + block
    keys = _DESIGN_KEYS if block < 2 else _DESIGN_KEYS + _DESIGN_KEYS_V2
    u = qmc.LatinHypercube(d=len(keys), seed=seed).random(DESIGN_SIZE)
    # quote esatte col metodo dei resti piu' grandi
    raw = {k: p * DESIGN_SIZE for k, p in N_PARTITIONS_P.items()}
    quota = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - quota[k], reverse=True)[:DESIGN_SIZE - sum(quota.values())]:
        quota[k] += 1
    strata = np.random.default_rng(seed).permutation(
        [k for k, c in sorted(quota.items()) for _ in range(c)])
    rows = [{**{k: float(lo + u[i, j] * (hi - lo)) for j, (k, (lo, hi)) in enumerate(keys)},
             'n_partitions_target': int(strata[i])} for i in range(DESIGN_SIZE)]
    if block >= 2:                                   # v2: strato di forma, permutato da un rng a parte
        assert sum(SHAPE_STRATA_V2.values()) == DESIGN_SIZE
        fam = np.random.default_rng(seed + 1000).permutation(
            [k for k, c in SHAPE_STRATA_V2.items() for _ in range(c)])
        for i, r in enumerate(rows):
            r['shape_family'] = str(fam[i])
    return rows
MAX_FURNITURE_TRIES = 20

PERSON_MESH = 'rectroom_furnished_sim/meshes/person_silhouette.ply'


# ═══════════════════════════════════════════════════════════════════════════
#  Geometria
# ═══════════════════════════════════════════════════════════════════════════

def pick(rng, dist):
    keys = list(dist)
    p = np.array([dist[k] for k in keys], float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def rects_overlap(a, b, gap=0.0):
    """a, b = (x0, x1, y0, y1)."""
    return (a[0] < b[1] + gap and b[0] < a[1] + gap and
            a[2] < b[3] + gap and b[2] < a[3] + gap)


def mesh_bbox(rel):
    import activity_zones as az
    lo, hi = az._ply_bbox(MESH_LIB / rel)
    return lo, hi


# ── v2: angoli mangiati, regione libera, segmenti reali di parete, pilastri ──
CORNERS = ('NE', 'NW', 'SE', 'SW')


def corner_rect(Lx, Ly, corner, cx, cy):
    X0, X1, Y0, Y1 = -Lx / 2, Lx / 2, -Ly / 2, Ly / 2
    x0, x1 = (X1 - cx, X1) if 'E' in corner else (X0, X0 + cx)
    y0, y1 = (Y1 - cy, Y1) if 'N' in corner else (Y0, Y0 + cy)
    return (x0, x1, y0, y1)


def _clip_cut(frac, L):
    """Lato del taglio da una frazione del lato della stanza, in [CUT_MIN_SIDE, L - ARM_MIN_WIDTH]."""
    hi = L - ARM_MIN_WIDTH
    if hi < CUT_MIN_SIDE:
        return None
    return float(min(max(frac * L, CUT_MIN_SIDE), hi))


def corner_blocks(rng, Lx, Ly, n, fx, fy, shrink=1.0):
    """0-2 blocchi pieni agli angoli. Il primo ha le frazioni del disegno (fx, fy) per shrink e angolo
    casuale; il secondo un angolo diverso e frazioni dal rng, con i vincoli: blocchi non a contatto, ogni
    braccio residuo >= ARM_MIN_WIDTH, regione libera connessa. None se il primo taglio non entra; con un
    solo blocco se il secondo non si colloca (il chiamante lo conta)."""
    if n <= 0:
        return []
    cx, cy = _clip_cut(fx * shrink, Lx), _clip_cut(fy * shrink, Ly)
    if cx is None or cy is None:
        return None
    c1 = CORNERS[int(rng.integers(4))]
    blocks = [{'corner': c1, 'cx': cx, 'cy': cy, 'rect': list(corner_rect(Lx, Ly, c1, cx, cy))}]
    if n == 1:
        return blocks
    others = [c for c in CORNERS if c != c1]
    for _ in range(20):
        c2 = others[int(rng.integers(3))]
        cx2 = _clip_cut(float(rng.uniform(*CORNER_CUT_FRAC['x'])) * shrink, Lx)
        cy2 = _clip_cut(float(rng.uniform(*CORNER_CUT_FRAC['y'])) * shrink, Ly)
        if cx2 is None or cy2 is None:
            continue
        same_ns, same_we = c1[0] == c2[0], c1[1] == c2[1]
        gap_x, gap_y = Lx - cx - cx2, Ly - cy - cy2
        if same_ns and gap_x < ARM_MIN_WIDTH:          # stesso lato N o S: fra i due resta il gambo
            continue
        if same_we and gap_y < ARM_MIN_WIDTH:
            continue
        if not same_ns and not same_we and gap_x < ARM_MIN_WIDTH and gap_y < ARM_MIN_WIDTH:
            continue                                   # angoli opposti: serve una fascia libera >= 2 m
        blocks.append({'corner': c2, 'cx': cx2, 'cy': cy2, 'rect': list(corner_rect(Lx, Ly, c2, cx2, cy2))})
        return blocks
    return blocks


def free_rectangles(Lx, Ly, blocks):
    """Decomposizione in rettangoli della regione libera (box meno blocchi) e la sua area. Fra le due
    decomposizioni a ghigliottina (fasce lungo x, colonne lungo y) si tiene quella con il rettangolo
    piu' grande, cosi' la cella di attivita' e' la piu' grande possibile."""
    X0, X1, Y0, Y1 = -Lx / 2, Lx / 2, -Ly / 2, Ly / 2
    if not blocks:
        return [(X0, X1, Y0, Y1)], Lx * Ly
    xs = sorted({X0, X1, *[float(v) for b in blocks for v in b['rect'][:2]]})
    ys = sorted({Y0, Y1, *[float(v) for b in blocks for v in b['rect'][2:]]})

    def free(ix, iy):
        mx, my = (xs[ix] + xs[ix + 1]) / 2, (ys[iy] + ys[iy + 1]) / 2
        return not any(b['rect'][0] < mx < b['rect'][1] and b['rect'][2] < my < b['rect'][3] for b in blocks)

    def merged(as_rows):
        out = []
        outer, inner = (ys, xs) if as_rows else (xs, ys)
        for j in range(len(outer) - 1):
            run = None
            for i in range(len(inner) - 1):
                ok = free(i, j) if as_rows else free(j, i)
                if ok:
                    run = (inner[i], inner[i + 1]) if run is None else (run[0], inner[i + 1])
                if run is not None and (not ok or i == len(inner) - 2):
                    a, b = run
                    out.append((a, b, outer[j], outer[j + 1]) if as_rows else (outer[j], outer[j + 1], a, b))
                    run = None
        return out

    area = lambda rs: [(r[1] - r[0]) * (r[3] - r[2]) for r in rs]
    rows, cols = merged(True), merged(False)
    pick = rows if max(area(rows)) >= max(area(cols)) else cols
    return pick, float(sum(area(pick)))


def wall_segments(Lx, Ly, blocks):
    """Segmenti reali di parete: i lati del box non coperti dai blocchi, piu' le due facce interne di
    ogni blocco. 'inward' e' il verso verso la stanza lungo la normale. Senza blocchi: [S, N, W, E]
    interi, nello stesso ordine di prima (stesse estrazioni del rng per le antenne)."""
    X0, X1, Y0, Y1 = -Lx / 2, Lx / 2, -Ly / 2, Ly / 2
    segs = []
    for side, normal, coord, span, inward in (('S', 'y', Y0, (X0, X1), +1), ('N', 'y', Y1, (X0, X1), -1),
                                              ('W', 'x', X0, (Y0, Y1), +1), ('E', 'x', X1, (Y0, Y1), -1)):
        a, b = span
        for bl in blocks:
            if side not in bl['corner']:
                continue
            r = bl['rect']
            lo, hi = (r[0], r[1]) if normal == 'y' else (r[2], r[3])
            if abs(lo - a) < 1e-9:
                a = hi
            elif abs(hi - b) < 1e-9:
                b = lo
        if b - a > 1e-6:
            segs.append({'side': side, 'normal': normal, 'coord': coord, 'span': (a, b),
                         'inward': inward, 'length': b - a})
    for k, bl in enumerate(blocks):
        x0, x1, y0, y1 = bl['rect']
        c = bl['corner']
        fx = (x0, -1) if 'E' in c else (x1, +1)        # faccia a normale x rivolta alla stanza
        fy = (y0, -1) if 'N' in c else (y1, +1)        # faccia a normale y
        segs.append({'side': f'block{k}', 'normal': 'x', 'coord': fx[0], 'span': (y0, y1),
                     'inward': fx[1], 'length': y1 - y0})
        segs.append({'side': f'block{k}', 'normal': 'y', 'coord': fy[0], 'span': (x0, x1),
                     'inward': fy[1], 'length': x1 - x0})
    return segs


def sample_pillars(rng, cells, parts, antennas, n):
    """n pilastri quadrati (lato U PILLAR_SIDE, altezza Lz) nello spazio libero: a >= PILLAR_WALL_MIN dai
    bordi della cella, fuori da varchi e tramezzi, a >= PILLAR_CLEARANCE dalle antenne, a >= PILLAR_GAP
    fra loro. Sono ostacoli come l'arredo (la cella di attivita' non e' esclusa: e' il campionamento per
    rifiuto delle traiettorie, in validate_room, a dire se la stanza resta percorribile). Quelli non
    collocabili si perdono: il chiamante li conta."""
    areas = np.array([(c[1] - c[0]) * (c[3] - c[2]) for c in cells])
    blocked = [door_clearance_rect(p) for p in parts] + [r for p in parts for r in partition_rects(p)]
    pts = [antennas['tx'], antennas['ris']] + antennas['rx']
    out = []
    for _ in range(n):
        for _try in range(MAX_PILLAR_TRIES):
            s = float(rng.uniform(*PILLAR_SIDE))
            c = cells[int(rng.choice(len(cells), p=areas / areas.sum()))]
            m = PILLAR_WALL_MIN + s / 2
            if c[1] - c[0] <= 2 * m or c[3] - c[2] <= 2 * m:
                continue
            x = float(rng.uniform(c[0] + m, c[1] - m))
            y = float(rng.uniform(c[2] + m, c[3] - m))
            r = (x - s / 2, x + s / 2, y - s / 2, y + s / 2)
            if any(rects_overlap(r, b) for b in blocked):
                continue
            if any(rects_overlap(r, q['rect'], PILLAR_GAP) for q in out):
                continue
            if any(r[0] - PILLAR_CLEARANCE < p[0] < r[1] + PILLAR_CLEARANCE and
                   r[2] - PILLAR_CLEARANCE < p[1] < r[3] + PILLAR_CLEARANCE for p in pts):
                continue
            out.append({'x': x, 'y': y, 'side': s, 'rect': list(r), 'material': PILLAR_MATERIAL})
            break
    return out


def box(x0, x1, y0, y1, z0, z1):
    """Box chiuso (8 vertici, 12 triangoli), come in indoor_envs/lroom/generate_lroom.py: cosi'
    activity_zones.obstacles_from_scene lo vede come ostacolo e per il ray tracing le facce verso la
    stanza sono pareti."""
    v = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
         [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]]
    return v, f


def sample_partitions(rng, cells0, n):
    """Suddivisione ricorsiva di Manhattan con n tramezzi (dal disegno), a partire dai rettangoli
    liberi `cells0` (per il rettangolo: il solo box; v2: la regione libera meno gli angoli mangiati).

    Restituisce (tramezzi, celle). Puo' restituirne meno di n se una cella e'
    troppo piccola per un altro taglio: il chiamante lo rileva e ritenta.
    """
    cells = list(cells0)
    parts = []
    for _ in range(n):
        areas = np.array([(c[1] - c[0]) * (c[3] - c[2]) for c in cells])
        ci = int(rng.choice(len(cells), p=areas / areas.sum()))
        x0, x1, y0, y1 = cells[ci]
        t = float(rng.choice(PARTITION_THICKNESS))
        # asse con probabilita' proporzionale al lato attraversato
        wx, wy = x1 - x0, y1 - y0
        options = []
        if wx >= 2 * MIN_CELL + t:
            options.append(('x', wx))
        if wy >= 2 * MIN_CELL + t:
            options.append(('y', wy))
        if not options:
            continue                                   # cella troppo piccola per un taglio
        w = np.array([o[1] for o in options])
        axis = options[int(rng.choice(len(options), p=w / w.sum()))][0]
        if axis == 'x':                                # parete x = p, attraversa y
            p = float(rng.uniform(x0 + MIN_CELL + t / 2, x1 - MIN_CELL - t / 2))
            span = (y0, y1)
            new = [(x0, p - t / 2, y0, y1), (p + t / 2, x1, y0, y1)]
        else:                                          # parete y = p, attraversa x
            p = float(rng.uniform(y0 + MIN_CELL + t / 2, y1 - MIN_CELL - t / 2))
            span = (x0, x1)
            new = [(x0, x1, y0, p - t / 2), (x0, x1, p + t / 2, y1)]
        dw = float(rng.uniform(*DOOR_WIDTH))
        dw = min(dw, span[1] - span[0] - 2 * DOOR_END_MARGIN - 0.2)
        d0 = float(rng.uniform(span[0] + DOOR_END_MARGIN, span[1] - DOOR_END_MARGIN - dw))
        parts.append({'axis': axis, 'pos': p, 'thickness': t, 'span': list(span),
                      'door': [d0, d0 + dw], 'door_width': dw,
                      'material': pick(rng, MATERIALS['partition'])})
        cells[ci:ci + 1] = new
    return parts, cells


def partition_rects(part):
    """I due segmenti pieni di un tramezzo, come rettangoli in pianta."""
    p, t = part['pos'], part['thickness']
    (s0, s1), (d0, d1) = part['span'], part['door']
    segs = [(s0, d0), (d1, s1)]
    out = []
    for a, b in segs:
        if b - a < 0.05:
            continue
        if part['axis'] == 'x':
            out.append((p - t / 2, p + t / 2, a, b))
        else:
            out.append((a, b, p - t / 2, p + t / 2))
    return out


def door_clearance_rect(part):
    p, t = part['pos'], part['thickness']
    d0, d1 = part['door']
    c = t / 2 + DOOR_CLEARANCE
    if part['axis'] == 'x':
        return (p - c, p + c, d0, d1)
    return (d0, d1, p - c, p + c)


def cell_of(cells, x, y, margin=0.0):
    for i, c in enumerate(cells):
        if c[0] + margin <= x <= c[1] - margin and c[2] + margin <= y <= c[3] - margin:
            return i
    return None


def sample_antennas(rng, Lx, Ly, Lz, cells, segments=None):
    # TX: segmento reale di parete scelto con probabilita' proporzionale alla lunghezza (per il
    # rettangolo: le 4 pareti S, N, W, E, stesse estrazioni di prima; v2: anche le facce dei blocchi,
    # mai un tratto di parete che appartiene a un angolo mangiato)
    segs = segments if segments is not None else wall_segments(Lx, Ly, [])
    cand = [sg for sg in segs if sg['length'] > 1.0]
    w = np.array([sg['length'] for sg in cand])
    seg = cand[int(rng.choice(len(cand), p=w / w.sum()))]
    side = seg['side']
    z = float(rng.uniform(*TX_Z))
    for _ in range(100):
        u = float(rng.uniform(seg['span'][0] + 0.5, seg['span'][1] - 0.5))
        if seg['normal'] == 'y':
            x, y = u, seg['coord'] + seg['inward'] * TX_WALL_OFFSET
        else:
            x, y = seg['coord'] + seg['inward'] * TX_WALL_OFFSET, u
        if cell_of(cells, x, y) is not None:           # non dentro un tramezzo
            tx = [x, y, z]
            break
    else:
        return None

    # RIS: su una parete perimetrale a normale x (W o E), vincolo del codice di acquisizione
    we = {sg['side']: sg for sg in segs if sg['side'] in ('W', 'E')}
    if len(we) < 2:
        return None
    for _ in range(100):
        side_r = 'W' if rng.uniform() < 0.5 else 'E'
        sg = we[side_r]
        x = sg['coord'] + sg['inward'] * TX_WALL_OFFSET
        y = float(rng.uniform(sg['span'][0] + 0.5, sg['span'][1] - 0.5))
        if cell_of(cells, x, y) is not None and np.hypot(x - tx[0], y - tx[1]) > 1.0:
            ris = [x, y, RIS_Z]
            break
    else:
        return None

    # RX: processo binomiale di punti nello spazio libero, cella ~ area
    areas = np.array([(c[1] - c[0] - 2 * RX_WALL_MARGIN) * (c[3] - c[2] - 2 * RX_WALL_MARGIN)
                      for c in cells]).clip(min=0)
    rx = []
    for _ in range(2000):
        if len(rx) == N_RX:
            break
        c = cells[int(rng.choice(len(cells), p=areas / areas.sum()))]
        x = float(rng.uniform(c[0] + RX_WALL_MARGIN, c[1] - RX_WALL_MARGIN))
        y = float(rng.uniform(c[2] + RX_WALL_MARGIN, c[3] - RX_WALL_MARGIN))
        if np.hypot(x - tx[0], y - tx[1]) < RX_TX_MIN:
            continue
        if any(np.hypot(x - r[0], y - r[1]) < RX_RX_MIN for r in rx):
            continue
        rx.append([x, y, RX_Z])
    if len(rx) < N_RX:
        return None
    return {'tx': tx, 'tx_wall': side, 'ris': ris, 'ris_wall': side_r, 'rx': rx}


def sample_furniture(rng, cells, parts, antennas, lam, r_h, rho_metal, Lx, Ly, area=None, extra_blocked=()):
    """Matern tipo II hard-core su rettangoli, con bias di allineamento alle pareti.

    Processo padre: Poisson di intensita' lam sull'area della stanza. A ogni
    punto si assegnano marche (tipo, orientamento, materiale) e un tempo di
    arrivo uniforme; un punto e' cancellato se il suo ingombro, allargato di
    r_h, interseca quello di un punto con tempo di arrivo minore -- che sia
    stato tenuto o no: e' la definizione del tipo II, che rende il processo
    risultante indipendente dall'ordine di generazione. Poi un diradamento
    geometrico deterministico: fuori dalle celle, sopra un varco, sopra
    un'antenna.
    """
    area = Lx * Ly if area is None else area          # v2: area libera (box meno gli angoli mangiati)
    n_parent = int(rng.poisson(lam * area))
    types = list(CATALOGUE)
    w = np.array([CATALOGUE[t][1] for t in types])
    cand = []
    for _ in range(n_parent):
        typ = types[int(rng.choice(len(types), p=w / w.sum()))]
        rel, _, p_wall, base_mat = CATALOGUE[typ]
        lo, hi = mesh_bbox(rel)
        dx, dy = hi[0] - lo[0], hi[1] - lo[1]
        ci = int(rng.choice(len(cells), p=np.array(
            [(c[1] - c[0]) * (c[3] - c[2]) for c in cells]) / sum(
            (c[1] - c[0]) * (c[3] - c[2]) for c in cells)))
        c = cells[ci]
        if rng.uniform() < p_wall:
            # addossato a una parete della cella, con il lato lungo parallelo
            side = ['W', 'E', 'S', 'N'][int(rng.integers(4))]
            long_, short = max(dx, dy), min(dx, dy)
            if side in 'WE':
                fx, fy = short, long_
                x = (c[0] + WALL_GAP + fx / 2) if side == 'W' else (c[1] - WALL_GAP - fx / 2)
                y = float(rng.uniform(c[2] + fy / 2, c[3] - fy / 2)) if c[3] - c[2] > fy else None
            else:
                fx, fy = long_, short
                y = (c[2] + WALL_GAP + fy / 2) if side == 'S' else (c[3] - WALL_GAP - fy / 2)
                x = float(rng.uniform(c[0] + fx / 2, c[1] - fx / 2)) if c[1] - c[0] > fx else None
            if x is None or y is None:
                continue
            # rotazione che porta l'ingombro nativo (dx, dy) a (fx, fy)
            native_long_x = dx >= dy
            want_long_x = fx >= fy
            theta = 0.0 if native_long_x == want_long_x else 90.0
            theta += 180.0 * int(rng.integers(2))
        else:
            theta = 90.0 * int(rng.integers(4))
            fx, fy = (dx, dy) if theta % 180 == 0 else (dy, dx)
            if c[1] - c[0] <= fx + 2 * WALL_GAP or c[3] - c[2] <= fy + 2 * WALL_GAP:
                continue
            x = float(rng.uniform(c[0] + fx / 2 + WALL_GAP, c[1] - fx / 2 - WALL_GAP))
            y = float(rng.uniform(c[2] + fy / 2 + WALL_GAP, c[3] - fy / 2 - WALL_GAP))
        metal = bool(rng.uniform() < rho_metal)
        cand.append({'type': typ, 'mesh': rel, 'x': x, 'y': y, 'theta': theta,
                     'fx': fx, 'fy': fy, 'h': float(hi[2]),
                     'material': 'metal' if metal else base_mat,
                     'native_center': [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2],
                     't_arrival': float(rng.uniform()), 'cell': ci,
                     'rect': (x - fx / 2, x + fx / 2, y - fy / 2, y + fy / 2)})

    # tipo II: cancellato se in conflitto con un punto arrivato prima
    kept = []
    for a in cand:
        if any(b['t_arrival'] < a['t_arrival'] and rects_overlap(a['rect'], b['rect'], r_h)
               for b in cand if b is not a):
            continue
        kept.append(a)

    # diradamento geometrico
    blocked = [door_clearance_rect(p) for p in parts]
    for pr in parts:
        blocked += partition_rects(pr)
    blocked += [tuple(b) for b in extra_blocked]       # v2: blocchi d'angolo e pilastri
    pts = [antennas['tx'], antennas['ris']] + antennas['rx']
    out = []
    for a in kept:
        r = a['rect']
        if any(rects_overlap(r, b) for b in blocked):
            continue
        if any(r[0] - ANTENNA_FURNITURE_CLEARANCE < p[0] < r[1] + ANTENNA_FURNITURE_CLEARANCE and
               r[2] - ANTENNA_FURNITURE_CLEARANCE < p[1] < r[3] + ANTENNA_FURNITURE_CLEARANCE
               for p in pts):
            continue
        out.append(a)
    return out, n_parent, len(kept)


def activity_zones_for(cell):
    """Zone di proposta per build_variants, dalla cella dell'attivita'.

    Sono solo la distribuzione di proposta: il campionamento per rifiuto in
    run_acquisition_parallel_v2 valida ogni traiettoria contro gli ostacoli
    veri della scena, arredo compreso.
    """
    x0, x1, y0, y1 = cell
    ym = (y0 + y1) / 2
    return {
        'x_zones': [[x0 + 0.6, x1 - 0.6]],
        'fall_x_zones': [[x0 + 1.3, x1 - 1.3]],
        'y_range': [y0 + 0.5, y1 - 0.5],
        'walk_y_start': [y0 + 0.5, ym - 0.4],
        'walk_y_end': [ym + 0.4, y1 - 0.5],
        'fall_y_range': [y0 + 1.1, y1 - 1.1],
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Scrittura
# ═══════════════════════════════════════════════════════════════════════════

def write_ply(path, verts, faces):
    verts = np.asarray(verts, np.float32)
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(verts)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              f'element face {len(faces)}\n'
              'property list uchar int vertex_indices\nend_header\n').encode('ascii')
    with open(path, 'wb') as f:
        f.write(header)
        f.write(verts.tobytes())
        for tri in faces:
            f.write(struct.pack('<B3i', 3, *[int(v) for v in tri]))


def quad(p0, p1, p2, p3):
    return [p0, p1, p2, p3], [[0, 1, 2], [0, 2, 3]]


def merge(*parts):
    verts, faces = [], []
    for v, f in parts:
        off = len(verts)
        verts += list(v)
        faces += [[a + off, b + off, c + off] for a, b, c in f]
    return verts, faces


def segment_mesh(rect, Lz, caps):
    """Box verticale senza facce orizzontali (complanari a pavimento/soffitto).

    `caps` dice quali testate scrivere: solo quelle sul varco. Le altre stanno
    su una parete o su un altro tramezzo, e sarebbero facce complanari.
    """
    x0, x1, y0, y1 = rect
    pieces = []
    if x1 - x0 < y1 - y0:                              # segmento lungo y (asse 'x')
        pieces.append(quad((x0, y0, 0), (x0, y1, 0), (x0, y1, Lz), (x0, y0, Lz)))
        pieces.append(quad((x1, y0, 0), (x1, y1, 0), (x1, y1, Lz), (x1, y0, Lz)))
        if caps[0]:
            pieces.append(quad((x0, y0, 0), (x1, y0, 0), (x1, y0, Lz), (x0, y0, Lz)))
        if caps[1]:
            pieces.append(quad((x0, y1, 0), (x1, y1, 0), (x1, y1, Lz), (x0, y1, Lz)))
    else:                                              # segmento lungo x (asse 'y')
        pieces.append(quad((x0, y0, 0), (x1, y0, 0), (x1, y0, Lz), (x0, y0, Lz)))
        pieces.append(quad((x0, y1, 0), (x1, y1, 0), (x1, y1, Lz), (x0, y1, Lz)))
        if caps[0]:
            pieces.append(quad((x0, y0, 0), (x0, y1, 0), (x0, y1, Lz), (x0, y0, Lz)))
        if caps[1]:
            pieces.append(quad((x1, y0, 0), (x1, y1, 0), (x1, y1, Lz), (x1, y0, Lz)))
    return merge(*pieces)


BSDF_COLORS = {
    'concrete': '0.60 0.60 0.60', 'brick': '0.65 0.30 0.20', 'plasterboard': '0.90 0.88 0.85',
    'glass': '0.60 0.80 0.90', 'wood': '0.45 0.30 0.15', 'chipboard': '0.70 0.55 0.35',
    'metal': '0.70 0.70 0.70', 'marble': '0.85 0.85 0.80', 'floorboard': '0.55 0.40 0.25',
    'ceiling_board': '0.95 0.95 0.95',
}


def shape_xml(sid, rel_mesh, material, transform=None):
    tr = ''
    if transform:
        tr = '\t\t<transform name="to_world">\n' + ''.join(
            f'\t\t\t{t}\n' for t in transform) + '\t\t</transform>\n'
    return (f'\t<shape type="ply" id="{sid}" name="{sid}">\n'
            f'\t\t<string name="filename" value="{rel_mesh}"/>\n'
            f'\t\t<boolean name="face_normals" value="true"/>\n{tr}'
            f'\t\t<ref id="mat-itu_{material}" name="bsdf"/>\n'
            f'\t</shape>\n')


def write_room(room_dir, rid, spec):
    mesh_dir = room_dir / 'meshes'
    mesh_dir.mkdir(parents=True, exist_ok=True)
    Lx, Ly, Lz = spec['Lx'], spec['Ly'], spec['Lz']
    X0, X1, Y0, Y1 = -Lx / 2, Lx / 2, -Ly / 2, Ly / 2
    blocks = spec.get('corner_blocks') or []
    pillars = spec.get('pillars') or []
    mw, mf, mc = spec['materials']['wall'], spec['materials']['floor'], spec['materials']['ceiling']

    if not blocks:
        shell = {
            'wall_S.ply':  (quad((X0, Y0, 0), (X1, Y0, 0), (X1, Y0, Lz), (X0, Y0, Lz)), mw),
            'wall_N.ply':  (quad((X0, Y1, 0), (X1, Y1, 0), (X1, Y1, Lz), (X0, Y1, Lz)), mw),
            'wall_W.ply':  (quad((X0, Y0, 0), (X0, Y1, 0), (X0, Y1, Lz), (X0, Y0, Lz)), mw),
            'wall_E.ply':  (quad((X1, Y0, 0), (X1, Y1, 0), (X1, Y1, Lz), (X1, Y0, Lz)), mw),
            'floor.ply':   (quad((X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0)), mf),
            'ceiling.ply': (quad((X0, Y0, Lz), (X1, Y0, Lz), (X1, Y1, Lz), (X0, Y1, Lz)), mc),
        }
    else:
        # v2: pareti solo sui tratti reali, pavimento/soffitto = unione dei rettangoli liberi, blocchi
        # d'angolo come box chiusi (le loro facce verso la stanza sono le pareti interne, come nella L)
        shell = {}
        for sg in wall_segments(Lx, Ly, blocks):
            if sg['side'] not in ('S', 'N', 'W', 'E'):
                continue
            a, b, c = sg['span'][0], sg['span'][1], sg['coord']
            q = (quad((a, c, 0), (b, c, 0), (b, c, Lz), (a, c, Lz)) if sg['normal'] == 'y'
                 else quad((c, a, 0), (c, b, 0), (c, b, Lz), (c, a, Lz)))
            shell[f'wall_{sg["side"]}.ply'] = (q, mw)
        free = [tuple(r) for r in spec['free_rects']]
        shell['floor.ply'] = (merge(*[quad((r[0], r[2], 0), (r[1], r[2], 0), (r[1], r[3], 0), (r[0], r[3], 0))
                                      for r in free]), mf)
        shell['ceiling.ply'] = (merge(*[quad((r[0], r[2], Lz), (r[1], r[2], Lz), (r[1], r[3], Lz), (r[0], r[3], Lz))
                                        for r in free]), mc)
        for k, bl in enumerate(blocks):
            shell[f'corner_block_{k}.ply'] = (box(*bl['rect'], 0.0, Lz), mw)
    for k, pl in enumerate(pillars):
        shell[f'pillar_{k}.ply'] = (box(*pl['rect'], 0.0, Lz), pl['material'])

    v2 = spec.get('generator_version', GENERATOR_VERSION) != GENERATOR_VERSION
    segs = wall_segments(Lx, Ly, blocks) if v2 else []
    solid = [r for p in spec['partitions'] for r in partition_rects(p)]
    for i, part in enumerate(spec['partitions']):
        d0, d1 = part['door']
        (s0, s1) = part['span']
        for j, rect in enumerate(partition_rects(part)):
            a, b = (rect[2], rect[3]) if part['axis'] == 'x' else (rect[0], rect[1])
            if not v2:
                caps = (abs(a - d1) < 1e-9, abs(b - d0) < 1e-9)   # testate solo sul varco
            else:   # v2: testata chiusa ovunque non ci sia una parete, una faccia di blocco o un tramezzo
                caps = (not _end_closed(part, a, segs, solid, rect), not _end_closed(part, b, segs, solid, rect))
            shell[f'partition_{i}_{j}.ply'] = (segment_mesh(rect, Lz, caps), part['material'])

    shapes = []
    for k, (name, ((v, f), mat)) in enumerate(sorted(shell.items())):
        write_ply(mesh_dir / name, v, f)
        shapes.append(shape_xml(f'shell_{k:02d}', f'meshes/{name}', mat))
    for k, fu in enumerate(spec['furniture']):
        cx, cy = fu['native_center']
        tr = [f'<translate x="{-cx:.6f}" y="{-cy:.6f}" z="0"/>',
              f'<rotate z="1" angle="{fu["theta"]:.1f}"/>',
              f'<translate x="{fu["x"]:.6f}" y="{fu["y"]:.6f}" z="0"/>']
        shapes.append(shape_xml(f'furn_{k:02d}_{fu["type"]}', f'../../meshes/{fu["mesh"]}',
                                fu['material'], tr))

    used = sorted({s for s in [spec['materials']['wall'], spec['materials']['floor'],
                               spec['materials']['ceiling']]
                   + [p['material'] for p in spec['partitions']]
                   + [f['material'] for f in spec['furniture']]
                   + [pl['material'] for pl in pillars]})
    bsdfs = ''.join(
        f'\t<bsdf type="diffuse" id="mat-itu_{m}" name="mat-itu_{m}">\n'
        f'\t\t<rgb value="{BSDF_COLORS[m]}" name="reflectance"/>\n\t</bsdf>\n\n' for m in used)
    human = ('\t<bsdf type="radio-material" id="mat-human" name="mat-human">\n'
             '\t\t<float name="relative_permittivity" value="60.0"/>\n'
             '\t\t<float name="conductivity" value="1.5"/>\n'
             '\t\t<rgb name="color" value="0.8 0.6 0.4"/>\n\t</bsdf>\n\n')
    head = ('<scene version="2.1.0">\n\n'
            f'<!-- {rid}: generato da generate_ensemble.py ({spec.get("generator_version", GENERATOR_VERSION)}), '
            f'seed {spec["seed"]}. NON modificare a mano: si rigenera dal seed. -->\n\n'
            '\t<integrator type="path" id="elm__0" name="elm__0">\n'
            '\t\t<integer name="max_depth" value="-1"/>\n'
            '\t</integrator>\n\n<!-- Materials -->\n\n' + bsdfs + human + '<!-- Shapes -->\n\n')
    person = shape_xml('person', f'../../meshes/{PERSON_MESH}', 'human').replace(
        'mat-itu_human', 'mat-human')
    (room_dir / f'{rid}.xml').write_text(head + ''.join(shapes) + '\n</scene>\n')
    (room_dir / f'{rid}_activity.xml').write_text(
        head + ''.join(shapes) + '<!-- Shape — person (posizione impostata a runtime) -->\n'
        + person + '\n</scene>\n')


# ═══════════════════════════════════════════════════════════════════════════
#  Una stanza
# ═══════════════════════════════════════════════════════════════════════════

def _end_closed(part, e, segs, solid, rect):
    """v2: la testata del segmento di tramezzo `rect` all'estremita' e (lungo lo span) poggia su una
    parete reale, su una faccia di blocco o su un altro tramezzo?"""
    p = part['pos']
    nrm = 'y' if part['axis'] == 'x' else 'x'
    for sg in segs:
        if sg['normal'] == nrm and abs(sg['coord'] - e) < 1e-6 and sg['span'][0] - 1e-6 <= p <= sg['span'][1] + 1e-6:
            return True
    x, y = (p, e) if part['axis'] == 'x' else (e, p)
    for r in solid:
        if r == rect:
            continue
        if r[0] - 1e-6 <= x <= r[1] + 1e-6 and r[2] - 1e-6 <= y <= r[3] + 1e-6:
            return True
    return False


def material_fractions(spec):
    """Frazione di superficie per classe di materiale (§8.3). v2: perimetro reale e area libera."""
    Lx, Ly, Lz = spec['Lx'], spec['Ly'], spec['Lz']
    area = {}

    def add(m, a):
        area[m] = area.get(m, 0.0) + a
    per = spec.get('perimeter') or 2 * (Lx + Ly)
    floor = spec.get('free_area') or Lx * Ly
    add(spec['materials']['wall'], per * Lz)
    add(spec['materials']['floor'], floor)
    add(spec['materials']['ceiling'], floor)
    for pl in spec.get('pillars') or []:
        add(pl['material'], 4 * pl['side'] * Lz)
    for p in spec['partitions']:
        add(p['material'], 2 * (p['span'][1] - p['span'][0] - p['door_width']) * Lz)
    for f in spec['furniture']:
        add(f['material'], 2 * f['fx'] * f['fy'] + 2 * (f['fx'] + f['fy']) * f['h'])
    tot = sum(area.values())
    return {k: round(v / tot, 4) for k, v in sorted(area.items())}


def _realized(blocks, pillars):
    """Famiglia di forma REALIZZATA ('rect', 'cut1', 'cut2', 'pillars', 'cut1+pillars', ...): puo' differire
    dallo strato del disegno quando il taglio non entra (stanze strette) o i pilastri non si collocano."""
    parts = ([f'cut{len(blocks)}'] if blocks else []) + (['pillars'] if pillars else [])
    return '+'.join(parts) or 'rect'


def generate_one(idx, out_root, validate=True):
    import run_acquisition_parallel_v2 as acq
    rid = f'ens_{idx:03d}'
    seed = BASE_SEED + idx
    root_rng = np.random.default_rng(seed)
    room_dir = out_root / rid
    rejections = {'cella_attivita': 0, 'antenne': 0, 'arredo': 0}

    if idx < FIRST_V2_IDX:
        block, row = idx // DESIGN_SIZE, idx % DESIGN_SIZE
    else:                                              # v2: blocco 2 = ens_035..064 (riga idx - 35)
        block, row = 2 + (idx - FIRST_V2_IDX) // DESIGN_SIZE, (idx - FIRST_V2_IDX) % DESIGN_SIZE
    v2 = block >= 2
    d = ensemble_design(block)[row]
    Lx, Ly, Lz = d['Lx'], d['Ly'], d['Lz']
    lam, r_h, rho_metal = d['lambda_furniture'], d['hardcore_rh'], d['rho_metal']
    n_target = d['n_partitions_target']
    n_eff = n_target
    rejections['tramezzi_ridotti'] = 0
    family = d.get('shape_family', 'rect')
    n_cuts = {'cut1': 1, 'cut2': 2, 'cut1+pillars': 1}.get(family, 0)
    want_pillars = 'pillars' in family
    if v2:
        rejections.update({'tagli': 0, 'tagli_ridotti': 0, 'pilastri_ridotti': 0})

    for room_try in range(MAX_ROOM_TRIES):
        rng = root_rng.spawn(1)[0]
        # dopo molti fallimenti con n tramezzi la stanza del disegno e' troppo
        # piccola per ospitarli con una cella di attivita' valida: se ne usa
        # uno in meno, e lo si logga (n_partitions_target contro realizzato)
        if room_try > 0 and room_try % 50 == 0 and n_eff > 0:
            n_eff -= 1
            rejections['tramezzi_ridotti'] += 1
        # v2: angoli mangiati (dal disegno; dopo molti tentativi il taglio si restringe, poi cade)
        blocks = []
        if n_cuts:
            n_cuts_eff = n_cuts if room_try < CUT_DROP_AFTER else 0
            shrink = 0.85 ** (room_try // CUT_SHRINK_EVERY)
            blocks = corner_blocks(rng, Lx, Ly, n_cuts_eff, d['cut_fx'], d['cut_fy'], shrink)
            if blocks is None:
                rejections['tagli'] += 1
                continue
            if len(blocks) < n_cuts:
                rejections['tagli_ridotti'] += 1
        cells0, free_area = free_rectangles(Lx, Ly, blocks)
        segs = wall_segments(Lx, Ly, blocks)
        parts, cells = sample_partitions(rng, cells0, n_eff)
        if len(parts) < n_eff:
            rejections['cella_attivita'] += 1
            continue
        areas = [(c[1] - c[0]) * (c[3] - c[2]) for c in cells]
        act = int(np.argmax(areas))
        ac = cells[act]
        if ac[1] - ac[0] < ACTIVITY_CELL_MIN['x'] or ac[3] - ac[2] < ACTIVITY_CELL_MIN['y']:
            rejections['cella_attivita'] += 1
            continue
        ant = sample_antennas(rng, Lx, Ly, Lz, cells, segs if blocks else None)
        if ant is None:
            rejections['antenne'] += 1
            continue
        pillars = []
        if want_pillars:
            n_p = int(N_PILLARS_CHOICES[int(rng.integers(len(N_PILLARS_CHOICES)))])
            pillars = sample_pillars(rng, cells, parts, ant, n_p)
            rejections['pilastri_ridotti'] += n_p - len(pillars)
        materials = {k: pick(rng, MATERIALS[k]) for k in ('wall', 'floor', 'ceiling')}
        zones = activity_zones_for(ac)
        extra = [b['rect'] for b in blocks] + [pl['rect'] for pl in pillars]

        for furn_try in range(MAX_FURNITURE_TRIES):
            frng = rng.spawn(1)[0]
            furniture, n_parent, n_after_hc = sample_furniture(
                frng, cells, parts, ant, lam, r_h, rho_metal, Lx, Ly, area=free_area, extra_blocked=extra)
            spec = {
                'room_id': rid, 'seed': seed, 'room_try': room_try, 'furniture_try': furn_try,
                'design': d, 'design_block': block, 'n_partitions_target': n_target,
                'generator_version': generator_version(block),
                'Lx': Lx, 'Ly': Ly, 'Lz': Lz,
                'shape_type': f'{_realized(blocks, pillars)}+{len(parts)}part',
                'aspect_ratio': max(Lx, Ly) / min(Lx, Ly),
                **({'design_row': row, 'shape_family': family, 'shape_realized': _realized(blocks, pillars),
                    'corner_blocks': blocks, 'pillars': pillars,
                    'free_rects': [list(c) for c in cells0], 'free_area': free_area,
                    'free_area_frac': free_area / (Lx * Ly),
                    'cut_frac': [[b['cx'] / Lx, b['cy'] / Ly] for b in blocks],
                    'perimeter': float(sum(sg['length'] for sg in segs))} if v2 else {}),
                'partitions': parts, 'cells': [list(c) for c in cells], 'activity_cell': list(ac),
                'materials': materials,
                'lambda_furniture': lam, 'hardcore_rh': r_h, 'rho_metal': rho_metal,
                'n_furniture_parent': n_parent, 'n_furniture_after_hardcore': n_after_hc,
                'n_furniture': len(furniture),
                'furniture': [{k: v for k, v in f.items() if k not in ('rect', 't_arrival')}
                              for f in furniture],
                **ant, 'zones': zones,
                'scene': {'default': f'scenes/generated/{rid}/{rid}_activity.xml',
                          'IDLE': f'scenes/generated/{rid}/{rid}.xml'},
            }
            write_room(room_dir, rid, spec)
            if not validate:
                break
            ok, report = validate_room(room_dir, rid, spec, acq)
            if ok:
                spec['validation'] = report
                break
            rejections['arredo'] += 1
        else:
            continue
        break
    else:
        raise RuntimeError(f'{rid}: nessuna realizzazione valida in {MAX_ROOM_TRIES} tentativi')

    fd = np.array([max(f['fx'], f['fy']) for f in spec['furniture']]) if spec['furniture'] else np.zeros(1)
    spec.update({
        'rejections': rejections,
        'furniture_dim_mean': float(fd.mean()), 'furniture_dim_std': float(fd.std()),
        'furniture_density_realized': spec['n_furniture'] / spec.get('free_area', spec['Lx'] * spec['Ly']),
        'material_fractions': material_fractions(spec),
        'tx_orient': None, 'tx_pattern': 'dipole', 'tx_polarization': 'V',
        'rx_pattern': 'dipole',
        'f_c': acq.FREQ, 'N_SC': acq.N_SC, 'subcarrier_spacing': 15e3,
        'BW': acq.N_SC * 15e3, 'ref_signal': 'CSI-RS (106 pilot su 1272 SC)',
        'SNR_nominal_dB': acq.SNR_DB,
        'rt_max_depth': acq.MAX_DEPTH_GNB, 'rt_specular': True, 'rt_diffuse': True,
        'rt_refraction': True, 'rt_diffraction': False,
        'n_steps': acq.N_STEPS, 'n_samples_per_activity': acq.N_SAMPLES,
        'sionna_version': _sionna_version(),
    })
    (room_dir / 'room_spec.json').write_text(json.dumps(spec, indent=1))
    return spec


def _sionna_version():
    try:
        from importlib.metadata import version
        return version('sionna')
    except Exception:
        return None


def validate_room(room_dir, rid, spec, acq):
    """Controlli indipendenti dalla costruzione, sulla scena SCRITTA.

    Rilegge la geometria dall'XML con activity_zones.obstacles_from_scene --
    che applica le to_world -- invece di fidarsi delle strutture con cui la
    scena e' stata costruita: e' quello che vede il campionamento per rifiuto.
    """
    import activity_zones as az
    xml = room_dir / f'{rid}_activity.xml'
    obs, room = az.obstacles_from_scene(xml)
    rep = {}

    # 1. antenne fuori da ogni ostacolo (con un margine)
    pts = {'tx': spec['tx'], 'ris': spec['ris'], **{f'rx{i}': r for i, r in enumerate(spec['rx'])}}
    for k, p in pts.items():
        for o in obs:
            if (o['lo'][0] - 0.05 < p[0] < o['hi'][0] + 0.05 and
                    o['lo'][1] - 0.05 < p[1] < o['hi'][1] + 0.05 and
                    o['lo'][2] < p[2] < o['hi'][2]):
                return False, {'errore': f'{k} dentro {o["name"]}'}

    # 2. arredo senza compenetrazioni (oltre 1 cm)
    furn = [o for o in obs if not o['name'].startswith('partition')]
    for i in range(len(furn)):
        for j in range(i + 1, len(furn)):
            a, b = furn[i], furn[j]
            if (min(a['hi'][0], b['hi'][0]) - max(a['lo'][0], b['lo'][0]) > 0.01 and
                    min(a['hi'][1], b['hi'][1]) - max(a['lo'][1], b['lo'][1]) > 0.01):
                return False, {'errore': f'{a["name"]} compenetra {b["name"]}'}

    # 3. la persona trova traiettorie libere per ogni attivita', col codice vero
    register_in(acq, spec)
    # 15/11: la scena va letta da room_dir (con --out altrove il percorso fisso indoor_envs/ensemble/<rid>/ e' un'altra
    # stanza, o nessuna); nel room_spec.json i percorsi restano quelli canonici per l'acquisizione
    acq.SCENE_PATHS[rid] = {'default': str(room_dir / f'{rid}_activity.xml'), 'IDLE': str(room_dir / f'{rid}.xml')}
    # 15/11: la cache ha chiavi (modo, rx) e non `rid`: con la chiave sbagliata il secondo tentativo di una stanza
    # veniva validato contro gli ostacoli del primo (cosi' ens_058 e' passata con un pilastro dentro la zona della caduta)
    for k in [k for k in acq._ZONE_CACHE if k == rid or (isinstance(k, tuple) and k and k[0] == rid)]:
        acq._ZONE_CACHE.pop(k, None)
    counts = {'tent': 0}
    orig = acq._variant_is_free

    def counting(activity, variant, mode):
        counts['tent'] += 1
        return orig(activity, variant, mode)
    acq._variant_is_free = counting
    try:
        for act in ('WALK', 'RUN', 'JUMP', 'FALL', 'STAND'):
            counts['tent'] = 0
            try:
                acq.build_variants(act, np.random.default_rng(acq.RNG_SEEDS[act]),
                                   mode=rid, random_motion=True)
            except RuntimeError:
                return False, {'errore': f'{act}: nessuna traiettoria libera'}
            rep[f'accettazione_{act}'] = round(acq.N_SAMPLES / counts['tent'], 3)
    finally:
        acq._variant_is_free = orig
    rep['n_ostacoli'] = len(obs)
    if spec.get('generator_version', GENERATOR_VERSION) != GENERATOR_VERSION:
        rep['n_blocchi'] = len(spec.get('corner_blocks') or [])
        rep['n_pilastri'] = len(spec.get('pillars') or [])
        rep['free_area_frac'] = round(spec.get('free_area_frac', 1.0), 4)
    return True, rep


def register_in(acq, spec):
    """Delega a run_acquisition_parallel_v2: un solo punto di registrazione."""
    acq.register_ensemble_room(spec)


# ═══════════════════════════════════════════════════════════════════════════

ROOM_COLUMNS = [
    'room_id', 'seed', 'generator_version', 'sionna_version', 'Lx', 'Ly', 'Lz',
    'aspect_ratio', 'shape_type', 'n_partitions_target', 'n_partitions', 'partition_materials',
    'door_widths', 'wall_material', 'floor_material', 'ceiling_material',
    'lambda_furniture', 'hardcore_rh', 'rho_metal', 'n_furniture',
    'furniture_density_realized', 'furniture_dim_mean', 'furniture_dim_std',
    'material_fractions', 'tx_pos', 'tx_wall', 'tx_pattern', 'ris_pos', 'rx_pos',
    'activity_cell', 'f_c', 'BW', 'N_SC', 'subcarrier_spacing', 'ref_signal',
    'SNR_nominal_dB', 'rt_max_depth', 'rt_diffraction', 'rejections', 'validation',
    # v2 (vuote o neutre per le stanze dei blocchi 0 e 1)
    'design_block', 'shape_family', 'shape_realized', 'n_corner_cuts', 'corner_cuts', 'cut_area_frac',
    'n_pillars', 'pillars', 'free_area', 'free_area_frac', 'perimeter',
]


def room_row(s):
    return {
        **{k: s.get(k) for k in ROOM_COLUMNS},
        'n_partitions': len(s['partitions']),
        'partition_materials': '|'.join(p['material'] for p in s['partitions']),
        'door_widths': '|'.join(f'{p["door_width"]:.2f}' for p in s['partitions']),
        'wall_material': s['materials']['wall'], 'floor_material': s['materials']['floor'],
        'ceiling_material': s['materials']['ceiling'],
        'material_fractions': json.dumps(s['material_fractions']),
        'tx_pos': json.dumps([round(v, 3) for v in s['tx']]),
        'ris_pos': json.dumps([round(v, 3) for v in s['ris']]),
        'rx_pos': json.dumps([[round(v, 3) for v in r] for r in s['rx']]),
        'activity_cell': json.dumps([round(v, 3) for v in s['activity_cell']]),
        'rejections': json.dumps(s['rejections']),
        'validation': json.dumps(s.get('validation', {})),
        'shape_family': s.get('shape_family', 'rect'),
        'shape_realized': s.get('shape_realized', 'rect'),
        'n_corner_cuts': len(s.get('corner_blocks') or []),
        'corner_cuts': json.dumps([{'corner': b['corner'], 'cx': round(b['cx'], 3), 'cy': round(b['cy'], 3)}
                                   for b in s.get('corner_blocks') or []]),
        'cut_area_frac': round(1.0 - s.get('free_area_frac', 1.0), 4),
        'n_pillars': len(s.get('pillars') or []),
        'pillars': json.dumps([{'x': round(p['x'], 3), 'y': round(p['y'], 3), 'side': round(p['side'], 3)}
                               for p in s.get('pillars') or []]),
        'free_area': round(s.get('free_area', s['Lx'] * s['Ly']), 4),
        'free_area_frac': round(s.get('free_area_frac', 1.0), 4),
        'perimeter': round(s.get('perimeter', 2 * (s['Lx'] + s['Ly'])), 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=30, help='quante stanze')
    ap.add_argument('--start', type=int, default=0, help='indice della prima stanza')
    ap.add_argument('--no-validate', action='store_true',
                    help='salta la validazione (solo per debug: le stanze possono essere invalide)')
    ap.add_argument('--out', default=str(ROOMS_DIR), help='output folder (default: scenes/generated); generator/rooms.csv is rewritten only for the default')
    ap.add_argument('--seed-check', action='store_true',
                    help='rigenera ens_000, ens_007, ens_030 a secco in una cartella temporanea e confronta con le esistenti')
    args = ap.parse_args()
    out_root = Path(args.out).resolve()

    if args.seed_check:
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix='ens_seedcheck_'))
        ok = True
        for idx in (0, 7, 30):
            s = generate_one(idx, tmp, validate=False)
            rid = s['room_id']
            for ext in ('.xml', '_activity.xml'):
                a = (ROOMS_DIR / rid / f'{rid}{ext}').read_text(); b = (tmp / rid / f'{rid}{ext}').read_text()
                same = a == b
                ok &= same
                print(f'  {rid}{ext}: {"identico" if same else "DIVERSO"}')
            old = json.loads((ROOMS_DIR / rid / 'room_spec.json').read_text())
            new = json.loads((tmp / rid / 'room_spec.json').read_text())
            skip = {'validation', 'sionna_version', 'room_try', 'furniture_try', 'rejections'}
            diff = [k for k in old if k not in skip and old[k] != new.get(k)]
            diff += [k for k in new if k not in old and k not in skip and k != 'design_block']   # assente nelle spec del blocco 0
            ok &= not diff
            print(f'  {rid} room_spec: {"identico" if not diff else "DIVERSO: " + ", ".join(diff)}')
            for m in sorted((ROOMS_DIR / rid / 'meshes').glob('*.ply')):
                same = m.read_bytes() == (tmp / rid / 'meshes' / m.name).read_bytes()
                ok &= same
                if not same:
                    print(f'  {rid} {m.name}: DIVERSO')
        print('seed-check:', 'OK, le stanze vecchie si rigenerano identiche' if ok else 'FALLITO')
        sys.exit(0 if ok else 1)

    specs = []
    for idx in range(args.start, args.start + args.n):
        s = generate_one(idx, out_root, validate=not args.no_validate)
        v = s.get('validation', {})
        acc = min((val for k, val in v.items() if k.startswith('accettazione')), default=float('nan'))
        print(f'  {s["room_id"]}  {s["Lx"]:5.2f} x {s["Ly"]:4.2f} x {s["Lz"]:4.2f}  '
              f'{s["shape_type"]:10s}  arredo {s["n_furniture"]:2d}  '
              f'muri {s["materials"]["wall"]:12s}  metallo {s["rho_metal"]:.2f}  '
              f'accett. min {acc:.2f}  rifiuti {s["rejections"]}')
        specs.append(s)

    if out_root != ROOMS_DIR.resolve():
        print(f'\n-> {len(specs)} stanze in {out_root} (rooms.csv non toccata)'); return
    # rooms.csv: si riscrive da TUTTI i room_spec.json presenti, cosi' una
    # generazione parziale (--start/--n) non perde le righe delle altre stanze
    all_specs = [json.loads(p.read_text()) for p in sorted(ROOMS_DIR.glob('ens_*/room_spec.json'))]
    with open(HERE / 'rooms.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ROOM_COLUMNS)
        w.writeheader()
        for s in all_specs:
            w.writerow(room_row(s))
    print(f'\n-> {len(all_specs)} stanze in {(HERE / "rooms.csv").relative_to(BASE_DIR)}')


if __name__ == '__main__':
    main()
