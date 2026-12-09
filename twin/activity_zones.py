#!/usr/bin/env python3
"""
Zone di attivita' calcolate dalla geometria, invece che a mano.

Finora X_ZONES/FALL_X_ZONES erano costanti scritte a mano stanza per stanza, con
pagine di aritmetica nei commenti. Il metodo ha prodotto errori sistematici: nel
the rectangular room il corpo compenetra l'arredo nel 56% dei campioni della griglia di
training, con punte di 22 cm (una persona dentro una sedia). La causa e' che le
zone tenevano conto delle scrivanie ma non delle sedie, e piu' a fondo che **un
solo insieme di zone serviva due vincoli diversi**:

  - WALK e RUN attraversano tutta la fascia Y a x fisso  -> serve un CORRIDOIO
    libero per l'intera traversata;
  - JUMP, STAND e FALL restano attorno a un punto          -> serve solo che
    QUEL punto sia libero.

Due accortezze che la versione a mano sbagliava:

  - **aloni anisotropi**: person_silhouette.ply e' 0.63 x 0.22 m, quindi il
    semi-ingombro e' 0.315 in x ma solo 0.110 in y. Usare lo stesso alone sui due
    assi porta a concludere che in the rectangular room non esista nessun corridoio valido,
    che e' falso;
  - **FALL trasla il baricentro** fino a PERSON_H/2 in una direzione qualsiasi
    (vedi make_fall_trajectory), quindi il suo alone e' molto piu' grande.

Uso:
    python activity_zones.py                 # calcola e scrive per tutti gli ambienti noti
    python activity_zones.py --env open_space_room --dry-run
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]   # radice del progetto (lo script sta in src/)

# Semi-ingombro reale della silhouette, misurato dal PLY, non una regola empirica.
PERSON_HALF_X = 0.315
PERSON_HALF_Y = 0.110
PERSON_H      = 1.75
STAND_RADIUS  = 0.10      # oscillazione di make_stand_trajectory
SAFETY        = 0.05      # margine di sicurezza oltre l'ingombro

# aloni per attivita'. FALL e' il caso grande: il baricentro trasla di PERSON_H/2.
HALO = {
    'walk':  (PERSON_HALF_X + SAFETY,                 PERSON_HALF_Y + SAFETY),
    'point': (PERSON_HALF_X + STAND_RADIUS + SAFETY,  PERSON_HALF_Y + STAND_RADIUS + SAFETY),
    'fall':  (PERSON_HALF_X + PERSON_H / 2 + SAFETY,  PERSON_HALF_Y + PERSON_H / 2 + SAFETY),
}


def _ply_bbox(path):
    d = open(path, 'rb').read()
    head, body = d.split(b'end_header\n', 1)
    h = head.decode('ascii', 'ignore')
    n = int(re.search(r'element vertex (\d+)', h).group(1))
    vprops = h.split('element vertex')[1].split('element')[0]
    props = re.findall(r'property (\w+) (\w+)', vprops)
    sz = {'float': 4, 'float32': 4, 'double': 8, 'uchar': 1, 'int': 4, 'uint': 4}
    stride = sum(sz[p[0]] for p in props)
    arr = np.frombuffer(body[:n * stride], dtype=np.uint8).reshape(n, stride)
    v = np.frombuffer(np.ascontiguousarray(arr[:, :12]).tobytes(), dtype='<f4').reshape(n, 3)
    return v.min(0).astype(float), v.max(0).astype(float)


def _floats(el, keys, default):
    """Legge x/y/z (o `value="a, b, c"`) da un elemento di trasformazione."""
    m = re.search(r'value="([^"]+)"', el)
    if m:
        vals = [float(v) for v in re.split(r'[,\s]+', m.group(1).strip()) if v]
        if len(vals) == 1:
            vals = vals * len(keys)
        return vals
    out = []
    for k, d in zip(keys, default):
        mk = re.search(rf'\b{k}="([^"]+)"', el)
        out.append(float(mk.group(1)) if mk else d)
    return out


def _to_world(block):
    """Matrice 4x4 della `to_world` di un blocco <shape>, identita' se assente.

    Esiste perche' la versione precedente leggeva solo le coordinate del PLY e
    ignorava la trasformazione dell'XML: per una scena che posiziona l'arredo
    con `to_world` -- i layout del pilot A2 e tutto l'ensemble della Fase B --
    il controllo collisioni vedeva i mobili dove stavano nel file, non dove
    Sionna li mette. Semantica di Mitsuba: gli elementi sono applicati
    nell'ordine in cui compaiono, quindi M = T_n ... T_2 T_1. Un elemento non
    riconosciuto solleva un errore invece di essere ignorato in silenzio.
    """
    m = re.search(r'<transform\s+name="to_world"\s*>(.*?)</transform>', block, re.S)
    M = np.eye(4)
    if not m:
        return M
    for el in re.findall(r'<(\w+)\b([^>]*)/>', m.group(1)):
        tag, attrs = el
        T = np.eye(4)
        if tag == 'translate':
            T[:3, 3] = _floats(attrs, 'xyz', (0.0, 0.0, 0.0))
        elif tag == 'scale':
            T[:3, :3] = np.diag(_floats(attrs, 'xyz', (1.0, 1.0, 1.0)))
        elif tag == 'rotate':
            ax = np.array(_floats(re.sub(r'angle="[^"]*"', '', attrs), 'xyz', (0.0, 0.0, 0.0)))
            ang = np.deg2rad(float(re.search(r'angle="([^"]+)"', attrs).group(1)))
            ax = ax / np.linalg.norm(ax)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            T[:3, :3] = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        elif tag == 'matrix':
            T = np.array(_floats(attrs, ['value'], [0.0]), dtype=float).reshape(4, 4)
        else:
            raise ValueError(f'trasformazione to_world non gestita: <{tag}{attrs}/>')
        M = T @ M
    return M


def _transformed_bbox(lo, hi, M):
    """AABB degli 8 vertici del box trasformati. Esatto per rotazioni multiple di
    90 gradi; per angoli generici e' il box che contiene il box ruotato, quindi
    conservativo -- che per un controllo collisioni e' il verso giusto."""
    if np.allclose(M, np.eye(4)):
        return lo, hi
    c = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0])
                  for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = (M @ c.T).T[:, :3]
    return w.min(0), w.max(0)


def obstacles_from_scene(xml_path):
    """(ostacoli, estensione della stanza) leggendo le mesh referenziate dall'XML.

    Si parte dall'XML e non dalla cartella meshes/ perche' una scena puo'
    referenziare mesh di un'altra cartella (rectroom_metal_room e rectroom_furnished_v3
    lo fanno) e perche' la cartella puo' contenere file non usati. Le
    trasformazioni `to_world` di ogni shape vengono applicate al bounding box.
    """
    xml_path = Path(xml_path)
    src = xml_path.read_text()
    obstacles, shell = [], []
    for block in re.findall(r'<shape\b.*?</shape>', src, re.S):
        mf = re.search(r'filename"\s+value="([^"]+)"', block)
        if not mf:
            continue
        p = (xml_path.parent / mf.group(1)).resolve()
        if not p.exists():
            raise FileNotFoundError(f'{p} (referenziata da {xml_path.name})')
        name = p.name
        if name.startswith('person'):
            continue                                  # il bersaglio, non un ostacolo
        lo, hi = _transformed_bbox(*_ply_bbox(p), _to_world(block))
        shell.append((lo, hi, name))
    rlo = np.min([s[0] for s in shell], axis=0)
    rhi = np.max([s[1] for s in shell], axis=0)

    for lo, hi, name in shell:
        # Pavimento, soffitto e pareti perimetrali NON sono ostacoli in pianta: il
        # perimetro e' gia' gestito da `room`. Includerli li renderebbe dei muri
        # larghi quanto la stanza e vieterebbero ogni x -- che e' esattamente
        # l'errore in cui si cade se si guarda solo al nome del file.
        flat = [abs(hi[k] - lo[k]) < 1e-6 for k in range(3)]
        if flat[2]:
            continue                                   # piano orizzontale
        boundary = ((flat[0] and (abs(lo[0] - rlo[0]) < 1e-6 or abs(hi[0] - rhi[0]) < 1e-6)) or
                    (flat[1] and (abs(lo[1] - rlo[1]) < 1e-6 or abs(hi[1] - rhi[1]) < 1e-6)))
        if boundary:
            continue                                   # parete perimetrale
        # tutto il resto -- arredo e TRAMEZZI interni -- e' ostacolo
        obstacles.append({'name': name, 'lo': lo.tolist(), 'hi': hi.tolist()})
    return obstacles, (rlo.tolist(), rhi.tolist())


def _blocking(obstacles, y_lo, y_hi, hy, z_person=(0.0, PERSON_H)):
    """Ostacoli che intersecano la fascia Y e il volume verticale del corpo."""
    out = []
    for o in obstacles:
        lo, hi = o['lo'], o['hi']
        if hi[1] < y_lo - hy or lo[1] > y_hi + hy:
            continue
        if hi[2] < z_person[0] or lo[2] > z_person[1]:
            continue
        out.append(o)
    return out


def corridor_zones(obstacles, room, y_range, halo, min_width=0.4):
    """Intervalli di x in cui una traversata completa della fascia Y e' libera.

    E' il vincolo di WALK e RUN, che si muovono a x fisso lungo tutta la fascia.
    """
    hx, hy = halo
    (rlo, rhi) = room
    forb = sorted((o['lo'][0] - hx, o['hi'][0] + hx)
                  for o in _blocking(obstacles, y_range[0], y_range[1], hy))
    merged = []
    for a, b in forb:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    free, cur = [], rlo[0] + hx
    for a, b in merged:
        if a - cur >= min_width:
            free.append((round(cur, 3), round(a, 3)))
        cur = max(cur, b)
    if rhi[0] - hx - cur >= min_width:
        free.append((round(cur, 3), round(rhi[0] - hx, 3)))
    return free


def is_free(x, y, obstacles, halo, room=None):
    """Il punto (x,y), ingombro incluso, e' libero da ostacoli e dentro le pareti?

    E' il vincolo di JUMP, STAND e FALL, che restano attorno a un punto. Usato in
    campionamento per rifiuto: sfrutta tutta l'area libera invece di ritagliarne
    intervalli rettangolari in x, che ne sprecherebbero parecchia.
    """
    hx, hy = halo
    if room is not None:
        (rlo, rhi) = room
        if not (rlo[0] + hx <= x <= rhi[0] - hx and rlo[1] + hy <= y <= rhi[1] - hy):
            return False
    for o in obstacles:
        lo, hi = o['lo'], o['hi']
        if hi[2] < 0.0 or lo[2] > PERSON_H:
            continue
        if lo[0] - hx < x < hi[0] + hx and lo[1] - hy < y < hi[1] + hy:
            return False
    return True


def trajectory_is_free(xs, ys, obstacles, room, margin=SAFETY):
    """La traiettoria effettiva non attraversa ostacoli e resta dentro le pareti.

    E' il criterio giusto, e sostituisce sia i corridoi sia il controllo puntuale:
    `corridor_zones` e' conservativo perche' pretende che la x sia libera per
    TUTTA la fascia Y possibile, mentre ogni variante percorre solo il proprio
    [y_start, y_end]; e il controllo puntuale con l'alone grande di FALL e'
    inutilmente severo, visto che la traiettoria di caduta contiene gia' la
    traslazione del baricentro. Qui si guarda dove il corpo passa davvero.
    """
    hx, hy = PERSON_HALF_X + margin, PERSON_HALF_Y + margin
    (rlo, rhi) = room
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if (xs.min() - hx < rlo[0] or xs.max() + hx > rhi[0] or
            ys.min() - hy < rlo[1] or ys.max() + hy > rhi[1]):
        return False
    for o in obstacles:
        lo, hi = o['lo'], o['hi']
        if hi[2] < 0.0 or lo[2] > PERSON_H:
            continue
        if np.any((xs + hx > lo[0]) & (xs - hx < hi[0]) &
                  (ys + hy > lo[1]) & (ys - hy < hi[1])):
            return False
    return True


def compute(xml_path, y_range, fall_y_range):
    """Il record completo per una scena, pronto da serializzare."""
    obstacles, room = obstacles_from_scene(xml_path)
    return {
        'scene': str(Path(xml_path).relative_to(BASE_DIR)),
        'room': room,
        'y_range': list(y_range),
        'fall_y_range': list(fall_y_range),
        'halo': {k: list(v) for k, v in HALO.items()},
        'corridor_zones': corridor_zones(obstacles, room, y_range, HALO['walk']),
        'obstacles': obstacles,
    }


# Ambienti per cui vale la pena precalcolare: quelli riusati nel lavoro futuro.
KNOWN_ENVS = {
    'rectroom_furnished_sim':   ('scenes/test/rectroom_furnished_sim/rectroom_furnished_sim.xml',   (-1.8, 1.8), (-1.4, 1.4)),
    'rectroom_furnished_real':  ('scenes/legacy/rectroom_furnished_real/rectroom_furnished_real.xml', (-1.8, 1.8), (-1.4, 1.4)),
    'rectroom_metal_room':      ('scenes/legacy/rectroom_metal_room/rectroom_metal_room_activity.xml',(-1.8, 1.8), (-1.4, 1.4)),
    'open_space_room':        ('scenes/legacy/open_space_room_activity/open_space_room_activity.xml', (-2.0, 2.0), (-1.4, 1.4)),
    'cross_validation_room':  ('scenes/legacy/cross_validation_room_activity/cross_validation_room_activity.xml', (-1.2, 1.2), (-0.4, 0.4)),
    'unknown_room_target':    ('scenes/legacy/unknown_room_target_activity/unknown_room_target_activity.xml', (-1.2, 1.2), (-0.4, 0.4)),
    'unknown_room_cluttered': ('scenes/legacy/unknown_room_cluttered_activity/unknown_room_cluttered_activity.xml', (-1.2, 1.2), (-0.4, 0.4)),
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--env', default=None, help='un solo ambiente invece di tutti')
    p.add_argument('--dry-run', action='store_true', help='stampa senza scrivere')
    args = p.parse_args()

    envs = {args.env: KNOWN_ENVS[args.env]} if args.env else KNOWN_ENVS
    for name, (xml, y_rng, fall_y) in envs.items():
        rec = compute(BASE_DIR / xml, y_rng, fall_y)
        rlo, rhi = rec['room']
        tot = sum(b - a for a, b in rec['corridor_zones'])
        print(f'\n{name}')
        print(f'  stanza  x=[{rlo[0]:.2f},{rhi[0]:.2f}]  y=[{rlo[1]:.2f},{rhi[1]:.2f}]  '
              f'ostacoli {len(rec["obstacles"])}')
        print(f'  corridoi WALK/RUN (fascia Y {y_rng}): {rec["corridor_zones"]}')
        print(f'    larghezza utile {tot:.2f} m')
        if not args.dry_run:
            out = BASE_DIR / Path(xml).parent / 'activity_zones.json'
            out.write_text(json.dumps(rec, indent=1))
            print(f'  -> {out.relative_to(BASE_DIR)}')


if __name__ == '__main__':
    main()
