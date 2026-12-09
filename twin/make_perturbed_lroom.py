#!/usr/bin/env python
"""Scene "sbagliate" della stanza L per il test di robustezza del twin (30/11/2026, revisione: problema 2, "validazione solo
nel twin esatto"). Dalla scena registrata della L (indoor_envs/ensemble/pred_lroom_d10train/pred_lroom_d10train_activity.xml,
con la persona) produce tre copie in indoor_envs/lroom_pert/ (mai modifiche in loco; le mesh restano referenziate in
indoor_envs/lroom_activity/meshes/):
  lroom_pert_mat   materiali del guscio sbagliati: pareti e blocco d'angolo brick -> plasterboard, pavimento marble -> wood,
                   soffitto plasterboard -> concrete (solo nomi presenti nella tabella di run_acquisition_parallel_v2._get_material_props)
  lroom_pert_furn  arredo assente: tolti i 9 shape furn_*; guscio e persona invariati
  lroom_pert_bs    scena identica (copia); la BS e' spostata di 0,3 m lungo la parete ovest alla registrazione (--tx -5.85,-1.7,2.5)
Poi registra le sei griglie pred_lroom_pert_<x>_{d10train,d10test} con le stesse posizioni RX della L (results/d10/positions_lroom.json),
la stessa cella e lo stesso TX (salvo pert_bs), via predict_accuracy.register_adhoc (--no-acquire). Salta cio' che esiste.
Uso: CUDA_VISIBLE_DEVICES= python src/make_perturbed_lroom.py [--register]
"""
import argparse, json, re, subprocess, sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / 'scenes/test/pred_lroom_d10train/pred_lroom_d10train_activity.xml'
OUT = BASE / 'scenes/test/lroom_pert'
POS = BASE / 'results/d10/positions_lroom.json'
PY = sys.executable
MAT_MAP = {'shell_00': 'plasterboard', 'shell_01': 'plasterboard', 'shell_02': 'plasterboard', 'shell_03': 'plasterboard',   # pareti brick -> plasterboard
           'shell_04': 'wood',                                                                                                 # pavimento marble -> wood
           'shell_05': 'concrete',                                                                                             # soffitto plasterboard -> concrete
           'shell_06': 'plasterboard'}                                                                                         # blocco d'angolo brick -> plasterboard
TX = [-5.85, -2.0, 2.5]; TX_BS = [-5.85, -1.7, 2.5]; CELL = '-5.5,-2.0,-3.0,-0.2'
BSDF_CONCRETE = '\t<bsdf type="diffuse" id="mat-itu_concrete" name="mat-itu_concrete">\n\t\t<rgb value="0.60 0.60 0.60" name="reflectance"/>\n\t</bsdf>\n\n'


def retarget(xml, out_dir):
    """le mesh sono date relative alla cartella dell'XML di partenza: riscrivile relative a out_dir."""
    import os
    def f(m):
        p = (SRC.parent / m.group(2)).resolve(); return f'{m.group(1)}{os.path.relpath(p, out_dir)}"'
    return re.sub(r'(filename"\s+value=")([^"]+)"', f, xml)


def shapes(xml):
    return [(m.group(0), m.group(1)) for m in re.finditer(r'\t<shape [^>]*id="([^"]+)".*?</shape>\n', xml, re.S)]


def build(kind, header):
    xml = retarget(SRC.read_text(), OUT)
    if kind == 'mat':
        for block, sid in shapes(xml):
            if sid in MAT_MAP:
                new = re.sub(r'<ref id="mat-itu_[a-z_]+" name="bsdf"/>', f'<ref id="mat-itu_{MAT_MAP[sid]}" name="bsdf"/>', block, count=1)
                xml = xml.replace(block, new, 1)
        if '<bsdf type="diffuse" id="mat-itu_concrete"' not in xml:   # (30/11: il controllo su id="..." vedeva il <ref> appena inserito e non aggiungeva il bsdf)
            xml = xml.replace('<!-- Shapes -->', BSDF_CONCRETE + '<!-- Shapes -->', 1)
    elif kind == 'furn':
        for block, sid in shapes(xml):
            if sid.startswith('furn_'):
                xml = xml.replace(block, '', 1)
    xml = xml.replace('<scene version="2.1.0">\n', f'<scene version="2.1.0">\n\n<!-- {header} -->\n', 1)
    return xml


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--register', action='store_true'); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    kinds = {'mat': 'lroom_pert_mat: generato da make_perturbed_lroom.py dalla L registrata; materiali del guscio sbagliati (pareti/blocco plasterboard, pavimento wood, soffitto concrete). NON modificare a mano.',
             'furn': 'lroom_pert_furn: generato da make_perturbed_lroom.py dalla L registrata; arredo assente (9 shape furn_* tolti). NON modificare a mano.',
             'bs': 'lroom_pert_bs: generato da make_perturbed_lroom.py dalla L registrata; scena identica, BS spostata di 0,3 m alla registrazione (tx y -2.0 -> -1.7). NON modificare a mano.'}
    for kind, header in kinds.items():
        f = OUT / f'lroom_pert_{kind}_activity.xml'
        if f.exists():
            print(f'  {f.name}: esiste, salto'); continue
        xml = build(kind, header); f.write_text(xml)
        print(f'  {f.name}: {xml.count("<shape ")} shape, materiali ' + ', '.join(sorted(set(re.findall(r'<ref id="mat-([a-z_-]+)"', xml)))))
    if not a.register:
        return
    pos = json.loads(POS.read_text())
    for kind in kinds:
        for grid, key in (('d10train', 'train'), ('d10test', 'test')):
            name = f'lroom_pert_{kind}_{grid}'; spec = BASE / 'scenes/test' / f'pred_{name}' / 'room_spec.json'
            if spec.exists():
                print(f'  pred_{name}: registrata, salto'); continue
            rx = ';'.join(f'{x:.3f},{y:.3f}' for x, y, _ in pos[key]); tx = TX_BS if kind == 'bs' else TX
            cmd = [PY, str(BASE / 'twin/predict_accuracy.py'), '--xml', str(OUT / f'lroom_pert_{kind}_activity.xml'), f'--tx={tx[0]},{tx[1]},{tx[2]}',
                   '--name', name, f'--rx={rx}', f'--activity-cell={CELL}', '--grid-pitch', '1.0', '--no-acquire']
            print('  >>', ' '.join(cmd[:6]), '...', flush=True)
            r = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
            ok = spec.exists() and len(json.loads(spec.read_text())['rx']) == len(pos[key])
            print(f'  pred_{name}: ' + ('registrata, %d RX' % len(pos[key]) if ok else 'FALLITO\n' + r.stdout[-1500:] + r.stderr[-1500:]))


if __name__ == '__main__':
    main()
