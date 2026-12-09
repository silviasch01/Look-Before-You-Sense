#!/usr/bin/env python
"""Twin con la cella di attivita' sbagliata (1/12/2026, completamento del twin sbagliato): verifica che una cella candidata
della stanza L dia traiettorie libere per ogni classe, con il codice vero dell'acquisizione (campionamento per rifiuto,
come generate_ensemble.validate_room, passo 3). Stampa il tasso di accettazione per attivita' (N_SAMPLES / tentativi).
Uso: CUDA_VISIBLE_DEVICES= python src/cell_shift_check.py "x0,x1,y0,y1" ["x0,x1,y0,y1" ...]
"""
import json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; BASE_DIR = ROOT; sys.path[:0] = [str(BASE_DIR / d) for d in ('twin', 'classifier', 'law', 'generator')]   # sibling packages of this repository
os.environ.setdefault('ACQ_N_STEPS', '200')
import run_acquisition_parallel_v2 as acq  # noqa: E402
import generate_ensemble as ge  # noqa: E402

L = ROOT / 'scenes/test/pred_lroom_d10train'


def check(cell, tag):
    spec = json.loads((L / 'room_spec.json').read_text())
    spec['activity_cell'] = list(cell); spec['zones'] = ge.activity_zones_for(cell); spec['room_id'] = tag
    spec['ris'] = list(spec['tx'])   # la L non usa il RIS (--no-ris) e il suo punto fittizio sta nel blocco d'angolo: non va controllato
    d = Path(tempfile.mkdtemp(prefix='cellcheck_')) / tag; d.mkdir()
    import re
    for src, dst in ((L / 'pred_lroom_d10train_activity.xml', d / f'{tag}_activity.xml'), (L / 'pred_lroom_d10train.xml', d / f'{tag}.xml')):
        # le mesh sono richiamate con percorsi relativi alla cartella dell'XML: nella copia diventano assoluti
        xml = re.sub(r'(filename"\s+value=")([^"]+)"', lambda m: f'{m.group(1)}{(L / m.group(2)).resolve()}"', src.read_text())
        dst.write_text(xml)
    ok, rep = ge.validate_room(d, tag, spec, acq)
    return ok, rep


if __name__ == '__main__':
    cells = [tuple(float(v) for v in a.split(',')) for a in sys.argv[1:]] or [(-5.5, -2.0, -3.0, -0.2)]
    for i, c in enumerate(cells):
        ok, rep = check(c, f'lroom_cellcheck{i}')
        print(f'cella {c} ({c[1]-c[0]:.1f} x {c[3]-c[2]:.1f} m): ' + ('OK ' + ', '.join(f'{k.replace("accettazione_","")} {v}' for k, v in rep.items() if k.startswith('accettazione')) if ok else f'NO: {rep}'), flush=True)
