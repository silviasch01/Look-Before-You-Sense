#!/usr/bin/env python
"""Unisce piu' JSON di eval_cm.py (stesso modello, dataset diversi, es. 45 posizioni nuove + 32 vecchie della L)
in un unico JSON con lo stesso formato: somma delle matrici, finestre concatenate (rx con offset per dataset),
per_class e per_group ricalcolati. 17/11 (d10).

Uso: python src/combine_cm.py --out results/d10/cm_X_on_lroom_all_lb.json A_lb.json:0 B_lb.json:1000
     (il numero dopo i due punti e' l'offset da sommare agli rx di quel file)
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='file.json[:offset_rx]')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    parts = []
    for item in a.inputs:
        f, _, off = item.partition(':')
        parts.append((json.loads(Path(f).read_text()), int(off or 0), f))
    classes = parts[0][0]['confusion']['classes']
    models = {d['model'] for d, _, _ in parts}
    assert len(models) == 1, f'modelli diversi: {models}'
    for d, _, f in parts:
        assert d['confusion']['classes'] == classes, f
    anchors = {round(float(d.get('anchor_db', np.nan)), 3) for d, _, _ in parts}
    if len(anchors) > 1:
        print(f'[ATTENZIONE] ancore del link budget diverse: {anchors}')
    cm = sum(np.array(d['confusion']['rows_true_cols_pred'], int) for d, _, _ in parts)
    w = {k: [] for k in ('gamma_db', 'true', 'pred', 'rx')}
    per_rx_added = {}
    for d, off, _ in parts:
        for k in ('gamma_db', 'true', 'pred'):
            w[k] += d['windows'][k]
        w['rx'] += [r + off for r in d['windows']['rx']]
        for r, v in (d.get('per_rx_added_db') or {}).items():
            per_rx_added[str(int(r) + off)] = v
    t, p, rx = np.array(w['true']), np.array(w['pred']), np.array(w['rx'])
    ok = t == p
    out = dict(model=parts[0][0]['model'], dataset='+'.join(d['dataset'] for d, _, _ in parts),
               datasets=[dict(dataset=d['dataset'], rx_offset=off, n=d['n'], acc=d['acc'], file=f) for d, off, f in parts],
               n=int(len(t)), acc=float(ok.mean()), added_noise_db=parts[0][0].get('added_noise_db'),
               per_rx_added_db=per_rx_added, anchor_db=(anchors.pop() if len(anchors) == 1 else None),
               windows=w,
               per_class={c: [float(ok[t == i].mean()), int((t == i).sum())] for i, c in enumerate(classes)},
               confusion=dict(classes=classes, rows_true_cols_pred=cm.tolist()),
               per_group={str(int(r)): [float(ok[rx == r].mean()), int((rx == r).sum())] for r in np.unique(rx)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f'{a.out}: {len(parts)} file, {out["n"]} finestre, {len(out["per_group"])} posizioni, acc {100*out["acc"]:.1f}%')


if __name__ == '__main__':
    main()
