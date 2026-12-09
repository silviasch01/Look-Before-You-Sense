#!/usr/bin/env python
"""Fold leave-rooms-out per l'insieme allargato a 60 stanze (13/11/2026).

Tiene l'assegnazione dei 6 fold esistenti per ens_000-029 (results/ensemble/folds.json: ogni stanza esclusa
una volta, 5 per fold) e distribuisce le 30 stanze nuove del blocco 2 (ens_035-064) nei 6 fold, 5 per fold,
stratificate per famiglia di forma realizzata (rooms.csv: shape_realized) e numero di tramezzi: le stanze si
ordinano per (famiglia, tramezzi), si permutano dentro ogni strato con il seme e si distribuiscono a giro.
Le stanze del blocco 1 (ens_030-034) restano fuori: sono le stanze di trasferimento/validazione.

Uscita: results/ensemble/folds60.json = {"seed", "source", "n_rooms": 60,
        "folds": [{"fold": k, "test": [10 stanze], "train": [50 stanze]}]}
(la forma con la chiave "folds" e' gia' accettata da scripts/run_folds.sh, src/ensemble_folds_collect.py e
src/noise_intervention.py). Autocontrolli stampati: ogni stanza esclusa una volta, |test| = 10, |train| = 50,
conteggi per famiglia per fold, nessuna sovrapposizione con ens_030-034.

Uso: python src/make_folds.py [--seed 20261006] [--old results/ensemble/folds.json] [--out results/ensemble/folds60.json]
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = {f'ens_{i:03d}' for i in range(30, 35)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261006)
    ap.add_argument('--old', default='results/ensemble/folds.json')
    ap.add_argument('--rooms', default='scenes/legacy/ensemble/rooms.csv')
    ap.add_argument('--out', default='results/ensemble/folds60.json')
    ap.add_argument('--first-new', type=int, default=35)
    a = ap.parse_args()

    old = json.loads((ROOT / a.old).read_text())
    old = old['folds'] if isinstance(old, dict) else old
    n_folds = len(old)
    rows = {r['room_id']: r for r in csv.DictReader(open(ROOT / a.rooms))}
    new = sorted(r for r in rows if int(r[4:]) >= a.first_new)
    assert new, 'nessuna stanza nuova in rooms.csv'
    # strati: (famiglia realizzata, tramezzi); permutazione dentro lo strato, poi distribuzione a giro
    rng = np.random.default_rng(a.seed)
    strata = defaultdict(list)
    for r in new:
        strata[(rows[r].get('shape_realized') or 'rect', rows[r]['n_partitions'])].append(r)
    order = []
    for key in sorted(strata):
        order += [strata[key][i] for i in rng.permutation(len(strata[key]))]
    assign = {r: i % n_folds for i, r in enumerate(order)}
    # i fold piu' carichi dai giri precedenti ricevono per ultimi: si parte dal fold con meno stanze nuove
    folds = []
    all_rooms = sorted({r for f in old for r in f['test']} | set(new))
    for k, f in enumerate(old):
        test = sorted(f['test']) + sorted(r for r, i in assign.items() if i == k)
        folds.append({'fold': k, 'test': test, 'train': sorted(set(all_rooms) - set(test))})
    out = {'seed': a.seed, 'source': {'old': a.old, 'rooms': a.rooms, 'first_new': a.first_new},
           'n_rooms': len(all_rooms), 'n_folds': n_folds, 'folds': folds}
    (ROOT / a.out).write_text(json.dumps(out, indent=1))

    # autocontrolli
    held = Counter(r for f in folds for r in f['test'])
    assert set(held) == set(all_rooms) and max(held.values()) == 1, 'ogni stanza va esclusa esattamente una volta'
    assert all(len(f['test']) == len(all_rooms) // n_folds for f in folds), 'fold sbilanciati'
    assert all(len(f['train']) + len(f['test']) == len(all_rooms) for f in folds)
    assert not (set(all_rooms) & TRANSFER), 'le stanze di trasferimento non entrano nei fold'
    print(f'{len(all_rooms)} stanze, {n_folds} fold da {len(folds[0]["test"])} escluse ({len(folds[0]["train"])} di training)')
    for f in folds:
        fam = Counter((rows[r].get('shape_realized') or 'rect') if r in rows else 'rect' for r in f['test'] if int(r[4:]) >= a.first_new)
        print(f'  fold {f["fold"]}: nuove {sorted(r for r in f["test"] if int(r[4:]) >= a.first_new)}  {dict(fam)}')
    print('->', ROOT / a.out)


if __name__ == '__main__':
    main()
