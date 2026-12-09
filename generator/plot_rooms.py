#!/usr/bin/env python3
"""Pianta di una o piu' stanze dell'ensemble, dalla room_spec.json.

Disegna tramezzi con i varchi, arredo colorato per materiale, TX/RIS/RX, la
cella dove si muove la persona e le zone di proposta delle traiettorie.

Uso:
    python plot_rooms.py                 # tutte -> plans.png (mosaico)
    python plot_rooms.py ens_000         # una  -> ens_000/plan.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_ensemble import partition_rects   # noqa: E402

MAT_COLOR = {'wood': '#a0703c', 'chipboard': '#c8a060', 'metal': '#5a6b7a',
             'glass': '#7fb8d8', 'plasterboard': '#d8d0c0', 'brick': '#b05a3c',
             'concrete': '#888888'}


def draw(ax, s):
    Lx, Ly = s['Lx'], s['Ly']
    ax.add_patch(Rectangle((-Lx / 2, -Ly / 2), Lx, Ly, fill=False, lw=2.5, ec='k'))
    for b in s.get('corner_blocks') or []:          # v2: angoli mangiati (blocchi pieni)
        r = b['rect']
        ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], color='#444444', ec='k', lw=1.5, hatch='//'))
    for q in s.get('pillars') or []:                # v2: pilastri
        r = q['rect']
        ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2], color='#333333', ec='k', lw=1.0))
    ac = s['activity_cell']
    ax.add_patch(Rectangle((ac[0], ac[2]), ac[1] - ac[0], ac[3] - ac[2], fill=False,
                           ls='--', lw=1, ec='tab:green'))
    z = s['zones']
    for x0, x1 in z['x_zones']:
        ax.add_patch(Rectangle((x0, z['y_range'][0]), x1 - x0, z['y_range'][1] - z['y_range'][0],
                               color='tab:green', alpha=0.08))
    for p in s['partitions']:
        for r in partition_rects(p):
            ax.add_patch(Rectangle((r[0], r[2]), r[1] - r[0], r[3] - r[2],
                                   color=MAT_COLOR.get(p['material'], 'k'), ec='k', lw=0.5))
    for f in s['furniture']:
        ax.add_patch(Rectangle((f['x'] - f['fx'] / 2, f['y'] - f['fy'] / 2), f['fx'], f['fy'],
                               color=MAT_COLOR.get(f['material'], 'gray'), ec='k', lw=0.4))
    ax.plot(*s['tx'][:2], 'r^', ms=9, label='TX')
    ax.plot(*s['ris'][:2], 's', color='tab:purple', ms=7, label='RIS')
    for i, r in enumerate(s['rx']):
        ax.plot(*r[:2], 'o', color='tab:blue', ms=6)
        ax.annotate(f'rx{i}', r[:2], textcoords='offset points', xytext=(4, 4), fontsize=7)
    ax.set_xlim(-Lx / 2 - 0.3, Lx / 2 + 0.3)
    ax.set_ylim(-Ly / 2 - 0.3, Ly / 2 + 0.3)
    ax.set_aspect('equal')
    ax.set_title(f'{s["room_id"]}  {Lx:.1f}x{Ly:.1f}x{s["Lz"]:.1f}  '
                 f'{s["shape_type"]}  muri {s["materials"]["wall"]}', fontsize=8)
    ax.tick_params(labelsize=6)


def main():
    if len(sys.argv) > 1:
        s = json.loads((HERE / sys.argv[1] / 'room_spec.json').read_text())
        fig, ax = plt.subplots(figsize=(7, 7 * s['Ly'] / s['Lx'] + 0.8))
        draw(ax, s)
        ax.legend(fontsize=7, loc='upper right')
        out = HERE / sys.argv[1] / 'plan.png'
    else:
        specs = [json.loads(p.read_text()) for p in sorted(HERE.glob('ens_*/room_spec.json'))]
        n = len(specs)
        cols = min(5, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
        for ax, s in zip(axes.flat, specs):
            draw(ax, s)
        for ax in list(axes.flat)[n:]:
            ax.axis('off')
        out = HERE / 'plans.png'
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f'-> {out.relative_to(HERE.parent.parent)}')


if __name__ == '__main__':
    main()
