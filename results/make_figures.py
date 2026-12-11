#!/usr/bin/env python
"""Figures and tables of the paper from the CSV/JSON files in results/ (run after reproduce.py, or alone on the
released results). Figures go to figs/ (PDF + PNG), the tables are printed as Markdown and written to results/tables.md.
  Fig. 2  test rooms with the training grid and the test positions        rooms.pdf
  Fig. 3  observability law on R_cal                                      law.pdf
  Fig. 4  placement regret R_10 and R(m)                                  placement.pdf
  choice of k (trajectories per activity) on R_tr                         k_choice.pdf
  sensitivity to k and to the IDLE windows in the test rooms              k_sensitivity.pdf
  cumulative GPU-hours                                                     cost.pdf, cost.csv
  Tables III (classifiers), IV (prediction), V (wrong twin / cell)
Usage: python results/make_figures.py [--only law,rooms,placement,k,cost,tables]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from law.calibration import CORR, snr_body, g_eval, s_of_gamma  # noqa: E402

FIGS = P.ROOT / 'figs'


def save(fig, name):
    FIGS.mkdir(exist_ok=True); fig.savefig(FIGS / f'{name}.pdf', bbox_inches='tight'); fig.savefig(FIGS / f'{name}.png', dpi=220, bbox_inches='tight'); plt.close(fig)
    print('->', FIGS / f'{name}.pdf')


# ---------------------------------------------------------------------------------------------------------------------
def fig_law():
    df = pd.read_csv(P.CAL_TABLE); Ps = json.loads(P.LAW_SHAPE.read_text()); p = Ps['fits'][Ps['default']]; K = Ps['n_classes']; pf = P.law_params()
    df['gamma'] = 10 * np.log10(snr_body(df.S_gm.values)); df['acc'] = 100 * df.acc_g2
    xx = np.linspace(df.gamma.min() - 3, df.gamma.max() + 3, 300); S_xx = s_of_gamma(10 ** (xx / 10))
    g = 100 * g_eval(S_xx, p); rm = 100 * p['rmse_loro']; gf = 100 * g_eval(S_xx, pf)
    rooms = df.groupby('room').agg(gamma=('gamma', 'mean'), acc=('acc', 'mean'))
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.scatter(df.gamma, df.acc, s=6, c='#bbbbbb', linewidths=0, label=f'receiver position ({len(df)})')
    ax.fill_between(xx, g - rm, g + rm, color='k', alpha=0.08, linewidth=0, label='± LORO RMSE')
    ax.plot(xx, g, 'k-', lw=1.4, label=f'law g ({df.room.nunique()} rooms)'); ax.plot(xx, gf, 'k--', lw=1.0, label='predictor g + δ')
    ax.scatter(rooms.gamma, rooms.acc, s=22, fc='#1f77b4', ec='k', linewidths=0.5, zorder=4, label=f'room mean ({len(rooms)})')
    ax.axhline(100 * 2 / K, color='grey', ls=':', lw=0.8); ax.text(xx[0], 100 * 2 / K + 1, 'floor 2/C', fontsize=6.5, ha='left', color='grey')
    ax.set_xlabel('SSNR $\\gamma$ [dB]', fontsize=8); ax.set_ylabel('accuracy [%]', fontsize=8); ax.tick_params(labelsize=7); ax.set_ylim(30, 102)
    ax.legend(fontsize=6, loc='lower right', frameon=False); fig.tight_layout(); save(fig, 'law')


# ---------------------------------------------------------------------------------------------------------------------
def _is_corner_block(o, rlo, rhi, tol=0.15):
    full = o['hi'][2] >= rhi[2] - 0.3; area = (o['hi'][0] - o['lo'][0]) * (o['hi'][1] - o['lo'][1])
    walls = sum([abs(o['lo'][0] - rlo[0]) < tol, abs(o['hi'][0] - rhi[0]) < tol, abs(o['lo'][1] - rlo[1]) < tol, abs(o['hi'][1] - rhi[1]) < tol])
    return full and area > 4.0 and walls >= 2


def _draw_room(ax, pos, obstacles, title, rx_z=1.0):
    from matplotlib.patches import Rectangle
    from scipy.ndimage import binary_dilation
    (rlo, rhi) = pos['room_box']; blocks = [o for o in obstacles if _is_corner_block(o, rlo, rhi)]; furniture = [o for o in obstacles if o not in blocks]
    h = 0.02; xs = np.arange(rlo[0] - 0.3, rhi[0] + 0.3, h); ys = np.arange(rlo[1] - 0.3, rhi[1] + 0.3, h)
    X, Y = np.meshgrid(xs, ys); free = (X >= rlo[0]) & (X <= rhi[0]) & (Y >= rlo[1]) & (Y <= rhi[1])
    for o in blocks:
        free &= ~((X > o['lo'][0]) & (X < o['hi'][0]) & (Y > o['lo'][1]) & (Y < o['hi'][1]))
    outer = binary_dilation(free, structure=np.ones((3, 3), bool), iterations=int(round(0.15 / h)))
    ax.contour(X, Y, free.astype(float), levels=[0.5], colors='k', linewidths=1.0); ax.contour(X, Y, outer.astype(float), levels=[0.5], colors='k', linewidths=1.0)
    for o in furniture:
        high = o['hi'][2] > rx_z - 0.05
        ax.add_patch(Rectangle((o['lo'][0], o['lo'][1]), o['hi'][0] - o['lo'][0], o['hi'][1] - o['lo'][1], color='0.55' if high else '0.85', alpha=0.9 if high else 0.6, lw=0))
    T, Q = np.array(pos['train']), np.array(pos['test'])
    ax.plot(T[:, 0], T[:, 1], 'o', ms=2.5, color='0.3'); ax.plot(Q[:, 0], Q[:, 1], 'x', ms=4, mew=1.2, color='tab:red'); ax.plot(pos['tx'][0], pos['tx'][1], '^', ms=6, color='tab:orange')
    ax.set_aspect('equal'); ax.set_xlim(rlo[0] - 0.4, rhi[0] + 0.4); ax.set_ylim(rlo[1] - 0.4, rhi[1] + 0.4); ax.set_xticks([]); ax.set_yticks([]); ax.axis('off'); ax.set_title(title, fontsize=8)


def fig_rooms():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    P.engine_on_path(); import activity_zones as az  # noqa: E402
    rooms = [('rectroom', 'rectangular room'), ('lroom', 'L-shaped room'), ('troom', 'T-shaped room')]
    poss = [json.loads((P.D10 / f'positions_{k}.json').read_text()) for k, _ in rooms]
    widths = [q['room_box'][1][0] - q['room_box'][0][0] + 0.8 for q in poss]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw={'width_ratios': widths})
    for ax, pos, (_, name) in zip(axs, poss, rooms):
        obs, _ = az.obstacles_from_scene(P.ROOT / pos['xml']); _draw_room(ax, pos, obs, name); ax.set_anchor('N')
    handles = [Line2D([], [], marker='o', ls='', ms=3, color='0.3', label='training positions (1.0 m grid)'), Line2D([], [], marker='x', ls='', ms=4, mew=1.2, color='tab:red', label='test positions'),
               Line2D([], [], marker='^', ls='', ms=6, color='tab:orange', label='BS'), Patch(color='0.55', label='furniture above receiver height'), Patch(color='0.85', label='low furniture')]
    fig.legend(handles=handles, fontsize=6.5, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02)); fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, 'rooms')


# ---------------------------------------------------------------------------------------------------------------------
PRED_STYLE = {'ray-traced SSNR (ours)': ('Ray-traced SSNR (ours)', '#1f77b4', '', 'o-'), 'free-space SSNR': ('Free-space SSNR', '#e8622a', '//', 's--'),
              'direct estimate': ('Direct estimate', '#19b394', '\\\\', '^-.'), 'link SNR': ('Link SNR', '#f4a81d', '..', 'D:'), 'random': ('Random', '#7f7f7f', 'xx', 'x:')}
ROOMS3 = [('rectangular', 'Rect.'), ('L', 'L-shaped'), ('T', 'T-shaped')]


def fig_placement(unc=2.7, fs=10):
    """two stacked panels, one column wide (3.5 in), 10 pt text."""
    rk = pd.read_csv(P.D10 / 'placement_regret.csv'); rm = pd.read_csv(P.D10 / 'placement_regret_m.csv')
    with plt.rc_context({'font.size': fs, 'axes.labelsize': fs, 'xtick.labelsize': fs, 'ytick.labelsize': fs}):
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 5.3)); w = 0.16
        for i, (room, lab) in enumerate(ROOMS3):
            for j, (p, (label, color, hatch, _)) in enumerate(PRED_STYLE.items()):
                v = rk[(rk.room == room) & (rk.predictor == p)].regret_K.values
                if len(v):
                    ax[0].bar(i + (j - 2) * w, v[0], w * 0.9, color=color, hatch=hatch, edgecolor='white', linewidth=0.5, label=label if i == 0 else None)
        ax[0].axhline(unc, color='gray', ls=':', lw=0.8); ax[0].set_xticks(range(3)); ax[0].set_xticklabels([l for _, l in ROOMS3])
        ax[0].set_ylabel('$R_{10}$ (points)'); ax[0].set_title('(a) Choice among ten candidates', fontsize=fs); ax[0].grid(axis='y', alpha=0.3)
        for p, (label, color, _, mk) in PRED_STYLE.items():
            g = rm[rm.predictor == p].groupby('m').regret.mean(); ax[1].plot(g.index, g.values, mk, color=color, ms=5, lw=1.4, label=label)
        ax[1].axhline(unc, color='gray', ls=':', lw=0.8); ax[1].set_xticks(range(1, 11)); ax[1].set_xlabel('Number of measurements $m$'); ax[1].set_ylabel('$R(m)$ (points)')
        ax[1].set_title('(b) Search with verification measurements', fontsize=fs); ax[1].grid(alpha=0.3)
        ax[1].set_ylim(-0.5, 28); ax[1].legend(loc='upper right', ncol=1, fontsize=fs - 2, frameon=True, framealpha=0.9, handlelength=2.4, borderpad=0.4, labelspacing=0.3)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', ncol=2, fontsize=fs - 1, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.6)
        fig.tight_layout(rect=(0, 0, 1, 0.89), h_pad=1.2); save(fig, 'placement')


# ---------------------------------------------------------------------------------------------------------------------
T_RT = lambda k: 80.0 + 115.0 * k     # ray-tracing seconds per position (one job): static scene + k trajectories per activity


def fig_k_choice():
    err = {r['k']: r['rmse_pts'] for r in json.load(open(P.REV / 'variants_vs_error.json'))}; ks = [1, 2, 3, 5, 8, 12, 25]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.7)); t = [T_RT(k) / 60 for k in ks]
    a.bar(range(len(ks)), t, color=['0.6' if k != 3 else 'tab:orange' for k in ks], width=0.6)
    for i, v in enumerate(t): a.text(i, v + 0.8, f'{v:.0f} min', ha='center', fontsize=6.5)
    a.set_xticks(range(len(ks))); a.set_xticklabels([str(k) for k in ks], fontsize=7); a.tick_params(axis='y', labelsize=7)
    a.set_xlabel('trajectories per activity, k', fontsize=7); a.set_ylabel('ray-tracing time per position [min]', fontsize=7); a.set_title('(a) cost: time per position', fontsize=8); a.set_ylim(0, 56); a.grid(alpha=0.3, axis='y')
    ke = [k for k in ks if k in err] + [25]; e = [err[k] for k in ks if k in err] + [0.0]
    b.plot(range(len(ke)), e, 'o-', color='tab:blue', ms=4, lw=1.2); i3 = ke.index(3); b.plot(i3, e[i3], 'o', color='tab:orange', ms=8)
    b.axhline(2.7, color='k', ls=':', lw=0.9); b.text(len(ke) - 1, 2.9, 'measurement uncertainty\nof the accuracy (2.7 pts)', ha='right', fontsize=6.5)
    for i, v in enumerate(e): b.text(i, v + 0.25, f'{v:.1f}', ha='center', fontsize=6.5)
    b.set_xticks(range(len(ke))); b.set_xticklabels([str(k) for k in ke], fontsize=7); b.tick_params(axis='y', labelsize=7)
    b.set_xlabel('trajectories per activity, k', fontsize=7); b.set_ylabel('error of predicted accuracy\nvs k = 25 [pts]', fontsize=7); b.set_title('(b) error: k trajectories vs the full 25', fontsize=8); b.set_ylim(0, 6.5); b.grid(alpha=0.3)
    fig.tight_layout(); save(fig, 'k_choice')


def fig_k_sensitivity():
    f = P.D10 / 'breakpoint_p2_summary.csv'
    if not f.exists():
        print('k_sensitivity: results/d10/breakpoint_p2_summary.csv missing (python -m evaluation.robustness --k)'); return
    s = pd.read_csv(f); fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
    for ax, (res, title, xl) in zip(axs, [('trajectories', '(a) trajectories per activity, k', 'k'), ('idle_windows', '(b) IDLE windows, N', 'N')]):
        for room in s.room.unique():
            t = s[(s.resource == res) & (s.room == room)].sort_values('value'); x = range(len(t))
            ln, = ax.plot(x, t.rmse, 'o-', ms=3, lw=1.2, label=room)
            if res == 'trajectories' and t.rmse_draw_min.notna().any():
                ax.fill_between(x, t.rmse_draw_min, t.rmse_draw_max, color=ln.get_color(), alpha=0.12, lw=0)
            ax.set_xticks(list(x)); ax.set_xticklabels([f'{v:g}' for v in t.value], fontsize=7)
        ax.set_title(title, fontsize=8); ax.set_xlabel(xl, fontsize=7); ax.tick_params(axis='y', labelsize=7); ax.grid(alpha=0.3)
    axs[0].set_ylabel('RMSE of the predicted accuracy [pts]', fontsize=7); axs[0].legend(fontsize=6)
    fig.text(0.99, 0.005, 'band: 20 random draws of k trajectories', ha='right', fontsize=6); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'k_sensitivity')


# ---------------------------------------------------------------------------------------------------------------------
# costs: wall time x devices, from log/revision2/timings.csv (every GPU stage of the pipeline) and the training results
N_POS, J, T_FULL = 71, 3, T_RT(25)
R_CAL, P_G, HO_ROOMS, P_DENSE = 60, 4, [f'ens_03{i}' for i in range(5)], 39


def _timings():
    t = pd.read_csv(P.LOGS / 'revision2' / 'timings.csv'); t = t[(t.rc == 0) | ((t.step == 'predict') & (t.seconds > 60))]
    is_room = t.item.str.match(r'^ens_\d{3}$') & t.step.isin(['acquire', 'npz', 'sp_indicator', 'stage_g'])
    t = pd.concat([t[~is_room], t[is_room].drop_duplicates(subset=['step', 'item'], keep='last')], ignore_index=True)
    redo = t[(t.step == 'predict') & (t.timestamp >= '2026-11-12 17:00')]
    if len(redo):
        t = pd.concat([t[t.step != 'predict'], redo], ignore_index=True)
    n = t.gpus.fillna('').astype(str).apply(lambda s: len([g for g in s.split(',') if g.strip() != '']))
    t['gpu_h'] = np.where(n > 0, t.seconds * n / 3600, 0.0); t['cpu_h'] = np.where(n > 0, 0.0, t.seconds / 3600); return t


def _hours(t, step, item):
    r = t[(t.step == step) & (t.item == item)]; return float(r.gpu_h.sum()), float(r.cpu_h.sum())


def _train_time(tag):
    f = P.MODELS / tag / 'training_results.json'
    if not f.exists():
        return 0.0
    r = json.loads(f.read_text())['results']
    while isinstance(r, dict) and 'sim_test' not in r:
        r = next(iter(r.values()))
    return float(r.get('train_time_s', 0))


def costs():
    t = _timings(); is_ens = t.item.str.match(r'^ens_\d{3}$') & (pd.to_numeric(t.item.str[4:], errors='coerce').fillna(999) <= 64)
    is_cal = is_ens & ~t.item.isin(HO_ROOMS); is_ho = t.item.isin(HO_ROOMS)
    rt_cal = R_CAL * P_G * T_FULL / J / 3600; rt_kappa = (4 * len(HO_ROOMS) + P_DENSE) * T_FULL / J / 3600
    npz_cal = float(t[is_cal & (t.step == 'npz')].cpu_h.sum()); npz_kappa = float(t[is_ho & (t.step == 'npz')].cpu_h.sum()) + _hours(t, 'npz', 'pred_ens_030_dense')[1]
    ind_cpu = 0.0
    for it in [f'ens_{i:03d}' for i in range(65)] + ['pred_ens_030_dense']:
        f = P.LOGS / 'revision2' / f'sp_{it}.log'
        if f.exists():
            m = re.findall(r'=== Stadio A [^\n]*\n(?:(?!===)[^\n]*\n)*?\s+completato in (\d+)s', f.read_text(errors='ignore'))
            if m: ind_cpu += int(m[0]) / 3600
    stage_g = float(t[is_ens & (t.step == 'stage_g')].gpu_h.sum()); tr_folds = _hours(t, 'train', 'folds_g60w')[0]; tr_clf = _hours(t, 'train', 'ens_allw_g10')[0]
    ev_folds = _hours(t, 'noise_lb', 'folds_g60w')[0]
    ev_kappa = float(t[t.step.isin(['eval', 'noise_lb']) & t.item.str.match(r'^(ens_allw_g10|ens_fold0_g60w)_on_(ens_03[0-4]|pred_ens_030_dense)_lb$')].gpu_h.sum())
    one_off = rt_cal + rt_kappa + stage_g + tr_folds + tr_clf + ev_folds + ev_kappa; one_off_cpu = npz_cal + npz_kappa + ind_cpu
    acq = N_POS * T_FULL / J / 3600; npz = _hours(t, 'npz', 'pred_lroom_d10train')[1]
    tr_alt = _hours(t, 'train', 'lroom_d10')[0]; ev_alt = _hours(t, 'eval', 'lroom_d10_on_pred_lroom_d10train_holdout_lb')[0]; alt = acq + tr_alt + ev_alt
    ev_full = _hours(t, 'eval', 'ens_allw_g10_on_pred_lroom_d10train_lb')[0]; alt2 = acq + ev_full
    ours = N_POS * T_RT(3) / J / 3600; be, be2 = one_off / (alt - ours), one_off / (alt2 - ours)
    pure = (sum(_train_time(f'ens_fold{k}_g60w') for k in range(6)) + _train_time('ens_allw_g10')) / 3600
    rows = [('once: ray tracing of the 60 calibration rooms (4 positions x t(25)/J)', rt_cal, npz_cal), ('once: ray tracing of the held-out positions (20 + 39 dense)', rt_kappa, npz_kappa),
            ('once: indicator (stage A on CPU, stage G on GPU)', stage_g, ind_cpu), ('once: training of the 6 fold classifiers and of f_G (wall time)', tr_folds + tr_clf, 0.0),
            ('once: evaluation of the folds on their held-out rooms', ev_folds, 0.0), ('once: evaluation of f_G and fold 0 on the 59 held-out positions', ev_kappa, 0.0),
            ('once: total', one_off, one_off_cpu),
            ('per room, room-specific classifier: full twin (71 pos x t(25)/J)', acq, 0.0), ('per room, room-specific classifier: npz', 0.0, npz), ('per room, room-specific classifier: training + test', tr_alt + ev_alt, 0.0),
            ('per room, room-specific classifier: total', alt, npz), ('per room, full twin + classification with f_G: total', alt2, npz),
            ('per room, this work: reduced twin (71 pos x t(3)/J)', ours, 0.0), ('break-even [rooms] vs room-specific classifier', be, np.nan), ('break-even [rooms] vs full twin + classification', be2, np.nan)]
    df = pd.DataFrame(rows, columns=['item', 'gpu_h', 'cpu_h']); df.to_csv(P.RESULTS / 'cost.csv', index=False, float_format='%.3f')
    print(df.to_string(index=False, float_format=lambda v: f'{v:.2f}')); print(f'pure training time {pure:.1f} h; t(25)/t(3) = {T_FULL/T_RT(3):.2f}')
    n = np.arange(0, 21); fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(n, alt * n, '-', color='tab:orange', lw=1.6, label=f'one classifier per room: +{alt:.1f} GPU-h/room')
    ax.plot(n, alt2 * n, '--', color='tab:orange', lw=1.2, label=f'full twin, no training: +{alt2:.1f} GPU-h/room')
    ax.plot(n, one_off + ours * n, '-', color='tab:blue', lw=1.6, label=f'proposed approach: {one_off:.1f} GPU-h once, +{ours:.1f}/room')
    ax.plot([0], [one_off], 'o', color='tab:blue', ms=5); ax.axvline(be, color='grey', ls=':', lw=0.9); ax.axvline(be2, color='grey', ls=':', lw=0.9)
    ax.set_xlabel('rooms deployed', fontsize=8); ax.set_ylabel('cumulative GPU-hours', fontsize=8); ax.set_xticks(n[::2]); ax.tick_params(labelsize=7)
    ax.set_ylim(0, max(alt * 20, one_off + ours * 20) * 1.08); ax.legend(fontsize=6.5, loc='upper left', frameon=False); fig.tight_layout(); save(fig, 'cost')
    return df


# ---------------------------------------------------------------------------------------------------------------------
def tables():
    out = []
    t3 = pd.read_csv(P.D10 / 'p1_table.csv')
    out.append('## Table III: accuracy (%) of the three classifiers at the test positions, recovery ratio\n\n| room | f_0 trained in | f_0 | f_G | f_E* | rho |\n|---|---|---|---|---|---|')
    out += [f'| {r.room} | {r.f0_trained_in} | {r.acc_f0:.1f} | {r.acc_fG:.1f} | {r.acc_fE:.1f} | {r.rho:.2f} |' for _, r in t3.iterrows()]
    t4 = pd.read_csv(P.D10 / 'p2_table.csv')
    out.append('\n## Table IV: prediction in the test rooms (bias and RMSE in points); * = baseline significantly worse than ours (paired 2 x 2 m block bootstrap)\n\n| room | predictor | bias | RMSE | within 10 | Spearman |\n|---|---|---|---|---|---|')
    for _, r in t4.iterrows():
        out.append(f"| {r.room} | {r['name']} | {r.bias:+.1f} | {r.rmse:.1f}{'*' if r.get('rmse_worse') is True else ''} | {r.within10:.0f}% | {'--' if np.isnan(r.spearman) else f'{r.spearman:.2f}'}{'*' if r.get('spearman_worse') is True else ''} |")
    t5 = pd.read_csv(P.D10 / 'p2_perturbed.csv'); t5c = pd.read_csv(P.D10 / 'p2_cell_shift.csv')
    out.append('\n## Table V: prediction from a wrong twin, L-shaped room (points)\n\n| twin | bias | RMSE | RMSE_0 | within 10 | Spearman | R_10 |\n|---|---|---|---|---|---|---|')
    out += [f'| {r.twin} | {r.bias:+.1f} | {r.rmse:.1f} | {r.rmse0:.1f} | {r.within10:.0f}% | {r.spearman:.2f} | {r.regret_10:.1f} |' for _, r in t5.iterrows()]
    out += [f'| activity cell {r.cell} | {r.bias:+.1f} | {r.rmse:.1f} | {r.rmse0:.1f} | {r.within10:.0f}% | {r.spearman:.2f} | {r.regret_10:.1f} |' for _, r in t5c.iterrows() if r.cell != 'nominal cell']
    ms = pd.read_csv(P.D10 / 'multiseed_summary.csv')
    out.append('\n## Training runs (Sec. VI-D): mean +- sd over the four runs of f_G\n\n| room | mean accuracy | bias | RMSE | Spearman | R_10 ours | R_10 random |\n|---|---|---|---|---|---|---|')
    out += [f'| {r.room} | {r.mean_acc_mean:.1f} +- {r.mean_acc_std:.1f} | {r.bias_mean:+.1f} +- {r.bias_std:.1f} | {r.rmse_mean:.1f} +- {r.rmse_std:.1f} | {r.spearman_mean:.2f} +- {r.spearman_std:.2f} | {r.regret_10_mean:.1f} +- {r.regret_10_std:.1f} | {r.regret_10_random_mean:.1f} +- {r.regret_10_random_std:.1f} |' for _, r in ms.iterrows()]
    txt = '\n'.join(out); (P.RESULTS / 'tables.md').write_text(txt + '\n'); print(txt); print('->', P.RESULTS / 'tables.md')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='law,rooms,placement,k,cost,tables'); a = ap.parse_args()
    todo = a.only.split(',')
    if 'law' in todo: fig_law()
    if 'rooms' in todo: fig_rooms()
    if 'placement' in todo: fig_placement()
    if 'k' in todo: fig_k_choice(); fig_k_sensitivity()
    if 'cost' in todo: costs()
    if 'tables' in todo: tables()


if __name__ == '__main__':
    main()
