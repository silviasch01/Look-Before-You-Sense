"""Robustness of the prediction and of the placement (Sec. VI-D, Table V).

  training_runs   f_G retrained with three further seeds (models ens_allw_g10_s1..3): delta re-estimated on R_ho for
                  each run, bias / RMSE / Spearman / R_10 recomputed in the test rooms from the same ray-traced windows
  wrong_twin      prediction from the three wrong twins of the L-shaped room (materials, no furniture, BS shifted)
                  against the reference of the exact twin
  cell_shift      prediction of the nominal twin against a reference recomputed with the person in a shifted activity cell
  k_sensitivity   prediction from the first k trajectories per activity and from fewer IDLE windows, recomputed from the
                  per-trajectory energies of the full twin (results/d10/energies_cache), in the test rooms
Outputs: results/d10/multiseed*.csv, p2_perturbed.csv/json, p2_cell_shift*.csv/json, breakpoint_p2*.csv/json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from paths import MOVING, TEST_ROOMS, HELD_OUT, CLASSIFIER, SEEDS  # noqa: E402
from law.calibration import CORR, corr, g_eval, predict as law_predict, s_lb, snr_body  # noqa: E402
from evaluation.common import metrics, spearman, N_BOOT  # noqa: E402
from evaluation.placement import regret_K  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
def _room_table(model, grid, p0):
    """per position of a grid: accuracy of `model`, S with the link budget, law without level."""
    a = P.per_position_accuracy(model, grid)
    if a is None:
        return None
    m = P.load_map(grid); m = m[m.rx.astype(int).isin(a)].copy()
    m['acc'] = [a[int(r)] for r in m.rx]; m['S_lb'] = s_lb(m.S.values, m.snr_link_db.values); m['g0'] = g_eval(m.S_lb.values, p0); m['grid'] = grid
    return m[['grid', 'rx', 'x', 'y', 'S_lb', 'acc', 'g0']]


def training_runs(seeds=SEEDS):
    p0 = dict(P.law_params()); p0['offset'] = 0.0; models = [CLASSIFIER] + [f'{CLASSIFIER}_s{s}' for s in seeds]
    rows, out = [], {}
    for model in models:
        tabs = [_room_table(model, g, p0) for g in HELD_OUT]
        if any(t is None for t in tabs):
            print(f'  {model}: evaluations on the held-out rooms missing, skipped'); continue
        tr = pd.concat(tabs, ignore_index=True); tr['room_id'] = tr.grid.map(P.room_id)
        per_room = tr.groupby('room_id').apply(lambda d: float((d.acc - d.g0).mean()), include_groups=False); delta = float(per_room.mean())
        p = dict(p0); p['offset'] = delta; res = {}
        for room, grids in TEST_ROOMS.items():
            ts = [_room_table(model, g, p0) for g in grids]
            if any(t is None for t in ts):
                continue
            t = pd.concat(ts, ignore_index=True); pred = g_eval(t.S_lb.values, p); truth = t.acc.values; e = 100 * (pred - truth)
            r = dict(model=model, room=room, n=len(t), delta=100 * delta, bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
                     within10=float(100 * (np.abs(e) <= 10).mean()), spearman=spearman(pred, truth),
                     regret_10=regret_K(100 * truth, 100 * pred), regret_10_random=regret_K(100 * truth, None), mean_acc=float(100 * truth.mean()))
            rows.append(r); res[room] = r
        out[model] = dict(delta=100 * delta, delta_rooms={k: 100 * v for k, v in per_room.items()}, rooms=res)
        print(f'  {model:16s} delta {100*delta:+.2f} | ' + ' | '.join(f"{k}: acc {v['mean_acc']:.1f} bias {v['bias']:+.1f} RMSE {v['rmse']:.2f} rS {v['spearman']:.3f} R10 {v['regret_10']:.2f}" for k, v in res.items()))
    df = pd.DataFrame(rows); df.to_csv(P.D10 / 'multiseed.csv', index=False, float_format='%.4f')
    agg = df.groupby('room').agg(**{f'{c}_{s}': (c, s) for c in ('delta', 'bias', 'rmse', 'within10', 'spearman', 'regret_10', 'regret_10_random', 'mean_acc') for s in ('mean', 'std', 'min', 'max')})
    agg.to_csv(P.D10 / 'multiseed_summary.csv', float_format='%.4f')
    (P.D10 / 'multiseed.json').write_text(json.dumps(dict(models=out, n_runs=len(out)), indent=1))
    print('  across the runs (mean +- sd): ' + '; '.join(f"{r}: RMSE {a.rmse_mean:.1f}+-{a.rmse_std:.1f}, rS {a.spearman_mean:.2f}+-{a.spearman_std:.2f}, R10 {a.regret_10_mean:.1f}+-{a.regret_10_std:.1f}" for r, a in agg.iterrows()))
    return df, agg


# ---------------------------------------------------------------------------------------------------------------------
EXACT = ['pred_lroom_d10train', 'pred_lroom_d10test']
PERT = {'exact twin': EXACT, 'wrong materials': ['pred_lroom_pert_mat_d10train', 'pred_lroom_pert_mat_d10test'],
        'no furniture': ['pred_lroom_pert_furn_d10train', 'pred_lroom_pert_furn_d10test'], 'BS shifted 0.3 m': ['pred_lroom_pert_bs_d10train', 'pred_lroom_pert_bs_d10test']}


def wrong_twin():
    p = P.law_params(); ex = pd.concat([P.load_map(g) for g in EXACT], ignore_index=True); truth = ex.acc_true.values
    gl_ex = snr_body(ex.S.values) * 10 ** ((ex.snr_link_db.values - 18) / 10); pred_ex = law_predict(ex.S.values, ex.snr_link_db.values, p)
    rows, out = [], {}
    for name, grids in PERT.items():
        try:
            m = pd.concat([P.load_map(g) for g in grids], ignore_index=True)
        except FileNotFoundError:
            print(f'  {name}: maps missing, skipped'); continue
        assert len(m) == len(ex) and np.allclose(m.x, ex.x) and np.allclose(m.y, ex.y), name
        gl = snr_body(m.S.values) * 10 ** ((m.snr_link_db.values - 18) / 10); pred = law_predict(m.S.values, m.snr_link_db.values, p)
        r = metrics(pred, truth); e = 100 * (pred - truth)
        r.update(twin=name, n=len(m), rmse0=float(e.std(ddof=0)), gamma_shift_db=float(np.mean(10 * np.log10(gl / gl_ex))), gamma_abs_shift_db=float(np.mean(np.abs(10 * np.log10(gl / gl_ex)))),
                 pred_shift_pts=float(100 * np.mean(pred - pred_ex)), spearman_vs_exact=spearman(pred, pred_ex),
                 regret_10=regret_K(100 * truth, 100 * pred), regret_10_random=regret_K(100 * truth, None))
        rows.append(r); out[name] = r
        print(f"  {name:18s} bias {r['bias']:+.1f}  RMSE {r['rmse']:.1f}  RMSE0 {r['rmse0']:.1f}  within-10 {r['within10']:.0f}%  rS {r['spearman']:.2f} [{r['spearman_lo']:.2f}, {r['spearman_hi']:.2f}]  "
              f"R10 {r['regret_10']:.2f} (random {r['regret_10_random']:.2f}) | SSNR shift {r['gamma_shift_db']:+.1f} dB (|.| {r['gamma_abs_shift_db']:.1f}), rank corr. with the exact twin {r['spearman_vs_exact']:.2f}")
    df = pd.DataFrame(rows); df.to_csv(P.D10 / 'p2_perturbed.csv', index=False, float_format='%.4f')
    (P.D10 / 'p2_perturbed.json').write_text(json.dumps(dict(truth='f_G in the exact twin, 175 windows per position', twins=out), indent=1))
    return df


# ---------------------------------------------------------------------------------------------------------------------
CELLS = {'nominal cell': dict(cell=[-5.5, -2.0, -3.0, -0.2], tag=None), 'shifted by 1.2 m': dict(cell=[-5.5, -2.0, -1.8, 1.0], tag='cells')}


def cell_shift(seed=0):
    maps = pd.concat([P.load_map(g).assign(grid=g) for g in EXACT], ignore_index=True); pred = maps.acc_pred_lb.values; ref0 = maps.acc_true.values
    rng = np.random.default_rng(seed); rows, pos_rows, out = [], [], {}
    for name, spec in CELLS.items():
        refs = {g: P.per_position_accuracy(CLASSIFIER, g if spec['tag'] is None else g.replace('pred_lroom_', f"pred_lroom_{spec['tag']}_")) for g in EXACT}
        if any(v is None for v in refs.values()):
            print(f'  {name}: reference missing, skipped'); continue
        ref = np.array([refs[g][int(r)] for g, r in zip(maps.grid, maps.rx)]); e = 100 * (pred - ref)
        boot = [spearman(pred[i], ref[i]) for i in (rng.integers(0, len(e), len(e)) for _ in range(N_BOOT))]
        c0 = np.mean(CELLS['nominal cell']['cell'][:2]), np.mean(CELLS['nominal cell']['cell'][2:]); cc = np.mean(spec['cell'][:2]), np.mean(spec['cell'][2:])
        m = dict(cell=name, bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), rmse0=float(e.std(ddof=0)), within10=float(100 * (np.abs(e) <= 10).mean()),
                 spearman=spearman(pred, ref), spearman_lo=float(np.percentile(boot, 2.5)), spearman_hi=float(np.percentile(boot, 97.5)),
                 regret_10=regret_K(100 * ref, 100 * pred), regret_10_random=regret_K(100 * ref, None), x0=spec['cell'][0], x1=spec['cell'][1], y0=spec['cell'][2], y1=spec['cell'][3],
                 centre_dist_m=float(np.hypot(cc[0] - c0[0], cc[1] - c0[1])), n=len(ref), ref_mean=float(100 * ref.mean()), spearman_ref_vs_nominal=spearman(ref, ref0), ref_shift_pts=float(100 * (ref - ref0).mean()))
        rows.append(m); out[name] = m
        pos_rows += [dict(cell=name, grid=g, rx=int(r), x=x, y=y, ref_nominal=a, ref_shifted=b, pred=q) for g, r, x, y, q, a, b in zip(maps.grid, maps.rx, maps.x, maps.y, pred, ref0, ref)]
        print(f"  {name:18s} bias {m['bias']:+.1f} RMSE {m['rmse']:.1f} RMSE0 {m['rmse0']:.1f} within-10 {m['within10']:.0f}% rS {m['spearman']:.2f} [{m['spearman_lo']:.2f}, {m['spearman_hi']:.2f}] "
              f"R10 {m['regret_10']:.2f} (random {m['regret_10_random']:.2f}) | reference: mean {m['ref_shift_pts']:+.1f} vs nominal, rank corr. {m['spearman_ref_vs_nominal']:.2f}")
    pd.DataFrame(rows).to_csv(P.D10 / 'p2_cell_shift.csv', index=False, float_format='%.4f'); pd.DataFrame(pos_rows).to_csv(P.D10 / 'p2_cell_shift_positions.csv', index=False, float_format='%.6f')
    (P.D10 / 'p2_cell_shift.json').write_text(json.dumps(dict(prediction='nominal reduced twin (k = 3), law + delta', cells=out), indent=1))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# number of trajectories and IDLE windows of the reduced twin, in the test rooms, from the cached per-trajectory energies
CACHE = P.D10 / 'energies_cache'
K_BASE, N_BASE = 3, 50
T_SINGLE = lambda k, n: 80.0 * n / 50.0 + 115.0 * k      # ray-tracing seconds per position for one job (t0 = 80 s static, t1 = 115 s per trajectory)
ROOMS_K = {'rectangular': ('sim', 'pred_rectroom_d10test'), 'L-shaped': ('pred_lroom_d10train', 'pred_lroom_d10test'), 'T-shaped': ('pred_troom_d10train', 'pred_troom_d10test')}


def _energies(grid):
    """per position: sigma^2 from the first N IDLE windows (N = 1..50) and the dynamic energy of each trajectory per class;
    computed once from the full npz (twin/variants energies) and cached as json."""
    f = CACHE / f'{grid}.json'
    if not f.exists():
        raise FileNotFoundError(f'{f}: the per-trajectory energies of {grid} are not cached (they are computed from the simulated CSI)')
    d = json.loads(f.read_text())
    return {int(r): {'sigma2_N': {int(n): v for n, v in e['sigma2_N'].items()}, **{c: np.array(e[c]) for c in MOVING}} for r, e in d.items()}


def _S(d, k_idx, n_idle):
    s2 = d['sigma2_N'][n_idle]; return float(np.exp(np.mean([np.log(np.mean(d[c][k_idx]) / s2) for c in MOVING])))


def _pred(S, snr_link_db, p, n_idle):
    snrb = np.clip(np.asarray(S) * corr(n_idle) - 1.0, 1e-3, None) * 10 ** ((np.asarray(snr_link_db) - 18.0) / 10)
    return g_eval((1 + snrb) / CORR, p)


def _m(pred, true):
    e = 100 * (np.asarray(pred) - np.asarray(true)); return dict(n=int(len(e)), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), within10=float((np.abs(e) <= 10).mean()))


def k_sensitivity(ks=(1, 2, 3, 5, 8, 12, 25), idles=(50, 25, 10, 5), draws=20, seed=0, floor=2.7, within=0.8):
    p = P.law_params(); rng = np.random.default_rng(seed); rows = []; base_vs_map = {}
    for room, grids in ROOMS_K.items():
        G = []
        for g in grids:
            truth = P.per_position_accuracy(CLASSIFIER, g); m = P.load_map(g).set_index('rx'); rxs = sorted(set(truth) & set(m.index)); m = m.loc[rxs]
            G.append(dict(rxs=rxs, snr=m.snr_link_db.values, true=np.array([truth[r] for r in rxs]), acc_map=m.acc_pred_lb.values, E=_energies(g)))
        true = np.concatenate([x['true'] for x in G]); n_tr = len(G[0]['rxs']); n_all = len(true)

        def preds(k_idx, n_idle):
            return np.concatenate([np.array([_pred(_S(x['E'][r], k_idx, n_idle), s, p, n_idle) for r, s in zip(x['rxs'], x['snr'])]) for x in G])

        def record(resource, value, pr, k=K_BASE, n_idle=N_BASE, draw='first'):
            mm, mt, me = _m(pr, true), _m(pr[:n_tr], true[:n_tr]), _m(pr[n_tr:], true[n_tr:])
            rows.append(dict(room=room, resource=resource, value=value, draw=draw, n=n_all, rmse=mm['rmse'], bias=mm['bias'], within10=mm['within10'],
                             rmse_grid=mt['rmse'], rmse_test=me['rmse'], k=k, n_idle=n_idle, s_per_pos=T_SINGLE(k, n_idle), gpu_h=n_all * T_SINGLE(k, n_idle) / 3600))
        base = preds(list(range(K_BASE)), N_BASE); amap = np.concatenate([x['acc_map'] for x in G])
        base_vs_map[room] = dict(rmse_base=_m(base, true)['rmse'], rmse_map=_m(amap, true)['rmse'], mean_abs_diff_pts=float(100 * np.mean(np.abs(base - amap))))
        n_var = len(G[0]['E'][G[0]['rxs'][0]]['WALK'])
        for k in ks:
            if k > n_var:
                continue
            record('trajectories', k, preds(list(range(k)), N_BASE), k=k)
            if k < n_var:
                for dnum in range(draws):
                    record('trajectories', k, preds(list(rng.choice(n_var, k, replace=False)), N_BASE), k=k, draw=str(dnum))
        for n in idles:
            record('idle_windows', n, preds(list(range(K_BASE)), n), n_idle=n)
        print(f"  {room:12s} base (first 3 trajectories, 50 IDLE) RMSE {base_vs_map[room]['rmse_base']:.2f} vs the reduced-twin map of Table IV {base_vs_map[room]['rmse_map']:.2f}")
    df = pd.DataFrame(rows); df.to_csv(P.D10 / 'breakpoint_p2.csv', index=False, float_format='%.4f')
    first = df[df.draw == 'first']
    s = first.groupby(['room', 'resource', 'value'], as_index=False).agg(rmse=('rmse', 'mean'), bias=('bias', 'mean'), within10=('within10', 'mean'), rmse_grid=('rmse_grid', 'mean'), rmse_test=('rmse_test', 'mean'), gpu_h=('gpu_h', 'mean'))
    band = df[(df.resource == 'trajectories') & (df.draw != 'first')].groupby(['room', 'value'], as_index=False).agg(rmse_draw_min=('rmse', 'min'), rmse_draw_max=('rmse', 'max'), rmse_draw_mean=('rmse', 'mean'), rmse_draw_sd=('rmse', 'std'))
    s = s.merge(band, on=['room', 'value'], how='left'); s['break'] = False; summ = {}
    for (room, res), t in s.groupby(['room', 'resource']):
        t = t.sort_values('value', ascending=False); best = float(t.rmse.min()); brk = None
        for idx, r in t.iterrows():
            if r.rmse > best + floor or r.within10 < within:
                s.loc[idx, 'break'] = True; brk = r.value; break
        summ.setdefault(room, {})[res] = dict(best_rmse=best, break_at=brk)
    s.to_csv(P.D10 / 'breakpoint_p2_summary.csv', index=False, float_format='%.4f')
    json.dump(dict(base=dict(k=K_BASE, n_idle=N_BASE), floor=floor, within=within, base_vs_map=base_vs_map, breaks=summ), open(P.D10 / 'breakpoint_p2.json', 'w'), indent=1)
    k3 = s[(s.resource == 'trajectories') & (s.value == 3)].set_index('room').rmse; k25 = s[(s.resource == 'trajectories') & (s.value == 25)].set_index('room').rmse
    print('  RMSE with k = 3 vs k = 25: ' + ', '.join(f'{r} {k3[r]:.2f} vs {k25[r]:.2f}' for r in k3.index))
    return s


def run(k_full=False):
    print('training runs'); training_runs()
    print('wrong twin'); wrong_twin()
    print('wrong activity cell'); cell_shift()
    if k_full:
        print('number of trajectories / IDLE windows'); k_sensitivity()


if __name__ == '__main__':
    run(k_full='--k' in sys.argv)
