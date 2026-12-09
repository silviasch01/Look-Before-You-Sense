"""The observability law g(gamma) and its two-step calibration (Sec. IV-C), the baselines and the checks of Sec. VI-B.

Quantities
  S            normalized channel variation of a position, eq. (3); S = 1 without a person (after the bias correction CORR)
  gamma        SSNR = S*CORR - 1, eq. (4), in linear units; with the link budget gamma_LB = gamma * 10^((SNR_link - 18)/10)
  g(gamma)     accuracy law, eq. (5): F + (A_max - F) / (1 + exp(-beta (log10 gamma - x0))), F = 2/C fixed
  delta        level of the deployed classifier, eq. (6): mean over the held-out rooms of [acc(f_G) - g]
Parameters are stored in results/revision/g_params_g60w_lb.json (shape) and g_params_g60w_lbf.json (shape + delta).
All functions take and return accuracies in [0, 1]; printed values are in percent / points.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit, minimize_scalar

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from paths import REV, D10, TEST_ROOMS, HELD_OUT, CLASSIFIER, FOLD_MODEL  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# the law
T_FRAMES, N_IDLE = 200, 50
CORR = (T_FRAMES / (T_FRAMES - 1)) / (N_IDLE / (N_IDLE - 1))   # bias of the two variance estimators in S: S_idle = 1 exactly
SNRB_MIN = 1e-3                                                 # gamma <= 0 (body not observable) is mapped to the floor
N_CLASSES = 6
FLOOR = 2.0 / N_CLASSES


def corr(n_idle=N_IDLE, t_frames=T_FRAMES):
    return (t_frames / (t_frames - 1)) / (n_idle / (n_idle - 1))


def snr_body(S):
    """gamma from the raw S of the indicator files."""
    return np.clip(np.asarray(S, float) * CORR - 1.0, SNRB_MIN, None)


def s_of_gamma(gamma):
    """inverse of snr_body: the raw S that gives this gamma (used to evaluate g on a gamma grid)."""
    return (np.asarray(gamma, float) + 1.0) / CORR


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def g_eval(S, p):
    """accuracy predicted from the raw S with parameters p (x0, beta, Amax, floor, optional offset = delta)."""
    x = np.log10(snr_body(S))
    F = p.get('floor', FLOOR)
    return np.clip(F + (p['Amax'] - F) * _sig(p['beta'] * (x - p['x0'])) + p.get('offset', 0.0), 0.0, 1.0)


def predict(S, snr_link_db, p):
    """eq. (7): g applied to the SSNR with the link budget of the position, plus the level delta in p."""
    gamma_lb = snr_body(S) * 10 ** ((np.asarray(snr_link_db, float) - 18.0) / 10)
    return g_eval(s_of_gamma(gamma_lb), p)


def s_lb(S, snr_link_db):
    """raw S equivalent to the SSNR with the link budget (so that g_eval(s_lb(S, snr), p) == predict(S, snr, p))."""
    return s_of_gamma(snr_body(S) * 10 ** ((np.asarray(snr_link_db, float) - 18.0) / 10))


def g_inv(acc, p):
    """smallest raw S that gives accuracy acc (0 below the floor, inf at or above A_max)."""
    F = p.get('floor', FLOOR)
    if acc >= p['Amax']:
        return np.inf
    if acc <= F:
        return 0.0
    r = (p['Amax'] - F) / (acc - F) - 1.0
    return float((1.0 + 10 ** (p['x0'] - np.log(r) / p['beta'])) / CORR)


def describe(p):
    return f"half rise {p['snrb0_db']:+.1f} dB, slope {p['beta']:.2f}/decade, A_max {p['Amax']:.3f}, floor {p.get('floor', FLOOR):.2f}" + (f", level {100*p['offset']:+.1f}" if p.get('offset') else '')


def fit(S, A, n_test=None, n_classes=N_CLASSES, floor=None):
    """least-squares fit of eq. (5) to (S, accuracy) pairs, weights sqrt(n_test); returns the parameter dict."""
    F = 2.0 / n_classes if floor is None else floor
    x = np.log10(snr_body(S)); a = np.asarray(A, float)
    w = np.ones_like(a) if n_test is None else np.sqrt(np.asarray(n_test, float))

    def model(xx, x0, b, amax):
        return F + (amax - F) * _sig(b * (xx - x0))
    try:
        popt, _ = curve_fit(model, x, a, p0=[float(np.median(x)), 1.5, min(0.99, max(a.max(), F + 0.05))],
                            sigma=1.0 / w, bounds=([x.min() - 3, 0.05, F + 0.01], [x.max() + 3, 50.0, 1.0]), maxfev=50000)
    except Exception as e:  # noqa: BLE001
        return {'ok': False, 'error': str(e)}
    pred = model(x, *popt)
    return {'ok': True, 'form': 'snrb', 'x0': float(popt[0]), 'snrb0_db': float(10 * popt[0]), 'beta': float(popt[1]),
            'Amax': float(popt[2]), 'floor': float(F), 'A_chance': 1.0 / n_classes, 'S0': float((1 + 10 ** popt[0]) / CORR),
            'rmse': float(np.sqrt(np.mean((a - pred) ** 2))), 'mae': float(np.mean(np.abs(a - pred))), 'Amax_at_bound': bool(popt[2] > 0.995)}


def loro_rmse(df, Scol='S_gm', acol='acc_g2'):
    """leave-one-room-out RMSE: the law is refitted without one room and evaluated on its positions."""
    pred = np.zeros(len(df))
    for room in df.room.unique():
        m = (df.room == room).values
        f = fit(df[Scol][~m], df[acol][~m], n_test=df.n[~m])
        pred[m] = g_eval(df[Scol][m], f)
    return float(np.sqrt(((df[acol].values - pred) ** 2).mean()))


def bootstrap_rooms(df, rng, n_boot, Scol='S_gm', acol='acc_g2'):
    """95% intervals of the parameters from a bootstrap over rooms (positions of one room are not independent)."""
    rooms = df.room.unique(); out = {'snrb0_db': [], 'beta': [], 'Amax': []}
    for _ in range(n_boot):
        pick = rng.choice(rooms, len(rooms), replace=True)
        f = fit(pd.concat([df[df.room == r] for r in pick])[Scol], pd.concat([df[df.room == r] for r in pick])[acol],
                n_test=pd.concat([df[df.room == r] for r in pick]).n)
        if f['ok']:
            for k in out:
                out[k].append(f[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# step 1: shape on R_cal
def build_calibration_table(suffix='_g60w'):
    """The 240 calibration pairs with the link-budget noise: accuracy of the fold classifiers at every position of R_cal
    (results/revision/noise_intervention_lb<suffix>.csv, level 'per_rx') joined to the per-position table of the folds
    (per_rx_g1_g2<suffix>.csv: room, rx, fold, S at 18 dB, geometry). Writes per_rx_g1_g2<suffix>_lb.csv, where S_gm and
    acc_g2 are the values with the link-budget noise (the inputs of the fit)."""
    ni = pd.read_csv(REV / f'noise_intervention_lb{suffix}.csv')
    lb = ni[ni.level == 'per_rx'].set_index(['room', 'rx']); b0 = ni[ni.level == '0.0'].set_index(['room', 'rx'])
    base = pd.read_csv(REV / f'per_rx_g1_g2{suffix}.csv').set_index(['room', 'rx'])
    df = base.join(lb[['S', 'acc_meas', 'added_db', 'acc_pred']].rename(columns={'S': 'S_lb', 'acc_meas': 'acc_g2_lb', 'acc_pred': 'acc_pred_law18'}), how='inner')
    df = df.join(b0[['acc_meas']].rename(columns={'acc_meas': 'acc_g2_0db'}), how='left')
    out = df.reset_index()
    out['S_gm_18db'] = out['S_gm']; out['acc_g2_18db'] = out['acc_g2']
    out['S_gm'] = out['S_lb']; out['S_am'] = out['S_lb']; out['S_min'] = out['S_lb']; out['acc_g2'] = out['acc_g2_lb']
    out = out.drop(columns=[c for c in ('S_gm4',) if c in out])
    out.to_csv(REV / f'per_rx_g1_g2{suffix}_lb.csv', index=False)
    print(f'{len(out)} calibration positions, added noise {out.added_db.min():.1f}..{out.added_db.max():.1f} dB '
          f'(median {out.added_db.median():.1f}); fold accuracy at 18 dB {100*out.acc_g2_0db.mean():.1f} -> with link budget {100*out.acc_g2_lb.mean():.1f}')
    return out


def fit_shape(n_boot=500, seed=0, table=P.CAL_TABLE, out=P.LAW_SHAPE):
    """Fit of eq. (5) on the 240 pairs of R_cal (Fig. 3): parameters, in-sample and LORO RMSE, bootstrap intervals over
    rooms, validity ranges. The bootstrap generator is advanced by the six bootstraps that the original calibration
    script ran before this fit (other descriptors and forms of the law), so that the published intervals are reproduced."""
    df = pd.read_csv(table); rooms = pd.read_csv(P.GENERATOR / 'rooms.csv'); rooms = rooms[rooms.room_id.isin(df.room.unique())]
    rng = np.random.default_rng(seed)
    for _ in range(6 * n_boot):
        rng.choice(df.room.unique(), df.room.nunique(), replace=True)
    f = fit(df.S_gm, df.acc_g2, n_test=df.n)
    f['rmse_loro'] = loro_rmse(df); f['ci95'] = bootstrap_rooms(df, rng, n_boot)
    fam = rooms.shape_realized.fillna('rect')
    res = {'n_classes': N_CLASSES, 'A_chance': 1.0 / N_CLASSES, 'n_positions': int(len(df)), 'n_rooms': int(df.room.nunique()),
           'table': str(table.relative_to(P.ROOT)), 'fits': {'acc_g2|S_gm|snrb': f}, 'default': 'acc_g2|S_gm|snrb', 'CORR': CORR,
           'validity': {'S_gm': [float(df.S_gm.min()), float(df.S_gm.max())], 'Lx': [float(rooms.Lx.min()), float(rooms.Lx.max())],
                        'Ly': [float(rooms.Ly.min()), float(rooms.Ly.max())], 'Lz': [float(rooms.Lz.min()), float(rooms.Lz.max())],
                        'shape_families': sorted(fam.unique().tolist()), 'n_rooms_by_family': fam.value_counts().to_dict()},
           'convention': 'g = F + (Amax-F)/(1+exp(-beta*(log10 gamma - x0))), gamma = S*CORR - 1, F = 2/C'}
    out.write_text(json.dumps(res, indent=1))
    ci = f['ci95']
    print(f"law on {len(df)} positions of {df.room.nunique()} rooms: half rise {f['snrb0_db']:+.1f} dB [{ci['snrb0_db'][0]:+.1f}, {ci['snrb0_db'][1]:+.1f}], "
          f"slope {f['beta']:.2f}/decade [{ci['beta'][0]:.2f}, {ci['beta'][1]:.2f}], A_max {f['Amax']:.3f} [{ci['Amax'][0]:.3f}, {ci['Amax'][1]:.3f}]; "
          f"RMSE in-sample {100*f['rmse']:.2f}, LORO {100*f['rmse_loro']:.2f} points  -> {out.relative_to(P.ROOT)}")
    return res


# ---------------------------------------------------------------------------------------------------------------------
# step 2: level on R_ho
def held_out_table(p, model=CLASSIFIER, fold_model=FOLD_MODEL, grids=HELD_OUT):
    """one row per position of R_ho: S with the link budget, prediction of the shape law, accuracy of f_G (and of fold 0)."""
    rows = []
    for g in grids:
        m = P.load_map(g); full = P.per_position_accuracy(model, g); fold = P.per_position_accuracy(fold_model, g)
        n_of = {int(k): int(v[1]) for k, v in P.load_cm(model, g)['per_group'].items()}
        m['S_lb'] = s_lb(m.S.values, m.snr_link_db.values); m['pred'] = g_eval(m.S_lb.values, p)
        for _, r in m.iterrows():
            rx = int(r.rx)
            if rx in full:
                rows.append(dict(grid=g, rx=rx, S_lb=r.S_lb, pred=r.pred, acc_full=full[rx], n=n_of[rx],
                                 acc_fold=fold[rx] if fold and rx in fold else np.nan))
    d = pd.DataFrame(rows)
    d['delta_model'] = d.acc_full - d.acc_fold; d['err_fold'] = d.pred - d.acc_fold; d['err_full'] = d.pred - d.acc_full
    d['room_id'] = d.grid.map(P.room_id)
    return d


def estimate_level(n_boot=2000, seed=0, shape=P.LAW_SHAPE, out=P.LAW):
    """delta of eq. (6): mean over the five held-out rooms (one room, one vote) of the mean difference between the
    accuracy of f_G and the shape law; bootstrap over rooms and leave-one-room-out of the five rooms. Writes the predictor
    of the paper (shape + delta) and the per-position table of R_ho."""
    Ps = json.loads(shape.read_text()); p = Ps['fits'][Ps['default']]
    tr = held_out_table(p)
    tr.to_csv(P.LEVEL_TABLE, index=False, float_format='%.5f')
    rb = tr.groupby('room_id').apply(lambda d: float((d.acc_full - d.pred).mean()), include_groups=False); rids = list(rb.index)
    off = float(rb.mean()); rng = np.random.default_rng(seed)
    boot = [float(rb.values[rng.integers(0, len(rb), len(rb))].mean()) for _ in range(n_boot)]
    errs = []
    for r in rids:                                    # leave-one-room-out among the held-out rooms
        q = dict(p); q['offset'] = float(rb.drop(r).mean()); tst = tr[tr.room_id == r]
        errs.append(g_eval(tst.S_lb.values, q) - tst.acc_full.values)
    e = 100 * np.concatenate(errs)
    loro = dict(n=int(len(e)), bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), within10=float((np.abs(e) <= 10).mean()))
    q = dict(p); q.update(offset=off, remedy='offset_rooms', offset_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                          offset_rooms={r: float(v) for r, v in rb.items()})
    Pf = dict(Ps); Pf['fits'] = dict(Ps['fits']); Pf['fits'][Ps['default']] = q
    Pf['transfer'] = dict(rooms=list(tr.grid.unique()), n=int(len(tr)), remedy='offset_rooms', delta_model=float(tr.delta_model.mean()),
                          loro=loro, source=shape.name)
    out.write_text(json.dumps(Pf, indent=1))
    refit = fit(tr.S_lb.values, tr.acc_full.values, n_test=tr.n.values)
    print(f"level delta = {100*off:+.2f} points (rooms: " + ', '.join(f'{r} {100*v:+.1f}' for r, v in rb.items()) +
          f"), 95% interval [{100*q['offset_ci95'][0]:+.1f}, {100*q['offset_ci95'][1]:+.1f}], standard error {100*rb.std(ddof=1)/np.sqrt(len(rb)):.1f}; "
          f"LORO among the held-out rooms: bias {loro['bias']:+.1f}, RMSE {loro['rmse']:.1f}")
    print(f"law refitted on the {len(tr)} positions of R_ho: half rise {refit['snrb0_db']:+.1f} dB, slope {refit['beta']:.2f}, A_max {refit['Amax']:.3f}  -> {out.relative_to(P.ROOT)}")
    return Pf


# ---------------------------------------------------------------------------------------------------------------------
# baselines: the same two steps for the link SNR and the free-space SSNR (Sec. V-C)
F_BASE = 2.0 / N_CLASSES


def g_base(x, x0, beta, amax):
    """eq. (5) on a generic indicator x (already in log10 units)."""
    return F_BASE + (amax - F_BASE) / (1 + np.exp(-beta * (x - x0)))


def fit_base(x, y):
    lo = [x.min() - 3, 0.05, F_BASE + 0.01]; hi = [x.max() + 3, 50, 1.0]
    p0 = [float(np.median(x)), 1.0, min(0.95, max(F_BASE + 0.02, y.max()))]
    try:
        p, _ = curve_fit(g_base, x, y, p0=p0, bounds=(lo, hi), maxfev=20000)
    except RuntimeError:
        p = np.array(p0)
    return p


def analytic_ssnr(tx, cell, rx_xy, z_rx=1.0):
    """free-space SSNR: mean over the activity cell (0.25 m grid, z = 0.5/1.0/1.5 m) of 1/(d_BS,body * d_body,Rx)^2."""
    x0, x1, y0, y1 = cell
    xs = np.arange(x0 + 0.125, x1, 0.25); ys = np.arange(y0 + 0.125, y1, 0.25)
    X, Y, Z = np.meshgrid(xs, ys, [0.5, 1.0, 1.5], indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    d1 = np.linalg.norm(pts - np.asarray(tx, float), axis=1)
    d2 = np.linalg.norm(pts - np.array([rx_xy[0], rx_xy[1], z_rx]), axis=1)
    return float(np.mean(1.0 / (d1 * d2) ** 2))


def baselines(seed=0, n_boot=2000):
    """Step 1 for the baselines (leave-one-room-out on the 240 calibration positions, fit on all 60 rooms) and step 2
    (their delta on R_ho, one room one vote). Writes results/d10/law_baselines.{csv,json} and baseline_offsets.json."""
    df = pd.read_csv(P.CAL_TABLE); y = df.acc_g2.values.astype(float); rooms = df.room.values
    specs = {r: P.room_spec(r) for r in np.unique(rooms)}
    snr_link = 18.0 - df.added_db.values
    ssnr = np.array([analytic_ssnr(specs[r]['tx'], specs[r]['activity_cell'], (x, yy)) for r, x, yy in zip(rooms, df.x, df.y)])
    inputs = {'link': snr_link / 10.0, 'analytic': np.log10(ssnr * 10 ** (-df.added_db.values / 10)), 'twin': np.log10(snr_body(df.S_gm.values))}
    rows, fits = [], {}
    pred = np.empty_like(y)
    for r in np.unique(rooms):
        m = rooms == r; pred[m] = y[~m].mean()
    rmse_c = 100 * np.sqrt(np.mean((pred - y) ** 2))
    rows.append(dict(predictor='const', rmse_loro=rmse_c, spearman_loro=np.nan, skill=0.0, spearman_input=np.nan, bias_loro=100 * np.mean(pred - y), within10=100 * np.mean(np.abs(pred - y) < 0.10)))
    for name, x in inputs.items():
        pred = np.empty_like(y)
        for r in np.unique(rooms):
            m = rooms == r; pf = fit_base(x[~m], y[~m]); pred[m] = g_base(x[m], *pf)
        rmse = 100 * np.sqrt(np.mean((pred - y) ** 2)); pf = fit_base(x, y)
        fits[name] = dict(x0=float(pf[0]), beta=float(pf[1]), Amax=float(pf[2]), F=F_BASE, rmse_in=float(100 * np.sqrt(np.mean((g_base(x, *pf) - y) ** 2))))
        rows.append(dict(predictor=name, rmse_loro=rmse, spearman_loro=stats.spearmanr(pred, y).statistic, skill=1 - (rmse / rmse_c) ** 2,
                         spearman_input=stats.spearmanr(x, y).statistic, bias_loro=100 * np.mean(pred - y), within10=100 * np.mean(np.abs(pred - y) < 0.10)))
    tab = pd.DataFrame(rows); tab.to_csv(D10 / 'law_baselines.csv', index=False, float_format='%.4f')
    P.BASELINE_LAWS.write_text(json.dumps(dict(n_positions=int(len(y)), n_rooms=int(len(np.unique(rooms))), CORR=CORR, fits=fits,
                                               note='fit on all 60 rooms, F + (Amax-F)/(1+exp(-beta (x - x0))), x = log10 of the indicator; link: x = SNR_link/10'), indent=1))
    print('baselines on R_cal (LORO RMSE, Spearman):\n' + tab[['predictor', 'rmse_loro', 'spearman_loro']].to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    # step 2: delta of each baseline on R_ho
    Ps = json.loads(P.LAW_SHAPE.read_text()); p = Ps['fits'][Ps['default']]
    tr = pd.read_csv(P.LEVEL_TABLE); parts = []
    for g in HELD_OUT:
        m = P.load_map(g)[['rx', 'x', 'y', 'S', 'snr_link_db']]; spec = P.room_spec(g)
        d = tr[tr.grid == g].merge(m, on='rx', how='inner')
        d['ssnr_an'] = [analytic_ssnr(spec['tx'], spec['activity_cell'], (x, yv)) for x, yv in zip(d.x, d.y)]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True); d['room'] = d.grid.map(P.room_id); lb = 10 ** ((d.snr_link_db.values - 18) / 10)
    preds = {'link': g_base(d.snr_link_db.values / 10, fits['link']['x0'], fits['link']['beta'], fits['link']['Amax']),
             'analytic': g_base(np.log10(d.ssnr_an.values * lb), fits['analytic']['x0'], fits['analytic']['beta'], fits['analytic']['Amax']),
             'twin': predict(d.S.values, d.snr_link_db.values, p)}
    rng = np.random.default_rng(seed); out = {}
    for name, pr in preds.items():
        per_room = pd.Series(d.acc_full.values - pr).groupby(d.room.values).mean(); rids = list(per_room.index)
        off = float(per_room.mean()); boot = [per_room.values[rng.integers(0, len(rids), len(rids))].mean() for _ in range(n_boot)]
        out[name] = dict(offset=off, ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                         se=float(per_room.std(ddof=1) / np.sqrt(len(rids))), rooms={r: float(v) for r, v in per_room.items()}, n_positions=int(len(d)))
        print(f"  delta {name:9s} {100*off:+.1f} points [{100*out[name]['ci95'][0]:+.1f}, {100*out[name]['ci95'][1]:+.1f}]")
    P.BASELINE_OFFSETS.write_text(json.dumps(dict(estimator='one room one vote on the held-out rooms, bootstrap over rooms', n_boot=n_boot, seed=seed, CORR=CORR, offsets=out), indent=1))
    return tab, out


# ---------------------------------------------------------------------------------------------------------------------
# checks of Sec. VI-B: free floor, ceiling, shape transfer, error by SSNR tercile and by room family, SSNR ranges
def _g5(x, x0, beta, amax, floor):
    return floor + (amax - floor) / (1 + np.exp(-beta * (x - x0)))


def _fit5(x, y):
    p, _ = curve_fit(_g5, x, y, p0=[float(np.median(x)), 1.0, 0.95, F_BASE], bounds=([x.min() - 3, 0.05, 0.5, 0.0], [x.max() + 3, 50, 1.0, 0.8]), maxfev=20000)
    return p


def _loro_generic(x, y, rooms, fitf, gf):
    pred = np.empty_like(y)
    for r in np.unique(rooms):
        m = rooms == r; pred[m] = gf(x[m], *fitf(x[~m], y[~m]))
    return pred


def checks(seed=0):
    """results/d10/law_checks.json: (1) floor left free vs fixed 2/C; (2) A_max refitted on R_ho with a bootstrap over its
    six grids; (3) shape refitted on R_ho against the calibration intervals; (4) LORO error by SSNR tercile and by family."""
    out = {}
    df = pd.read_csv(P.CAL_TABLE); x = np.log10(snr_body(df.S_gm.values)); y = df.acc_g2.values.astype(float); rooms = df.room.values
    Ps = json.loads(P.LAW_SHAPE.read_text()); p = Ps['fits'][Ps['default']]
    p4 = fit_base(x, y); p5 = _fit5(x, y)
    l4 = _loro_generic(x, y, rooms, fit_base, g_base); l5 = _loro_generic(x, y, rooms, _fit5, _g5)
    out['floor'] = dict(fixed_F=F_BASE, free_F=float(p5[3]), free_fit=dict(x0_db=10 * float(p5[0]), beta=float(p5[1]), Amax=float(p5[2])),
                        fixed_fit=dict(x0_db=10 * float(p4[0]), beta=float(p4[1]), Amax=float(p4[2])),
                        rmse_in_fixed=float(100 * np.sqrt(np.mean((g_base(x, *p4) - y) ** 2))), rmse_in_free=float(100 * np.sqrt(np.mean((_g5(x, *p5) - y) ** 2))),
                        rmse_loro_fixed=float(100 * np.sqrt(np.mean((l4 - y) ** 2))), rmse_loro_free=float(100 * np.sqrt(np.mean((l5 - y) ** 2))))
    tr = pd.read_csv(P.LEVEL_TABLE); groups = sorted(tr.grid.unique()); rng = np.random.default_rng(seed)

    def amax_refit(S, A, n):
        Fl = p.get('floor', FLOOR); xx = np.log10(snr_body(S)); w = np.sqrt(n); sig = 1 / (1 + np.exp(-p['beta'] * (xx - p['x0'])))
        r = minimize_scalar(lambda am: float(np.sum((w * (Fl + (am - Fl) * sig - A)) ** 2)), bounds=(Fl + 0.01, 1.0), method='bounded')
        return float(r.x)
    a0 = amax_refit(tr.S_lb.values, tr.acc_full.values, tr.n.values); draws = []
    for _ in range(1000):
        pick = rng.choice(groups, len(groups), replace=True); b = pd.concat([tr[tr.grid == g] for g in pick])
        draws.append(amax_refit(b.S_lb.values, b.acc_full.values, b.n.values))
    draws = np.array(draws)
    out['ceiling'] = dict(groups=groups, n_positions=int(len(tr)), Amax_fold=p['Amax'], Amax_refit=a0,
                          ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], at_bound_frac=float(np.mean(draws >= 0.9999)),
                          mean_acc_full=float(100 * tr.acc_full.mean()), mean_pred_fold_law=float(100 * tr.pred.mean()))
    xt = np.log10(snr_body(tr.S_lb.values)); yt = tr.acc_full.values; pt = fit_base(xt, yt); ci = p.get('ci95', {})
    out['shape_transfer'] = dict(x0_db=10 * float(pt[0]), beta=float(pt[1]), Amax=float(pt[2]), n=int(len(tr)),
                                 fold_fit=dict(x0_db=p['snrb0_db'], beta=p['beta'], Amax=p['Amax']),
                                 fold_ci95=dict(x0_db=ci.get('snrb0_db'), beta=ci.get('beta'), Amax=ci.get('Amax')),
                                 rmse_transfer_fit=float(100 * np.sqrt(np.mean((g_base(xt, *pt) - yt) ** 2))))
    e = 100 * (l4 - y); gdb = 10 * x; ter = pd.qcut(gdb, 3, labels=['low', 'mid', 'high'])
    out['where'] = {'tercile': {str(t): dict(n=int((ter == t).sum()), gamma_db=[float(gdb[ter == t].min()), float(gdb[ter == t].max())],
                                            rmse=float(np.sqrt(np.mean(e[ter == t] ** 2))), bias=float(e[ter == t].mean())) for t in ['low', 'mid', 'high']}}
    fam = np.array(['rect' if int(r[4:]) < 30 else 'extended' for r in rooms])
    out['where']['family'] = {f: dict(n=int((fam == f).sum()), rmse=float(np.sqrt(np.mean(e[fam == f] ** 2))), bias=float(e[fam == f].mean())) for f in ['rect', 'extended']}
    (D10 / 'law_checks.json').write_text(json.dumps(out, indent=1))
    fl, ce, sh = out['floor'], out['ceiling'], out['shape_transfer']
    print(f"floor: fixed {fl['fixed_F']:.3f} -> LORO {fl['rmse_loro_fixed']:.2f}; free F = {fl['free_F']:.2f} -> LORO {fl['rmse_loro_free']:.2f}")
    print(f"ceiling on R_ho: A_max {ce['Amax_refit']:.3f} [{ce['ci95'][0]:.3f}, {ce['ci95'][1]:.3f}], at the bound in {100*ce['at_bound_frac']:.0f}% of the draws")
    print(f"shape on R_ho: half rise {sh['x0_db']:+.1f} dB, slope {sh['beta']:.2f}, A_max {sh['Amax']:.3f} (calibration {sh['fold_fit']['x0_db']:+.1f}, {sh['fold_fit']['beta']:.2f}, {sh['fold_fit']['Amax']:.3f})")
    return out


def ssnr_range():
    """results/d10/ssnr_range.json: SSNR and accuracy ranges in calibration and in the test rooms; RMSE of the law on the
    calibration positions restricted to the SSNR range of the test positions (Sec. VI-B)."""
    db = lambda v: 10 * np.log10(np.clip(np.asarray(v, float), 1e-9, None))

    def pct(v):
        return dict(min=float(np.min(v)), p5=float(np.percentile(v, 5)), p25=float(np.percentile(v, 25)), median=float(np.median(v)),
                    p75=float(np.percentile(v, 75)), p95=float(np.percentile(v, 95)), max=float(np.max(v)), sd=float(np.std(v)), n=int(len(v)))
    p = dict(P.law_params()); p['offset'] = 0.0
    cal = pd.read_csv(P.CAL_TABLE); g_cal = db(snr_body(cal.S_lb.values)); acc_cal = cal.acc_g2_lb.values; pred_cal = g_eval(cal.S_lb.values, p)
    out = {'calibration': dict(gamma_db=pct(g_cal), acc=pct(100 * acc_cal), rmse_fit=float(100 * np.sqrt(np.mean((pred_cal - acc_cal) ** 2))))}
    allg, alla = [], []
    for room, grids in TEST_ROOMS.items():
        m = pd.concat([P.load_map(g) for g in grids], ignore_index=True)
        g = db(snr_body(m.S.values) * 10 ** ((m.snr_link_db.values - 18) / 10)); a = 100 * m.acc_true.values
        allg.append(g); alla.append(a); out[room] = dict(gamma_db=pct(g), acc=pct(a))
    allg = np.concatenate(allg); alla = np.concatenate(alla); out['test_all'] = dict(gamma_db=pct(allg), acc=pct(alla))
    for name, (a, b) in {'test range (min..max)': (allg.min(), allg.max()), 'test range 5-95%': (np.percentile(allg, 5), np.percentile(allg, 95))}.items():
        sel = (g_cal >= a) & (g_cal <= b); e = 100 * (pred_cal[sel] - acc_cal[sel])
        out[f'fit_restricted:{name}'] = dict(lo_db=float(a), hi_db=float(b), n=int(sel.sum()), rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()),
                                            n_below=int((g_cal < a).sum()), rmse_below=float(100 * np.sqrt(np.mean((pred_cal[g_cal < a] - acc_cal[g_cal < a]) ** 2))) if (g_cal < a).any() else None)
    bins = [-40, -20, -15, -10, -5, 0, 5, 20]; cat = pd.cut(g_cal, bins)
    tab = pd.DataFrame(dict(gamma=cat, err=100 * (pred_cal - acc_cal), acc=100 * acc_cal)).groupby('gamma', observed=True).agg(
        n=('err', 'size'), rmse=('err', lambda e: np.sqrt(np.mean(e ** 2))), acc_mean=('acc', 'mean'), acc_sd=('acc', 'std'))
    out['calibration_by_gamma'] = {str(k): dict(n=int(v.n), rmse=float(v.rmse), acc_mean=float(v.acc_mean), acc_sd=float(v.acc_sd)) for k, v in tab.iterrows()}
    (D10 / 'ssnr_range.json').write_text(json.dumps(out, indent=1))
    r = out['fit_restricted:test range (min..max)']
    print(f"calibration SSNR {g_cal.min():.1f}..{g_cal.max():.1f} dB, test rooms {allg.min():.1f}..{allg.max():.1f} dB; "
          f"law RMSE on the {r['n']} calibration positions inside the test range {r['rmse']:.2f} (all 240: {out['calibration']['rmse_fit']:.2f})")
    return out


def run(n_boot=500):
    """step 1 and step 2 of the calibration, the baselines and the checks (level 1, about 5 minutes)."""
    build_calibration_table(); fit_shape(n_boot=n_boot); estimate_level(); baselines(); checks(); ssnr_range()
