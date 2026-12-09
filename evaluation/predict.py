"""(P2) Prediction of the position-dependent accuracy in the three test rooms (Table IV).

For every position (training grid + test positions: 60 / 127 / 108) the reference is the accuracy of f_G on the 175
windows of the full twin (results/d10/cm_ens_allw_g10_on_<grid>_lb.json). The predictors are
  ours        eq. (7) on the SSNR of the reduced twin (results/predict/<grid>/map.csv: S, SNR_link) with the law of
              results/revision/g_params_g60w_lbf.json (shape + level delta)
  const       the mean accuracy of f_G on the held-out rooms
  link        the link SNR through its own law and level (results/d10/law_baselines.json, baseline_offsets.json)
  analytic    the free-space SSNR, idem; the activity cell is the one of the room's registered grid, for the
              rectangular room the bounding box of the body positions of its trajectories (its grid `sim` predates
              the registration format)
  direct      f_G applied to the 65 windows of the reduced twin (3 trajectories per moving activity + 50 IDLE),
              weighted with the class proportions of the reference; from the stored logits
Metrics per room: bias, RMSE, within-10, Spearman with i.i.d. bootstrap intervals; against the reference without the
three shared trajectories (22 per moving activity + IDLE); paired spatial-block bootstrap of every baseline against ours.
Outputs: results/d10/p2_table.csv (Table IV), p2_table.json, p2_positions_full.csv (one row per position, full precision).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from paths import ACTS, MOVING, N_WINDOWS, N_REF, TEST_ROOMS  # noqa: E402
from law.calibration import CORR, predict as law_predict, g_base, analytic_ssnr  # noqa: E402
from evaluation.common import metrics, paired_block_bootstrap, variant_order, spearman  # noqa: E402

PREDICTORS = ['ours', 'direct', 'const', 'link', 'analytic']
NAMES = {'ours': 'Our approach (ray-traced SSNR)', 'direct': 'Direct estimate', 'const': 'Constant', 'link': 'Link SNR', 'analytic': 'Free-space SSNR'}
# free-space geometry of the rectangular room's grid `sim`: BS and bounding box of the body positions of its trajectories
SIM_TX = (-1.0, 1.89, 1.8)
SIM_CELL = (-2.4479381530084403, 2.0973467621973527, -1.6231907657894487, 1.8036115558982804)


def geometry(grid):
    """(BS position, activity cell x0, x1, y0, y1) used by the free-space SSNR."""
    if grid == 'sim':
        return np.array(SIM_TX), list(SIM_CELL)
    s = P.room_spec(grid); return np.asarray(s['tx'], float), list(s['activity_cell'])


def const_level(model=P.CLASSIFIER):
    """mean accuracy of f_G on the five held-out rooms (test positions of each)."""
    return float(np.mean([P.load_cm(model, f'pred_ens_03{i}_d10test')['acc'] for i in range(5)]))


def window_counts(grid, rxs, model_tag='ens_allw', k=3):
    """per position: correct windows per class in the reference (all 25 / 50), on the 22 trajectories not used by the
    reduced twin (corrx_*), on IDLE windows 26-50 (corr_idle_B), and the direct estimate from the first k."""
    z = np.load(P.D10 / f'logits_{model_tag}_on_{grid}_lb.npz', allow_pickle=True)
    cls = list(z['classes']); ok = z['logits'].argmax(1) == z['true']; rx = z['rx']; true = z['true']; rows = []
    for r in rxs:
        row = {}; direct = 0.0
        for a in ACTS:
            i = np.where((rx == r) & (true == cls.index(a)))[0]; vo = np.argsort(variant_order(len(i)))   # vo[v] = row of trajectory v
            assert len(i) == N_WINDOWS[a], (grid, r, a, len(i))
            row[f'corr_{a.lower()}'] = int(ok[i].sum())
            if a == 'IDLE':
                row['corr_idle_B'] = int(ok[i[vo[25:]]].sum()); direct += N_WINDOWS[a] * ok[i].mean()
            else:
                row[f'corrx_{a.lower()}'] = int(ok[i[vo[k:]]].sum()); direct += N_WINDOWS[a] * ok[i[vo[:k]]].mean()
        row['pred_direct'] = direct / N_REF; rows.append(row)
    return pd.DataFrame(rows)


def positions_table(room, p, B, O, c0, sigma_split=None):
    """one row per position of a test room with the reference, its variants and the five predictions."""
    g_tr, g_te = TEST_ROOMS[room]; tx, cell = geometry(g_tr); parts = []
    for g, st in ((g_tr, 'train'), (g_te, 'test')):
        m = P.load_map(g, with_truth=True); c = window_counts(g, m.rx.values)
        lb = 10 ** ((m.snr_link_db.values - 18) / 10); ss = np.array([analytic_ssnr(tx, cell, (x, y)) for x, y in zip(m.x, m.y)])
        e = pd.read_csv(P.SP / P.dataset_of(g) / 'energies.csv').set_index('rx')
        d = pd.DataFrame(dict(room=room, pos_id=[f'{st}_{int(r):02d}' for r in m.rx], set=st, grid=g, rx=m.rx.values.astype(int), x=m.x.values, y=m.y.values))
        d['acc_ref'] = c[[f'corr_{a.lower()}' for a in ACTS]].sum(axis=1).values / N_REF
        assert np.allclose(d.acc_ref, m.acc_true, atol=1e-9), g
        d['acc_ref_excl'] = (sum(25 * c[f'corrx_{a.lower()}'] / 22 for a in MOVING) + c.corr_idle).values / N_REF
        d['acc_ref_idleB'] = (sum(c[f'corr_{a.lower()}'] for a in MOVING) + 50 * c.corr_idle_B / 25).values / N_REF
        for col in [f'corr_{a.lower()}' for a in ACTS] + [f'corrx_{a.lower()}' for a in MOVING] + ['corr_idle_B']:
            d[col] = c[col].values
        d['S_red'] = m.S.values; d['S_full'] = e.loc[m.rx.values, 'S_gm'].values; d['snr_link_db'] = m.snr_link_db.values
        d['gamma_red'] = (m.S.values * CORR - 1) * lb; d['gamma_full'] = (d.S_full.values * CORR - 1) * lb   # SSNR with the link budget, not clipped
        d['pred_ours'] = law_predict(m.S.values, m.snr_link_db.values, p)
        d['pred_const'] = c0
        d['pred_link'] = np.minimum(1.0, g_base(m.snr_link_db.values / 10, B['link']['x0'], B['link']['beta'], B['link']['Amax']) + O['link']['offset'])
        d['pred_analytic'] = np.minimum(1.0, g_base(np.log10(ss * lb), B['analytic']['x0'], B['analytic']['beta'], B['analytic']['Amax']) + O['analytic']['offset'])
        d['pred_direct'] = c.pred_direct.values
        if sigma_split is not None and (sigma_split.dataset == P.dataset_of(g)).any():   # sigma^2 from IDLE windows 1-25 only
            s = sigma_split[sigma_split.dataset == P.dataset_of(g)].set_index('rx').loc[m.rx.values]
            d['pred_ours_idleA'] = law_predict(m.S.values * s.sigma2_50.values / s.sigma2_A.values, m.snr_link_db.values, p)
            d['sigma2_50'] = s.sigma2_50.values; d['sigma2_idleA'] = s.sigma2_A.values; d['sigma2_idleB'] = s.sigma2_B.values
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def run():
    p = P.law_params(); B = json.loads(P.BASELINE_LAWS.read_text())['fits']; O = json.loads(P.BASELINE_OFFSETS.read_text())['offsets']; c0 = const_level()
    f = P.D10 / 'idle_split_sigma2.csv'; sigma_split = pd.read_csv(f) if f.exists() else None
    pos = pd.concat([positions_table(room, p, B, O, c0, sigma_split) for room in TEST_ROOMS], ignore_index=True)
    pos.to_csv(P.D10 / 'p2_positions_full.csv', index=False, float_format='%.10g')
    rows, out = [], {}
    for room, g in pos.groupby('room', sort=False):
        meas = g.acc_ref.values; xy = g[['x', 'y']].values; out[room] = {}
        for k in PREDICTORS:
            pred = g[f'pred_{k}'].values; r = metrics(pred, meas); r.update(room=room, predictor=k, name=NAMES[k], n=len(g), meas_mean=100 * meas.mean(), pred_mean=100 * pred.mean())
            if k in ('ours', 'direct'):
                r.update({kk + '_rest': vv for kk, vv in metrics(pred, g.acc_ref_excl.values, boot=False).items()})
            if k == 'ours' and 'pred_ours_idleA' in g:
                r.update({kk + '_idle_split': vv for kk, vv in metrics(g.pred_ours_idleA.values, g.acc_ref_idleB.values, boot=False).items()})
            if k != 'ours':
                r.update(paired_block_bootstrap(g.pred_ours.values, pred, meas, xy))
            rows.append(r); out[room][k] = r
    tab = pd.DataFrame(rows)
    tab.to_csv(P.D10 / 'p2_table.csv', index=False, float_format='%.4f')
    (P.D10 / 'p2_table.json').write_text(json.dumps(dict(const_level=c0, law=str(P.LAW.relative_to(P.ROOT)), rooms=out), indent=1))
    print(f'constant predictor = {100*c0:.1f}% (held-out rooms)')
    print('Table IV: bias, RMSE, within-10, Spearman; * = baseline significantly worse than ours (paired 2x2 m block bootstrap)')
    for _, r in tab.iterrows():
        sig_r = '*' if r.get('rmse_worse') is True else ' '; sig_s = '*' if r.get('spearman_worse') is True else ' '
        extra = f"  | vs reference without the shared trajectories: RMSE {r.rmse_rest:.2f} Spearman {r.spearman_rest:.3f}" if r.predictor in ('ours', 'direct') else ''
        print(f"  {r.room:12s} {r['name']:32s} bias {r.bias:+5.1f}  RMSE {r.rmse:4.1f}{sig_r} [{r.rmse_lo:.1f}, {r.rmse_hi:.1f}]  within-10 {r.within10:5.1f}%  "
              f"Spearman {r.spearman:5.2f}{sig_s} [{r.spearman_lo:.2f}, {r.spearman_hi:.2f}]{extra}")
    return tab, pos


if __name__ == '__main__':
    run()
