"""Full-precision CSVs of the calibration data (companions of results/d10/p2_positions_full.csv written by evaluation.predict):
  results/d10/calib_rcal.csv   the 240 pairs (gamma, accuracy of the fold classifier) of the shape fit, with the room descriptors
  results/d10/calib_rho.csv    the 59 positions of R_ho used for the level delta, with the accuracy of f_G and of its three extra runs
Accuracies as fractions, gamma in linear units (not clipped), floats written with 10 significant digits.
The checks reproduce the numbers of the paper from these files alone."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P  # noqa: E402
from law.calibration import CORR, fit, loro_rmse, g_eval, s_lb  # noqa: E402

FF = '%.10g'


def gamma_raw(S):
    return np.asarray(S, float) * CORR - 1.0


def calibration_pairs():
    d = pd.read_csv(P.CAL_TABLE); rows = []
    for _, r in d.iterrows():
        s = P.room_spec(r.room)
        rows.append(dict(room_id=r.room, family='rect' if int(r.room[4:]) < 30 else 'extended', n_blocks=len(s.get('corner_blocks') or []),
                         n_pillars=len(s.get('pillars') or []), n_part=len(s['partitions']), Lx=s['Lx'], Ly=s['Ly'], Lz=s['Lz'], fold=int(r.fold) + 1,
                         pos_id=int(r.rx), x=r.x, y=r.y, gamma=gamma_raw(r.S_gm), acc_fold=r.acc_g2, n_windows=175))
    out = pd.DataFrame(rows); out.to_csv(P.D10 / 'calib_rcal.csv', index=False, float_format=FF)
    f = fit(d.S_gm.values, d.acc_g2.values, n_test=d.n.values); rl = loro_rmse(d)
    print(f"calib_rcal.csv: {len(out)} pairs, {out.room_id.nunique()} rooms; refit: half rise {f['snrb0_db']:.2f} dB, slope {f['beta']:.3f}, A_max {f['Amax']:.3f}, LORO {100*rl:.2f}")
    return out


def held_out_positions():
    t = pd.read_csv(P.LEVEL_TABLE); rows = []
    for g, d in t.groupby('grid', sort=False):
        m = P.load_map(g); m['S_lb'] = s_lb(m.S.values, m.snr_link_db.values); m = m.set_index('rx')
        ref = {int(k): v for k, v in P.load_cm(P.CLASSIFIER, g)['per_group'].items()}
        seeds = {s: P.per_position_accuracy(f'{P.CLASSIFIER}_s{s}', g) for s in P.SEEDS}
        for _, r in d.iterrows():
            k = int(r.rx)
            rows.append(dict(room_id=r.room_id, dense=int(g.endswith('_dense')), pos_id=f'{"dense" if g.endswith("_dense") else "gen"}_{k:02d}', x=m.loc[k, 'x'], y=m.loc[k, 'y'],
                             gamma=gamma_raw(m.loc[k, 'S_lb']), acc_fG=ref[k][0], **{f'acc_fG_s{s}': (seeds[s] or {}).get(k, np.nan) for s in P.SEEDS}, n_windows=int(ref[k][1]), S_lb=m.loc[k, 'S_lb']))
    out = pd.DataFrame(rows); out.to_csv(P.D10 / 'calib_rho.csv', index=False, float_format=FF)
    p0 = dict(P.law_params()); p0['offset'] = 0.0; g0 = g_eval(out.S_lb.values, p0)
    per_room = pd.Series(out.acc_fG.values - g0).groupby(out.room_id.values).mean(); f = fit(out.S_lb.values, out.acc_fG.values, n_test=out.n_windows.values)
    print(f"calib_rho.csv: {len(out)} positions; delta {100*per_room.mean():.2f} (rooms " + ', '.join(f'{100*v:.1f}' for v in per_room) + f"); refit: half rise {f['snrb0_db']:.2f} dB, slope {f['beta']:.3f}, A_max {f['Amax']:.3f}")
    return out


def run():
    calibration_pairs(); held_out_positions()


if __name__ == '__main__':
    run()
