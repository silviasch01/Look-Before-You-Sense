#!/usr/bin/env bash
# Problema 3 di PROBLEMI_SU_CONFUSION_MATRIX.md (17/11): catena CPU dopo il rilancio di noise_intervention con
# recall per classe (results/revision/noise_intervention_lb_g60w_pc.csv). Lancio: scripts/problema3_cpu.sh
set -u
cd "$(dirname "$0")/.."
PY=/home/silvia/miniconda3/envs/sionna/bin/python
NVME=/mnt/nvme0n1/silvia/revision2
REV=results/revision
NEW=$REV/noise_intervention_lb_g60w_pc.csv
OLD=$REV/noise_intervention_lb_g60w.csv
BK=backup/pre_perclass_17nov; mkdir -p "$BK"
export CUDA_VISIBLE_DEVICES=
log() { echo "[$(date '+%H:%M:%S')] $*"; }
[ -f "$NEW" ] || { log "manca $NEW"; exit 1; }

log "1. controllo: acc_meas del nuovo file uguale a quello del 16/11 (stesso seme)"
$PY - <<PYEOF || exit 1
import pandas as pd, numpy as np
a = pd.read_csv('$OLD').set_index(['room', 'rx', 'level']); b = pd.read_csv('$NEW').set_index(['room', 'rx', 'level'])
j = a[['acc_meas', 'S']].join(b[['acc_meas', 'S']], rsuffix='_new', how='inner')
print(f'righe vecchio {len(a)}, nuovo {len(b)}, in comune {len(j)}')
d = (j.acc_meas - j.acc_meas_new).abs().max(); ds = (j.S - j.S_new).abs().max()
print(f'max |acc_meas - acc_meas_new| = {d:.2e}; max |S - S_new| = {ds:.2e}')
rec = [c for c in b.columns if c.startswith('recall_')]; print('colonne recall:', rec)
assert len(j) == len(a) == len(b) and d < 1e-9 and ds < 1e-6 and len(rec) == 6, 'il nuovo file NON coincide con quello del 16/11: fermarsi'
lb = b.xs('per_rx', level='level')
print('recall medio per classe con rumore LB (240 posizioni):', {c[7:]: round(100 * lb[c].mean(), 1) for c in rec})
PYEOF

log "2. backup e sostituzione"
cp -n "$OLD" "$BK/noise_intervention_lb_g60w.csv"
for f in g_params_g60w_lb.json g_params_g60w_lbf.json per_rx_g1_g2_g60w_lb.csv law_transfer_g60w_lb.json; do [ -f "$REV/$f" ] && cp -n "$REV/$f" "$BK/$f"; done
cp "$NEW" "$OLD"

log "3. fit_law_lb (legge LB + leggi per classe sull'insieme)"
$PY src/fit_law_lb.py --suffix _g60w --n-boot 500 --g1-table results/ensemble/zeroshot_rectroom_g10_60_per_rx.csv > "$NVME/logs/fit_law_lb_g60w_pc.log" 2>&1 \
    && grep -A8 "per classe (recall del modello d'insieme" "$NVME/logs/fit_law_lb_g60w_pc.log" || { log "fit_law_lb FALLITO"; tail -20 "$NVME/logs/fit_law_lb_g60w_pc.log"; exit 1; }

log "4. calibration_transfer (rifit del tetto -> _lbf, come il 16/11)"
$PY src/calibration_transfer.py --suffix _g60w_lb --full ens_allw60_g10 --fold ens_fold0_g60w \
    --transfer ens_030,ens_031,ens_032,ens_033,ens_034,pred_ens_030_dense --dense "" \
    --grids pred_lroom,pred_lroom_ap2,sim,pred_troom,open_space_room,pred_cvroom,pred_ens_030_dense > "$NVME/logs/transfer_g60w_pc.log" 2>&1 \
    && tail -n 4 "$NVME/logs/transfer_g60w_pc.log" || { log "calibration_transfer FALLITO"; exit 1; }

log "5. controllo: la legge del paper (overall) non deve cambiare"
$PY - <<PYEOF || exit 1
import json
a = json.load(open('$BK/g_params_g60w_lbf.json')); b = json.load(open('$REV/g_params_g60w_lbf.json'))
pa, pb = a['fits'][a['default']], b['fits'][b['default']]
for k in ('x0', 'beta', 'Amax'):
    print(f'  {k}: {pa[k]:.6f} -> {pb[k]:.6f}'); assert abs(pa[k] - pb[k]) < 1e-6, k
print('  per_class_ens_snrb:', {c: round(v['snrb0_db'], 1) for c, v in b['per_class_ens_snrb'].items()})
PYEOF

log "6. istogramma e controllo di coerenza"
$PY src/per_activity_histogram.py figs/problemi_cm/istogramma_dopo.png | head -26
CM_MODEL=ens_allw60 CM_SAME_GRID=1 CM_TAG=_dopo $PY src/problemi_cm_figure.py > /dev/null
$PY - <<PYEOF
import pandas as pd
d = pd.read_csv('figs/problemi_cm/confronto_dopo.csv'); d['err'] = d.predicted - d.measured
print(d.pivot(index='act', columns='room', values='err').round(1).to_string())
ov = d[d.act == 'OVERALL'].set_index('room').err.abs()
bad = d[(d.act != 'OVERALL') & (d.act != 'IDLE')]
bad = bad[bad.apply(lambda r: abs(r.err) > ov[r.room] + 3, axis=1)]
print('\nCriterio di chiusura (|err| <= |err overall| + 3 punti):', 'OK' if bad.empty else 'NON soddisfatto per:\n' + bad[['room', 'act', 'predicted', 'measured', 'err']].round(1).to_string(index=False))
PYEOF
log "fine"
