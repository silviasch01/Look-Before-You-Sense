#!/usr/bin/env bash
# Ricalibrazione della legge con la correzione di bias a T = 200 frame (25/11/2026, revisione del paper). Tutto su CPU.
# Rifa' in ordine cio' che dipende da CORR (accuracy_law.py): legge a 18 dB, legge con link budget, tetto, mappe,
# scelta di k, punto di rottura, figure. Le valutazioni dei classificatori (cm_*.json) non cambiano. Stato precedente
# in backup/legge_pre_corr_25nov/ e backup/predict_corr_25nov/ (mappe).
#   scripts/ricalibra_legge.sh run          # catena completa (~30-60 min: variants_vs_error legge 30 npz)
#   scripts/ricalibra_legge.sh check-maps   # a catena della T finita: le mappe usano la legge corrente? se no, riapplica
set -u; cd "$(dirname "$0")/.."; PY="$HOME/miniconda3/envs/sionna/bin/python"; export CUDA_VISIBLE_DEVICES=
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
run() { log ">> $*"; "$@" 2>&1 | tail -n 40; [ "${PIPESTATUS[0]}" = 0 ] || log "FALLITO: $*"; }
P=results/revision/g_params_g60w_lbf.json
G1_60=results/ensemble/zeroshot_rectroom_g10_60_per_rx.csv
case "${1:-run}" in
run)
    log "CORR corrente: $($PY -c 'import sys; sys.path.insert(0,"src"); import accuracy_law as l; print(l.CORR, l.T_FRAMES)')"
    run $PY src/fit_g.py --table results/revision/per_rx_g1_g2_g60w.csv --out results/revision/g_params_g60w.json --n-boot 500 --n-classes 6 --g1-table "$G1_60"
    cp results/revision/g_params_g60w.json results/ensemble/g_params_g60w.json
    run $PY src/fit_law_lb.py --suffix _g60w --n-boot 500 --g1-table "$G1_60"
    run $PY src/calibration_transfer.py --suffix _g60w_lb --full ens_allw_g10 --fold ens_fold0_g60w \
        --transfer ens_030,ens_031,ens_032,ens_033,ens_034,pred_ens_030_dense --dense "" \
        --grids pred_lroom,pred_lroom_ap2,sim,pred_troom,open_space_room,pred_cvroom,pred_ens_030_dense
    run $PY src/apply_law_to_maps.py --params $P --truth-model ens_allw_g10 --backup-tag corr_25nov
    run $PY src/variants_vs_error.py --rooms 0-29 --params $P
    run $PY src/k_choice_figure.py
    run $PY src/breakpoint_analysis.py --grids pred_lroom_ap2,pred_troom,sim,pred_lroom_d10train --params $P --truth-model ens_allw_g10 --out results/d10/breakpoint --figs figs/d10
    run $PY src/breakpoint_figure.py
    LAW_SUF=_g60w_lbf TABLE=results/revision/per_rx_g1_g2_g60w_lb.csv run $PY paper/make_law_evidence.py
    run $PY src/law_rooms_figure.py
    run $PY src/rooms_diversity_figure.py
    run $PY src/per_activity_histogram.py figs/problemi_cm/istogramma_dopo.png
    PAPER_LAW=_g60w_lbf run $PY paper/make_figures_epoch2.py
    log "RIEPILOGO legge: $($PY -c "
import json; P=json.load(open('$P')); p=P['fits'][P['default']]
print('mezza salita %.1f dB, beta %.2f, Amax %.3f, RMSE LORO %.1f' % (p['snrb0_db'], p['beta'], p['Amax'], 100*p['rmse_loro']))")"
    log "RICALIBRAZIONE: fine" ;;
finish)   # 25/11, dopo la decisione di Silvia: trasferimento = costante per stanza, poi il resto della catena
    run $PY src/calibration_transfer.py --suffix _g60w_lb --full ens_allw_g10 --fold ens_fold0_g60w --remedy offset_rooms \
        --transfer ens_030,ens_031,ens_032,ens_033,ens_034,pred_ens_030_dense --dense "" \
        --grids pred_lroom,pred_lroom_ap2,sim,pred_troom,open_space_room,pred_cvroom,pred_ens_030_dense
    run $PY src/apply_law_to_maps.py --params $P --truth-model ens_allw_g10 --backup-tag corr_25nov_b
    run $PY src/variants_vs_error.py --rooms 0-29 --params $P
    run $PY src/k_choice_figure.py
    run $PY src/breakpoint_analysis.py --grids pred_lroom_ap2,pred_troom,sim,pred_lroom_d10train --params $P --truth-model ens_allw_g10 --out results/d10/breakpoint --figs figs/d10
    run $PY src/breakpoint_figure.py
    LAW_SUF=_g60w_lbf TABLE=results/revision/per_rx_g1_g2_g60w_lb.csv run $PY paper/make_law_evidence.py
    run $PY src/law_rooms_figure.py
    run $PY src/rooms_diversity_figure.py
    run $PY src/per_activity_histogram.py figs/problemi_cm/istogramma_dopo.png
    PAPER_LAW=_g60w_lbf run $PY paper/make_figures_epoch2.py
    run $PY src/p2_maps.py
    run $PY src/law_checks.py
    log "RIEPILOGO legge: $($PY -c "
import json; P=json.load(open('$P')); p=P['fits'][P['default']]
print('mezza salita %.1f dB, beta %.2f, Amax %.3f, offset %+.1f, RMSE LORO %.1f' % (p['snrb0_db'], p['beta'], p['Amax'], 100*p.get('offset',0), 100*p['rmse_loro']))")"
    log "RICALIBRAZIONE (finish): fine" ;;
check-maps)
    $PY - <<'EOF'
import json, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, 'src'); from accuracy_law import CORR, g_eval, snr_body
P = json.load(open('results/revision/g_params_g60w_lbf.json')); p = P['fits'][P['default']]; bad = []
for f in sorted(Path('results/predict').glob('*/map.csv')):
    m = pd.read_csv(f)
    if 'snr_link_db' not in m: continue
    new = g_eval((1 + snr_body(m.S.values) * 10 ** ((m.snr_link_db.values - 18) / 10)) / CORR, p)
    d = np.nanmax(np.abs(new - m.acc_pred_lb.values)) * 100
    print(f'  {f.parent.name:28s} {len(m):3d} posizioni, scarto massimo dalla legge corrente {d:.3f} punti' + ('  <- DA RIAPPLICARE' if d > 0.05 else ''))
    if d > 0.05: bad.append(f.parent.name)
print('DA RIAPPLICARE:', ','.join(bad) if bad else 'nessuna')
if bad:
    import subprocess; subprocess.run([sys.executable, 'src/apply_law_to_maps.py', '--params', 'results/revision/g_params_g60w_lbf.json', '--truth-model', 'ens_allw_g10', '--backup-tag', 'checkmaps_' + __import__('datetime').date.today().strftime('%d%b'), '--grids', ','.join(bad)])
EOF
    ;;
*) sed -n 2,7p "$0" ;;
esac
