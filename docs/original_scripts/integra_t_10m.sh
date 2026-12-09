#!/usr/bin/env bash
# 26/11/2026: integrazione dei risultati della T e delle griglie a 1,0 m a catena finita (solo CPU, lancia Claude).
# Ogni passo salta se gia' fatto e scrive FALLITO se fallisce. Log: log/d10/integra_t_10m.out
set -u; cd "$(dirname "$0")/.."; PY="$HOME/miniconda3/envs/sionna/bin/python"; LOG=log/d10/integra_t_10m.out
log(){ echo "$(date '+%F %T') $*" | tee -a $LOG; }
run(){ log ">> $*"; if CUDA_VISIBLE_DEVICES= "$@" >>$LOG 2>&1; then log "   ok"; else log "   FALLITO: $*"; fi; }
P=results/revision/g_params_g60w_lbf.json
# la verita' della training room (sim) per l'istogramma a 1,0 m sta in results/revision
[ -e results/d10/cm_ens_allw_g10_on_sim_lb.json ] || ln -s ../revision/cm_ens_allw_g10_on_sim_lb.json results/d10/cm_ens_allw_g10_on_sim_lb.json
run $PY src/d10_problem1.py
run $PY src/p1_stats.py
HIST_ROOMS="pred_lroom_d10train+pred_lroom_d10test:L-shaped room;sim+pred_rectroom_d10test:rectangular room;pred_troom_d10train+pred_troom_d10test:T-shaped room" \
  HIST_CM_DIR=results/d10 HIST_LOGITS_DIR=results/d10 run $PY src/per_activity_histogram.py figs/d10/istogramma_d10.png
run $PY src/breakpoint_analysis.py --grids pred_lroom_ap2,pred_troom,sim,pred_lroom_d10train,pred_troom_d10train --params $P --truth-model ens_allw_g10 --out results/d10/breakpoint --figs figs/d10
run $PY src/breakpoint_figure.py
run $PY src/p2_maps.py --grids sim,pred_lroom_ap2,pred_troom,pred_lroom_d10train,pred_lroom_d10test,pred_rectroom_d10test,pred_troom_d10train,pred_troom_d10test
run $PY src/rooms_panel3_figure.py
run $PY src/cost_rev.py
PAPER_LAW=_g60w_lbf run $PY paper/make_figures_epoch2.py
log "INTEGRA T 1,0 m: fine ($(grep -c FALLITO $LOG) FALLITO)"
