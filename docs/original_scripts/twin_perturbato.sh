#!/usr/bin/env bash
# 30/11/2026 (revisione, problema 2): test di robustezza del twin "sbagliato" sulla stanza L.
# Tre scene perturbate (src/make_perturbed_lroom.py: materiali, arredo assente, BS spostata di 0,3 m), twin ridotto k = 3 sulle
# 127 posizioni della L (griglia 71 + test 56), predizione con la legge e delta del paper, verita' = twin esatto (cm json esistenti).
#   scripts/twin_perturbato.sh scene            # CPU (lancia Claude): scene + registrazione delle 6 griglie (salta se esistono)
#   scripts/twin_perturbato.sh predict 0,1,2    # GPU (lancia Silvia): stadio G + mappa k = 3 per ogni griglia (~5 ore-GPU per perturbazione, 15 in tutto)
#   scripts/twin_perturbato.sh eval             # CPU (lancia Claude): p2_maps sulle griglie perturbate + p2_perturbed.py
# Ogni passo salta cio' che esiste e scrive FALLITO nel log. Log: log/d10/twin_perturbato.out. Mai due acquisizioni insieme.
set -u; cd "$(dirname "$0")/.."
PY="$HOME/miniconda3/envs/sionna/bin/python"; LOG=log/d10/twin_perturbato.out; TIM=log/revision2/timings.csv; mkdir -p log/d10
export ACQ_N_STEPS=200 ACQ_RX_ANTENNAS=2 ACQ_FRAME_MS=10
PARAMS=results/revision/g_params_g60w_lbf.json
REF_L=results/sp_indicator/dataset_pred_lroom_d10train_grid_noris_rndmot/linkgain.csv   # ancora della L, come per le mappe della Tab. V
KINDS="mat furn bs"; GRIDS="d10train d10test"
ts() { date '+%Y-%m-%d %H:%M:%S'; }; log() { echo "$(ts) $*" | tee -a "$LOG"; }
timed() { local step=$1 item=$2 g=$3 note=$4; shift 4; local t0=$(date +%s); "$@"; local rc=$?
          echo "$(ts),$step,$item,$(( $(date +%s) - t0 )),$rc,\"$g\",\"$note\"" >> "$TIM"; return $rc; }

case "${1:-}" in
scene)
    log "SCENE: inizio"
    CUDA_VISIBLE_DEVICES= $PY src/make_perturbed_lroom.py --register >> "$LOG" 2>&1 && log "SCENE: fine" || log "SCENE: FALLITO" ;;
predict)
    gpus=${2:-0,1,2}; first=${gpus%%,*}; log "PREDICT: inizio su GPU $gpus"
    for kind in $KINDS; do for grid in $GRIDS; do
        env=pred_lroom_pert_${kind}_${grid}; ds=dataset_${env}_grid_noris_rndmot; truth=results/d10/cm_ens_allw_g10_on_pred_lroom_${grid}_lb.json
        [ -f indoor_envs/ensemble/$env/room_spec.json ] || { log "  $env: non registrata (scene), salto"; continue; }
        if [ -f results/sp_indicator/$ds/linkgain.csv ]; then log "  $env: stadio G presente"; else
            CUDA_VISIBLE_DEVICES=$first timed stage_g "$env" "$first" "pert" $PY -u src/sp_indicator_analysis.py --dataset "$ds" --stages G > log/d10/sp_${env}.log 2>&1 \
                && log "  $env: stadio G fatto" || { log "  $env: stadio G FALLITO (log/d10/sp_${env}.log)"; continue; }
        fi
        if [ -f results/predict/$env/map.csv ]; then log "  $env: mappa presente, salto"; continue; fi
        [ -f "$truth" ] || { log "  $env: manca la verita' $truth, salto"; continue; }
        timed predict "$env" "$gpus" "pert k=3" $PY -u src/predict_accuracy.py --scene-env "$env" --variants 3 --params "$PARAMS" \
            --linkgain-ref "$REF_L" --gpus "$gpus" --truth "$truth" > log/d10/predict_${env}.log 2>&1 \
            && log "  $env: mappa fatta" || log "  $env: mappa FALLITA (log/d10/predict_${env}.log)"
    done; done
    log "PREDICT: fine ($(grep -c FALLIT "$LOG") FALLITO nel log)" ;;
eval)
    log "EVAL: inizio"; grids=""
    for kind in $KINDS; do grids="$grids,pred_lroom_pert_${kind}_d10train+pred_lroom_pert_${kind}_d10test"; done
    CUDA_VISIBLE_DEVICES= $PY -u src/p2_perturbed.py >> "$LOG" 2>&1 && log "EVAL: fine" || log "EVAL: FALLITO" ;;
*) echo "uso: $0 scene | predict [GPUS] | eval"; exit 1 ;;
esac
