#!/usr/bin/env bash
# La stanza a T a 1,0 m e il Problema 2 a 1,0 m (piano del 24/11/2026). Li lancia Silvia; ogni passo salta cio' che
# esiste e scrive "FALLITO" se non va. Acquisizione, check e post sono quelli di passi_gpu_d10.sh (generici in ENV).
# Tempi in log/revision2/timings.csv (nota "d10"), log in log/d10/, matrici in results/d10/, mappe in results/predict/.
#   scripts/passi_gpu_troom.sh smoke [GPUS]     # rx 0 di pred_troom_d10train, poi check (confronto motion_params: Claude)
#   scripts/passi_gpu_troom.sh night [GPUS]     # acq pred_troom_d10train (54) -> acq pred_troom_d10test (54), GPU 0,1,2 (~11 h)
#   scripts/passi_gpu_troom.sh post [GPU]       # npz + compressione -> stadi A/B -> G per i due ambienti (~2,5 h)
#   scripts/passi_gpu_troom.sh train [GPU]      # troom_d10 sui 54 punti di train (come lroom_d10, ~2,5 h; niente npz/analisi insieme)
#   scripts/passi_gpu_troom.sh evals [GPU]      # 1b-T, 1b'-T, 1b''-T, 1c-T, 1d-T, 1d-60-T, verita' 3b/P2 della T, verita' rectroom_d10test (~4 h)
#   scripts/passi_gpu_troom.sh logits [GPU]     # valutazioni dell'insieme con --save-logits sulle 5 griglie a 1,0 m (per attivita', P2)
#   scripts/passi_gpu_troom.sh predict [GPUS]   # mappe predette k = 3 sulle 5 griglie a 1,0 m (L train/test, T train/test, training room test) (~16 ore-GPU)
#   scripts/passi_gpu_troom.sh day [GPU]        # post -> train -> evals -> logits sulla stessa GPU
# Mai due acquisizioni insieme. Non modificare lo script mentre gira.
set -u
cd "$(dirname "$0")/.."
PY="$HOME/miniconda3/envs/sionna/bin/python"
D10=scripts/passi_gpu_d10.sh
export ACQ_N_STEPS=200 ACQ_RX_ANTENNAS=2 ACQ_FRAME_MS=10
ACTS=FALL,IDLE,JUMP,RUN,STAND,WALK; ACTS_DIR=FALL_IDLE_JUMP_RUN_STAND_WALK
NVME=${NVME:-/mnt/nvme0n1/silvia/revision2}
TIM=log/revision2/timings.csv; LOG=log/d10; mkdir -p "$LOG" results/d10 figs/d10
ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(ts) $*"; }
timed() { local step=$1 item=$2 g=$3 note=$4; shift 4; local t0=$(date +%s); "$@"; local rc=$?
          echo "$(ts),$step,$item,$(( $(date +%s) - t0 )),$rc,\"$g\",\"$note\"" >> "$TIM"; return $rc; }
ds_of() { echo "dataset_${1}_grid_noris_rndmot"; }
nvme_tag() { for sub in models figs; do [ -e "$sub/$1" ] || { mkdir -p "$NVME/$sub/$1" && ln -s "$NVME/$sub/$1" "$sub/$1"; }; done; }

PARAMS=results/revision/g_params_g60w_lbf.json
REF_L=results/sp_indicator/dataset_pred_lroom_d10train_grid_noris_rndmot/linkgain.csv      # ancora della L (griglia a 1,0 m)
REF_TR=results/sp_indicator/dataset_pred_troom_d10train_grid_noris_rndmot/linkgain.csv     # ancora della T (griglia a 1,0 m)
REF_T=results/sp_indicator/dataset_v3_noris_rndmot/linkgain.csv                            # ancora della training room (36 RX a 1,0 m)

evalcm() {  # MODELLO ENV NOME_USCITA GPU REF_LINKGAIN [extra eval_cm args] -> results/d10/cm_<NOME>_lb.json
    local model=$1 env=$2 name=$3 gpu=$4 ref=$5; shift 5; local ds; ds=$(ds_of "$env"); [ "$env" = sim ] && ds=dataset_v3_noris_rndmot
    local out="results/d10/cm_${name}.json"
    [ -f "${out%.json}_lb.json" ] && { log "  $name: gia' fatto"; return 0; }
    [ -f "models/$model/$ACTS_DIR/cnn_doppler_sim.pt" ] || { log "  $name: modello $model assente, salto"; return 1; }
    [ -f "dataset/$ds/dataset_har_activity.npz" ] || { log "  $name: npz di $ds assente, salto"; return 1; }
    local lg="results/sp_indicator/$ds/linkgain.csv"; [ -f "$lg" ] || { log "  $name: manca $lg (stadio G), salto"; return 1; }
    [ -f "$ref" ] || { log "  $name: manca il riferimento $ref, salto"; return 1; }
    CUDA_VISIBLE_DEVICES=$gpu timed eval "${name}_lb" "$gpu" "d10" $PY src/eval_cm.py --model "models/$model/$ACTS_DIR/cnn_doppler_sim.pt" \
        --dataset "$ds" --n-steps 200 --linkgain "$lg" --linkgain-ref "$ref" "$@" --out "$out" \
        > "$LOG/eval_${name}.log" 2>&1 && log "  $name: fatto ($(grep -o 'acc [0-9.]*%' "$LOG/eval_${name}.log" | tail -1))" || log "  $name: FALLITO ($LOG/eval_${name}.log)"
}

predict_one() {  # ENV GPUS REF_LINKGAIN: mappa predetta k = 3 con la verita' dell'insieme sulla stessa griglia
    local env=$1 gpus=$2 ref=$3; local truth="results/d10/cm_ens_allw_g10_on_${env}_lb.json"
    [ -f "results/predict/$env/map.csv" ] && { log "  $env: mappa presente, salto"; return 0; }
    [ -f "$truth" ] || { log "  $env: manca la verita' $truth (evals), salto"; return 1; }
    [ -f "$ref" ] || { log "  $env: manca il riferimento $ref, salto"; return 1; }
    timed predict "$env" "$gpus" "d10 k=3" $PY src/predict_accuracy.py --scene-env "$env" --variants 3 --params "$PARAMS" \
        --linkgain-ref "$ref" --gpus "$gpus" --truth "$truth" > "$LOG/predict_${env}.log" 2>&1 \
        && log "  $env: mappa fatta" || log "  $env: mappa FALLITA ($LOG/predict_${env}.log)"
}

case "${1:-}" in
smoke)
    "$D10" smoke pred_troom_d10train "${2:-0,1,2}" ;;
night)
    GPUS=${2:-0,1,2}
    "$D10" acq pred_troom_d10train "$GPUS"
    "$D10" acq pred_troom_d10test "$GPUS"
    log "NIGHT T: fine" ;;
post)
    GPU=${2:-2}
    "$D10" post pred_troom_d10train "$GPU"
    "$D10" post pred_troom_d10test "$GPU"
    log "POST T: fine" ;;
train)
    GPU=${2:-2}; tag=troom_d10; ds=$(ds_of pred_troom_d10train)
    [ -f "figs/$tag/$ACTS_DIR/results.json" ] && { log "$tag: results.json presente, salto"; exit 0; }
    [ -f "dataset/$ds/dataset_har_activity.npz" ] || { log "$tag: npz di $ds assente"; exit 1; }
    nvme_tag "$tag"
    log "$tag: training su GPU $GPU (6000 finestre su 54 posizioni, --augment 1, come lroom_d10)"
    timed train "$tag" "$GPU" "d10 max_train_windows=6000" $PY src/csi_har_benchmark_pt.py --arch cnn --features doppler --activities "$ACTS" \
        --n-steps 200 --max-train-windows 6000 --max-real-windows 1800 --augment 1 --aug-noise-db 30 --gpu "$GPU" --tag "$tag" \
        --dataset-sim "$ds" --dataset-real dataset_v3_noris_rndmot > "$NVME/logs/train_${tag}.log" 2>&1 \
        && { log "$tag: fatto"; grep -h "Best val_acc\|Sim test\|CNN " "$NVME/logs/train_${tag}.log" | tail -3 | sed 's/^/    /'; } \
        || log "$tag: training FALLITO ($NVME/logs/train_${tag}.log)" ;;
evals)
    GPU=${2:-2}; log "EVALS T su GPU $GPU"
    evalcm troom_d10 pred_troom_d10test troom_d10_on_pred_troom_d10test "$GPU" "$REF_TR"                                       # 1b-T
    evalcm troom_d10 pred_troom_d10train troom_d10_on_pred_troom_d10train_holdout "$GPU" "$REF_TR" --holdout-from "figs/troom_d10/$ACTS_DIR/results.json"   # 1b'-T
    evalcm troom_d10 pred_troom troom_d10_on_pred_troom_ref54 "$GPU" "$REF_TR"                                                 # 1b''-T (32 vecchie)
    evalcm rectroom_g10 pred_troom_d10test rectroom_g10_on_pred_troom_d10test "$GPU" "$REF_TR"                                     # 1c-T
    evalcm rectroom_g10 pred_troom rectroom_g10_on_pred_troom_ref54 "$GPU" "$REF_TR"
    for m in ens_allw_g10 ens_allw60_g10; do                                                                                  # 1d-T, 1d-60-T
        evalcm $m pred_troom_d10test ${m}_on_pred_troom_d10test "$GPU" "$REF_TR"
        evalcm $m pred_troom ${m}_on_pred_troom_ref54 "$GPU" "$REF_TR"
    done
    evalcm ens_allw_g10 pred_troom_d10train ens_allw_g10_on_pred_troom_d10train "$GPU" "$REF_TR"                               # verita' 3b e P2 (T, griglia)
    evalcm ens_allw_g10 pred_rectroom_d10test ens_allw_g10_on_pred_rectroom_d10test "$GPU" "$REF_T"                                # verita' P2 (training room, 24 nuove)
    log "EVALS T: fine (ora Claude: d10_problem1.py)" ;;
logits)     # valutazioni dell'insieme con i logit per finestra (per attivita' dal twin ridotto: le prime 3 traiettorie), uscite separate
    GPU=${2:-2}; log "LOGITS su GPU $GPU"
    for e in pred_lroom_d10train:$REF_L pred_lroom_d10test:$REF_L pred_troom_d10train:$REF_TR pred_troom_d10test:$REF_TR pred_rectroom_d10test:$REF_T; do
        env=${e%%:*}; ref=${e#*:}
        evalcm ens_allw_g10 "$env" "ens_allw_g10_on_${env}_logits" "$GPU" "$ref" --save-logits "results/d10/logits_ens_allw_on_${env}_lb.npz"
    done
    log "LOGITS: fine" ;;
predict)
    GPUS=${2:-0,1,2}; log "PREDICT k = 3 su GPU $GPUS"
    predict_one pred_lroom_d10train "$GPUS" "$REF_L"
    predict_one pred_lroom_d10test "$GPUS" "$REF_L"
    predict_one pred_rectroom_d10test "$GPUS" "$REF_T"
    predict_one pred_troom_d10train "$GPUS" "$REF_TR"
    predict_one pred_troom_d10test "$GPUS" "$REF_TR"
    log "PREDICT: fine (ora Claude: per_activity_histogram.py a 1,0 m)" ;;
day)
    GPU=${2:-2}; "$0" post "$GPU"; "$0" train "$GPU"; "$0" evals "$GPU"; "$0" logits "$GPU"; log "DAY T: fine" ;;
*)
    sed -n 2,13p "$0" ;;
esac
