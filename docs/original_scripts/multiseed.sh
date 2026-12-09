#!/usr/bin/env bash
# Multi-seed di f_G (1/12/2026, revisione del paper v2, Sez. VI-B2: "variabilita' tra seed"). Nessun ray tracing nuovo.
# Riaddestra f_G (ens_allw_g10: 30 stanze ens_000..029, 15000 finestre, stessi iperparametri di scripts/run_epoch2.sh
# train-all-wide) con --seed s (torch: inizializzazione e ordine dei batch; split dei dati invariato, 42) -> ens_allw_g10_s<s>.
# Per andare veloci (decisione di Silvia, 1/12): le feature scalate si calcolano UNA volta e si scrivono su disco
# (--features-cache, ~700 GB in /mnt/nvme0n1, X_sim gia' nell'ordine dello split), poi i tre seed si addestrano INSIEME su
# tre GPU leggendo la cache in memmap (page cache condivisa: la RAM basta per una copia sola).
# Poi riclassifica con i nuovi modelli le finestre gia' simulate (eval_cm.py, rumore del link budget come il paper):
#   delta su R_ho: ens_030..034 (4 posizioni ciascuna) + pred_ens_030_dense (39), ancora = max della griglia stessa;
#   riferimento nelle tre stanze di test: sim + pred_rectroom_d10test (ancora training room), pred_lroom_d10{train,test}
#   (ancora L), pred_troom_d10{train,test} (ancora T) -> results/d10/multiseed/cm_ens_allw_g10_s<s>_on_<griglia>_lb.json.
# Analisi (CPU, Claude): src/multiseed_analysis.py.
# Uso (Silvia), in quest'ordine:
#   scripts/multiseed.sh cache            # feature + scaler una volta, ~1 h, ~700 GB di RAM, nessun training
#   scripts/multiseed.sh train [GPUS]     # i 3 seed in parallelo (default GPU 0,1,2), ~3.5 h in tutto
#   scripts/multiseed.sh eval  [GPUS]     # un passaggio per griglia con i 3 modelli, griglie su 3 GPU (default 0,1,2): ~1.5 h in tutto;
#                                         aspetta i modelli non ancora finiti
#   train aspetta da solo done.json della cache (si puo' lanciare mentre 'cache' gira); NOCACHE=1 SEEDS="1" ... train 1 = un seed
#   per volta senza cache, come prima (~4.4 h ciascuno)
# Salta cio' che esiste; FALLITO nel log log/d10/multiseed/multiseed.out.
set -u
cd "$(dirname "$0")/.."
PY=$HOME/miniconda3/envs/sionna/bin/python
export ACTS=${ACTS:-FALL,IDLE,JUMP,RUN,STAND,WALK}; ACTS_DIR=$(echo "$ACTS" | tr ',' '\n' | sort | paste -sd_)
SEEDS=${SEEDS:-1 2 3}
NVME=${NVME:-/mnt/nvme0n1/silvia/revision2}
LOGD=log/d10/multiseed; OUTD=results/d10/multiseed; mkdir -p "$LOGD" "$OUTD"; LOG=$LOGD/multiseed.out
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
ENS30=$(seq -s, -f 'dataset_ens_%03g_grid_noris_rndmot' 0 29)
RECTROOM=dataset_v3_noris_rndmot
TRAIN="--arch cnn --features doppler --activities $ACTS --n-steps 200 --max-train-windows 15000 --max-real-windows 600 --augment 1 --aug-noise-db 30"
REF_L=results/sp_indicator/dataset_pred_lroom_d10train_grid_noris_rndmot/linkgain.csv
REF_TR=results/sp_indicator/dataset_pred_troom_d10train_grid_noris_rndmot/linkgain.csv
REF_T=results/sp_indicator/$RECTROOM/linkgain.csv
# griglia:dataset:riferimento-dell'ancora ("-" = max della griglia stessa)
GRIDS="ens_030:dataset_ens_030_grid_noris_rndmot:- ens_031:dataset_ens_031_grid_noris_rndmot:- ens_032:dataset_ens_032_grid_noris_rndmot:- \
ens_033:dataset_ens_033_grid_noris_rndmot:- ens_034:dataset_ens_034_grid_noris_rndmot:- pred_ens_030_dense:dataset_pred_ens_030_dense_grid_noris_rndmot:- \
sim:$RECTROOM:$REF_T pred_rectroom_d10test:dataset_pred_rectroom_d10test_grid_noris_rndmot:$REF_T \
pred_lroom_d10train:dataset_pred_lroom_d10train_grid_noris_rndmot:$REF_L pred_lroom_d10test:dataset_pred_lroom_d10test_grid_noris_rndmot:$REF_L \
pred_troom_d10train:dataset_pred_troom_d10train_grid_noris_rndmot:$REF_TR pred_troom_d10test:dataset_pred_troom_d10test_grid_noris_rndmot:$REF_TR"
CACHE=${CACHE:-$NVME/features_cache/ens_allw_g10}
nvme_tag() { for sub in models figs; do [ -e "$sub/$1" ] || { mkdir -p "$NVME/$sub/$1" && ln -s "$NVME/$sub/$1" "$sub/$1"; }; done; }
done_file() { echo "figs/$1/$ACTS_DIR/results.json"; }

case "${1:-}" in
cache)
    [ -f "$CACHE/done.json" ] && { log "CACHE: $CACHE gia' scritta, salto"; exit 0; }
    nvme_tag ens_allw_g10_cache; t0=$(date +%s); log "CACHE: calcolo feature e scaler una volta -> $CACHE (~700 GB su disco, ~700 GB di RAM)"
    CUDA_VISIBLE_DEVICES= $PY -u src/csi_har_benchmark_pt.py $TRAIN --tag ens_allw_g10_cache --dataset-sim "$ENS30" --dataset-real "$RECTROOM" \
        --features-cache "$CACHE" --cache-only > "$LOGD/cache.log" 2>&1 \
        && log "CACHE: fatta in $(( ($(date +%s)-t0)/60 )) min ($(du -sh "$CACHE" | cut -f1))" || log "CACHE: FALLITO ($LOGD/cache.log)" ;;
train)
    GPUS=${2:-0,1,2}; log "TRAIN: seed $SEEDS su GPU $GPUS" ; i=0; pids=""
    if [ "${NOCACHE:-0}" = 1 ]; then CACHE=""; log "  NOCACHE=1: ogni seed ricalcola le feature (~700 GB di RAM ciascuno: un seed per volta)"
    else while [ ! -f "$CACHE/done.json" ]; do log "  cache $CACHE non ancora pronta (done.json assente): aspetto 5 min"; sleep 300; done; log "  uso la cache delle feature $CACHE"; fi
    for s in $SEEDS; do
        tag=ens_allw_g10_s$s
        [ -f "$(done_file $tag)" ] && { log "  $tag: results.json presente, salto"; continue; }
        gpu=$(echo "$GPUS" | cut -d, -f$((i % $(echo "$GPUS" | tr ',' '\n' | wc -l) + 1))); i=$((i+1))
        nvme_tag "$tag"; log "  $tag: training (seed $s, 30 stanze, 15000 finestre) su GPU $gpu"
        ( t0=$(date +%s); $PY -u src/csi_har_benchmark_pt.py $TRAIN --gpu "$gpu" --tag "$tag" --dataset-sim "$ENS30" --dataset-real "$RECTROOM" --seed "$s" \
              ${CACHE:+--features-cache "$CACHE"} > "$LOGD/train_$tag.log" 2>&1 \
              && log "  $tag: fatto in $(( ($(date +%s)-t0)/60 )) min ($(grep -h 'sim test\]' "$LOGD/train_$tag.log" | tail -1 | tr -s ' '))" \
              || log "  $tag: FALLITO ($LOGD/train_$tag.log)" ) &
        pids="$pids $!"
        [ -f "$CACHE/done.json" ] || wait $!      # senza cache non c'e' RAM per due training insieme
    done
    wait $pids; log "TRAIN: fine" ;;
eval)
    # 1/12 (veloce): per ogni griglia UN passaggio di eval_cm con tutti i modelli dei seed pronti (feature, scaler e rumore una
    # volta sola, stesse finestre e stesso rumore per tutti), griglie distribuite sulle GPU in parallelo (il costo e' CPU).
    GPUS=${2:-0,1,2}; NG=$(echo "$GPUS" | tr ',' '\n' | wc -l); log "EVAL: seed $SEEDS, un passaggio per griglia, griglie in parallelo su GPU $GPUS"
    tags=""
    for s in $SEEDS; do
        tag=ens_allw_g10_s$s
        while [ ! -f "$(done_file $tag)" ]; do log "  $tag: training non finito, aspetto 10 min"; sleep 600; done
        [ -f "models/$tag/$ACTS_DIR/cnn_doppler_sim.pt" ] && tags="$tags $tag" || log "  $tag: modello assente, salto"
    done
    [ -n "$tags" ] || { log "EVAL: nessun modello"; exit 1; }
    run_grid() {   # GPU spec -> eval_cm con i modelli che non hanno ancora il cm su questa griglia
        local gpu=$1 spec=$2 g rest ds ref models="" outs="" tag out refarg="" t0
        g=${spec%%:*}; rest=${spec#*:}; ds=${rest%%:*}; ref=${rest#*:}
        for tag in $tags; do
            out=$OUTD/cm_${tag}_on_${g}.json; [ -f "${out%.json}_lb.json" ] && continue
            models="$models,models/$tag/$ACTS_DIR/cnn_doppler_sim.pt"; outs="$outs,$out"
        done
        [ -n "$models" ] || { log "  $g: cm presenti per tutti i seed, salto"; return 0; }
        local lg=results/sp_indicator/$ds/linkgain.csv
        [ -f "dataset/$ds/dataset_har_activity.npz" ] && [ -f "$lg" ] || { log "  $g: npz o linkgain assente, salto"; return 1; }
        [ "$ref" != "-" ] && refarg="--linkgain-ref $ref"
        t0=$(date +%s)
        CUDA_VISIBLE_DEVICES=$gpu $PY -u src/eval_cm.py --model "${models#,}" --dataset "$ds" --n-steps 200 --linkgain "$lg" $refarg --out "${outs#,}" \
            > "$LOGD/eval_${g}.log" 2>&1 && log "  $g su GPU $gpu: fatto in $(( ($(date +%s)-t0)/60 )) min ($(grep -o 'acc [0-9.]*%' "$LOGD/eval_${g}.log" | tr '\n' ' '))" \
            || log "  $g su GPU $gpu: FALLITO ($LOGD/eval_${g}.log)"
    }
    i=0; pids=""
    for k in $(seq 1 $NG); do
        gpu=$(echo "$GPUS" | cut -d, -f$k); group=""; j=0
        for spec in $GRIDS; do [ $((j % NG + 1)) -eq $k ] && group="$group $spec"; j=$((j+1)); done
        ( for spec in $group; do run_grid "$gpu" "$spec"; done ) & pids="$pids $!"
    done
    wait $pids; log "EVAL: fine (ora: CUDA_VISIBLE_DEVICES= python src/multiseed_analysis.py)" ;;
*) echo "uso: $0 cache | train [GPUS] | eval [GPUS]"; exit 1 ;;
esac
