#!/usr/bin/env bash
# Epoca 2 (4/11/2026): rigenerazione a 10 ms con andatura, 6 classi, 2 antenne; evidenza HAR.
# Prima: scripts/epoch2_switch.sh (radici versionate). Ogni passo e' riprendibile (salta cio' che
# esiste) e cronometrato in log/revision2/timings.csv. Lascia sempre una GPU libera:
# acquisizione su ACQ_GPUS (default 0,1,2), training su TRAIN_GPU (default 1), eval su EVAL_GPU (2).
#
#   scripts/run_epoch2.sh rooms          cartella figs/rooms_ensemble/ (nessun ray tracing)
#   scripts/run_epoch2.sh acquire-ens    35 stanze ens_000..034: ray tracing + npz + S(p)   (~20 h)
#   scripts/run_epoch2.sh acquire-cm     the rectangular room e open space (le due griglie delle matrici)    (~8-10 h)
#   scripts/run_epoch2.sh acquire-lroom  stanza a L (test mai visto)                            (~4.5 h su 3 GPU)
#   scripts/run_epoch2.sh acquire-grids  the rectangular room, open space, L, corridoio, ens_030 densa    (~20 h)
#   scripts/run_epoch2.sh npz-sp         npz e S(p) mancanti (resume)
#   scripts/run_epoch2.sh train-folds    6 fold LORO ens_fold<k>_g10, un fold alla volta       (~15 h)
#   scripts/run_epoch2.sh train-folds-wide  6 fold ens_fold<k>_g10w con 15000 finestre (legge coerente con ens_allw) (~24 h)
# LAW_SUF (default = SUF): suffisso dei fold/legge usati da collect, predict, linkbudget, interventions,
# envelope, numbers; ENS_MODEL (default ens_all): insieme usato come verita' in predict. Per la legge
# calibrata sui fold a 15000 finestre: LAW_SUF=_g10w ENS_MODEL=ens_allw scripts/run_epoch2.sh <passo>
#   scripts/run_epoch2.sh linkbudget-cm  stadio G di the rectangular room e open space (rumore per posizione)   (~10 min)
#   scripts/run_epoch2.sh train-single   rectroom_g10 (CM1, stessa stanza) e osroom_g10 (CM2)  (~3 h)
#   scripts/run_epoch2.sh train-all      ens_all_g10, 30 stanze -> the rectangular room (CM3)            (~3 h)
#   scripts/run_epoch2.sh train-all-wide ens_allw_g10: come train-all ma 15000 finestre (WIDE_MAXW) (~4 h)
#   scripts/run_epoch2.sh eval-cm        i tre modelli sulle altre griglie + tabella g1       (~1 h)
#   scripts/run_epoch2.sh collect        legge, LORO, copertura (fit_g, folds_collect)
#   scripts/run_epoch2.sh predict        mappe predette: 4 griglie + 5 stanze tenute fuori     (~1 h)
#   scripts/run_epoch2.sh linkbudget     stadio G, mappe e validazione con link budget
#   scripts/run_epoch2.sh interventions  rumore 0-30 dB (due modelli e fold), _g10_snr/_ratio/_san (~2 giorni)
#   scripts/run_epoch2.sh planning       analisi di planning e matrici/evidenza/costi
#   scripts/run_epoch2.sh numbers        paper_numbers, tabelle, figure
#   scripts/run_epoch2.sh recalibrate    legge ricalibrata con il rumore del link budget (fold con rumore per posizione, fit_law_lb, mappe)
#   scripts/run_epoch2.sh tolerance      quanto errore e' accettabile (src/tolerance_analysis.py)
#   scripts/run_epoch2.sh envelope       dove la predizione si rompe (src/validity_envelope.py)
set -u
SELF=$(readlink -f "$0")
cd "$(dirname "$0")/.."
if python -c "import sionna, seaborn, torch, sklearn" 2>/dev/null; then PY=python
elif [ -x "$HOME/miniconda3/envs/sionna/bin/python" ]; then PY="$HOME/miniconda3/envs/sionna/bin/python"
else echo "sionna non importabile: conda activate sionna"; exit 1; fi
export ACTS=${ACTS:-FALL,IDLE,JUMP,RUN,STAND,WALK}
ACTS_DIR=$(echo "$ACTS" | tr ',' '\n' | sort | paste -sd_)
NVME=${NVME:-/mnt/nvme0n1/silvia/revision2}
ACQ_GPUS=${ACQ_GPUS:-0,1,2}
TRAIN_GPU=${TRAIN_GPU:-1}
EVAL_GPU=${EVAL_GPU:-2}
JOBS_PER_GPU=${JOBS_PER_GPU:-3}
SUF=_g10
LAW_SUF=${LAW_SUF:-$SUF}        # fold e legge (vedi intestazione)
LAW_PARAMS=${LAW_PARAMS:-results/revision/g_params${LAW_SUF}_lbf.json}   # 12/11 sera: legge del paper = tetto rifittato sul modello completo (calibration_transfer.py); _lb = prima del rifit
LAW_TABLE=${LAW_TABLE:-results/revision/per_rx_g1_g2${LAW_SUF}_lb.csv}   # tabella LORO valutata con rumore LB (fit_law_lb.py); per la legge a 18 dB: per_rx_g1_g2$LAW_SUF.csv   # 12/11: la legge del paper e' quella ricalibrata con il rumore del link budget (fit_law_lb.py); g_params$LAW_SUF.json = legge a 18 dB
ENS_MODEL=${ENS_MODEL:-ens_all} # insieme usato come verita' per posizione in predict
NSTEPS=200
export ACQ_N_STEPS=$NSTEPS ACQ_RX_ANTENNAS=2   # per gli script che leggono i npz (shape check)
MAXW=${MAXW:-6000}          # finestre originali per modello; con --augment 1 diventano 12000 (RAM ~700 GB)
VARIANTS=${VARIANTS:-25}
ACQ="--frame-ms 10 --n-steps $NSTEPS --rx-antennas 2 --max-variants $VARIANTS --allow-standard-names --gpus $ACQ_GPUS --jobs-per-gpu $JOBS_PER_GPU"
# Tutti i modelli con SNR randomizzato (0-30 dB di rumore in piu'): il paper usa solo risultati con link budget,
# e le posizioni lontane stanno a -10/-20 dB di osservabilita'. Niente piu' configurazione "snr" separata.
AUG=${AUG:---augment 1 --aug-noise-db 30}
MAXR=${MAXR:-1800}
TRAIN="--arch cnn --features doppler --activities $ACTS --n-steps $NSTEPS --max-train-windows $MAXW --max-real-windows $MAXR $AUG"
FOLDS=${FOLDS:-results/ensemble/folds.json}     # 13/11: folds60.json per l'insieme a 60 stanze
RECTROOM=dataset_v3_noris_rndmot
OSROOM=dataset_open_space_room_grid_noris_rndmot
LROOM=dataset_pred_lroom_grid_noris_rndmot
GRIDS="sim:$RECTROOM open_space_room:$OSROOM pred_lroom:$LROOM pred_cvroom:dataset_pred_cvroom_grid_noris_rndmot pred_ens_030_dense:dataset_pred_ens_030_dense_grid_noris_rndmot ${EXTRA_GRIDS:-pred_troom:dataset_pred_troom_grid_noris_rndmot pred_lroom_ap2:dataset_pred_lroom_ap2_grid_noris_rndmot}"   # 13/11: + T e L con AP spostato (i passi saltano cio' che manca)
ENS_ROOMS=${ENS_ROOMS:-$(seq -s, 0 29)}          # 13/11: indici delle stanze di training dell'insieme (60: "$(seq -s, 0 29),$(seq -s, 35 64)")
ENS30=$(python3 -c "print(','.join(f'dataset_ens_{int(i):03d}_grid_noris_rndmot' for i in '$ENS_ROOMS'.split(',')))")
mkdir -p "$NVME/logs" "$NVME/models" "$NVME/figs" log/revision2 results/revision
[ -L results/revision ] || { echo "results/revision non e' il symlink a $NVME: prima scripts/epoch2_switch.sh"; exit 1; }
[ -e log/revision2 ] || ln -s "$NVME/logs" log/revision2
LOG=log/revision2/epoch2.log
TIM=log/revision2/timings.csv
[ -f "$TIM" ] || echo "timestamp,step,item,seconds,rc,gpus,note" > "$TIM"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(ts) $*" | tee -a "$LOG"; }
# timed STEP ITEM GPUS NOTE -- comando: cronometra e registra in timings.csv
timed() { local step=$1 item=$2 g=$3 note=$4; shift 4; local t0=$(date +%s); "$@"; local rc=$?
          echo "$(ts),$step,$item,$(( $(date +%s) - t0 )),$rc,\"$g\",\"$note\"" >> "$TIM"; return $rc; }
# tag nuovo: cartelle su nvme, symlink nel progetto (come run_folds.sh)
nvme_tag() { for sub in models figs; do
                 [ -e "$sub/$1" ] || { mkdir -p "$NVME/$sub/$1" && ln -s "$NVME/$sub/$1" "$sub/$1"; }; done; }
rooms_ens() { seq -f 'ens_%03g' ${ROOMS_FROM:-0} ${ROOMS_TO:-34}; }   # 13/11: ROOMS_FROM=35 ROOMS_TO=64 per il blocco 2

acquire_one() {   # NAME DATASET SCENE-ENV-ARGS...
    local name=$1 ds=$2; shift 2
    if [ -f "dataset/$ds/dataset_har_activity.npz" ]; then log "$name: npz presente, salto"; return 0; fi
    log "$name: acquisizione 10 ms / $NSTEPS frame / 2 antenne / $VARIANTS varianti / $ACTS"
    timed acquire "$name" "$ACQ_GPUS" "$ds" \
        $PY src/run_acquisition_parallel_v2.py --sim --dataset-version v3 --no-ris --random-motion \
            --activities "$ACTS" $ACQ "$@" > "$NVME/logs/acq_${name}.log" 2>&1 \
        || { log "$name: acquisizione FALLITA (vedi acq_${name}.log)"; return 1; }
    npz_sp_one "$name" "$ds"
}
npz_sp_one() {    # NAME DATASET
    local name=$1 ds=$2
    [ -d "dataset/$ds" ] || { log "$name: dataset assente"; return 1; }
    if [ ! -f "dataset/$ds/dataset_har_activity.npz" ]; then
        ACQ_N_STEPS=$NSTEPS ACQ_RX_ANTENNAS=2 timed npz "$name" "" "$ds" \
            $PY src/generate_npz_datasets.py --dataset "$ds" --variants activity --n-steps $NSTEPS --antennas 2 \
                --compress-csv > "$NVME/logs/npz_${name}.log" 2>&1 || { log "$name: npz FALLITO"; return 1; }
    fi
    if [ ! -f "results/sp_indicator/$ds/energies.csv" ]; then
        CUDA_VISIBLE_DEVICES=$EVAL_GPU timed sp_indicator "$name" "$EVAL_GPU" "$ds" \
            $PY src/sp_indicator_analysis.py --dataset "$ds" --stages AB > "$NVME/logs/sp_${name}.log" 2>&1 \
            || log "$name: S(p) FALLITO (vedi sp_${name}.log)"
    fi
    log "$name: fatto ($(du -sh "dataset/$ds" 2>/dev/null | cut -f1))"
}
train_one() {     # TAG DATASET-SIM DATASET-REAL [extra...]
    local tag=$1 sim=$2 real=$3; shift 3
    if [ -f "figs/$tag/$ACTS_DIR/results.json" ]; then log "$tag: results.json presente, salto"; return 0; fi
    nvme_tag "$tag"
    log "$tag: training su GPU $TRAIN_GPU (sim: $(echo "$sim" | tr ',' '\n' | wc -l) dataset; real: $real)"
    timed train "$tag" "$TRAIN_GPU" "max_train_windows=$MAXW" \
        $PY src/csi_har_benchmark_pt.py $TRAIN --gpu "$TRAIN_GPU" --tag "$tag" \
            --dataset-sim "$sim" --dataset-real "$real" "$@" > "$NVME/logs/train_${tag}.log" 2>&1 \
        || { log "$tag: training FALLITO (vedi train_${tag}.log)"; return 1; }
    grep -h "zero-shot real\|sim test\]" "$NVME/logs/train_${tag}.log" | tail -2 | sed 's/^/    /'
}

case "${1:-}" in
rooms)
    timed rooms all "" "" $PY scripts/make_rooms_folder.py | tail -3 ;;
acquire-ens)
    for rid in $(rooms_ens); do acquire_one "$rid" "dataset_${rid}_grid_noris_rndmot" --scene-env "$rid"; done
    log "acquire-ens: fine" ;;
acquire-cm)       # prima le due griglie delle matrici di confusione (the rectangular room = stanza mai vista, open space = stanza singola)
    acquire_one rectroom "$RECTROOM"
    acquire_one open_space_room "$OSROOM" --scene-env open_space_room
    log "acquire-cm: fine" ;;
acquire-lroom)    # la stanza a L: stanza di test "mai vista" del paper (pianta non rettangolare, fuori dal generatore)
    acquire_one pred_lroom "$LROOM" --scene-env pred_lroom
    log "acquire-lroom: fine (ora: scripts/run_epoch2.sh train-single per lroom$SUF, poi linkbudget-cm ed eval-cm)" ;;
acquire-grids)
    acquire_one rectroom "$RECTROOM"
    acquire_one open_space_room "$OSROOM" --scene-env open_space_room
    acquire_one pred_lroom "$LROOM" --scene-env pred_lroom
    acquire_one pred_cvroom dataset_pred_cvroom_grid_noris_rndmot --scene-env pred_cvroom
    acquire_one pred_ens_030_dense dataset_pred_ens_030_dense_grid_noris_rndmot --scene-env pred_ens_030_dense
    log "acquire-grids: fine" ;;
npz-sp)
    for rid in $(rooms_ens); do npz_sp_one "$rid" "dataset_${rid}_grid_noris_rndmot"; done
    for g in $GRIDS; do npz_sp_one "${g%%:*}" "${g#*:}"; done ;;
train-folds)
    log "train-folds: 6 fold $SUF, un fold alla volta su GPU $TRAIN_GPU, --max-train-windows $MAXW $AUG"
    SUF=$SUF EXTRA_ARGS="--n-steps $NSTEPS --max-train-windows $MAXW $AUG" GPUS="$TRAIN_GPU" NVME="$NVME" \
        FOLDS_JSON=$FOLDS timed train folds "$TRAIN_GPU" "6 fold sequenziali" scripts/run_folds.sh
    log "train-folds: fine" ;;
train-folds-wide)   # fold LORO con lo stesso budget di ens_allw (15000 finestre): legge coerente con il classificatore usato
    WMAXW=${WIDE_MAXW:-15000}; WSUF=${WIDE_SUF:-${SUF}w}   # 13/11: WIDE_SUF=_g60w per i fold a 60 stanze (FOLDS=folds60.json)
    log "train-folds-wide: fold $WSUF ($FOLDS), un fold alla volta su GPU $TRAIN_GPU, --max-train-windows $WMAXW --max-real-windows 600 $AUG (PRE_CAP_PER_DATASET=${PRE_CAP_PER_DATASET:-0})"
    SUF=$WSUF EXTRA_ARGS="--n-steps $NSTEPS --max-train-windows $WMAXW --max-real-windows 600 $AUG" GPUS="$TRAIN_GPU" NVME="$NVME" \
        FOLDS_JSON=$FOLDS timed train "folds${WSUF}" "$TRAIN_GPU" "fold wide" scripts/run_folds.sh
    log "train-folds-wide: fine (ora: LAW_SUF=$WSUF ENS_MODEL=ens_allw scripts/chain_predict.sh)" ;;
linkbudget-cm)    # stadio G (guadagno di tratta per posizione) delle due griglie delle matrici: serve al rumore per posizione
    for g in "rectroom:$RECTROOM" "open_space_room:$OSROOM" "pred_lroom:$LROOM"; do
        name=${g%%:*}; ds=${g#*:}
        [ -d "dataset/$ds" ] || continue
        [ -f "results/sp_indicator/$ds/linkgain.csv" ] && continue
        CUDA_VISIBLE_DEVICES=$EVAL_GPU timed stage_g "$name" "$EVAL_GPU" "" \
            $PY src/sp_indicator_analysis.py --dataset "$ds" --stages G > "$NVME/logs/stage_g_${name}.log" 2>&1 || log "  $name: stadio G FALLITO"
    done
    log "linkbudget-cm: fine" ;;
train-single)
    train_one rectroom$SUF "$RECTROOM" "$OSROOM"          # CM1: sim_test_detail (stessa stanza); bonus the rectangular room -> open space
    train_one osroom$SUF "$OSROOM" "$RECTROOM"          # CM2: open space -> the rectangular room
    [ -f "dataset/$LROOM/dataset_har_activity.npz" ] && train_one lroom$SUF "$LROOM" "$RECTROOM"   # stessa stanza sulla L (hold-out)
    for g in pred_troom pred_lroom_ap2; do   # 13/11: T e L con AP spostato, se acquisite
        ds="dataset_${g}_grid_noris_rndmot"; [ -f "dataset/$ds/dataset_har_activity.npz" ] && train_one "${g#pred_}$SUF" "$ds" "$RECTROOM"
    done
    log "train-single: fine (ora: scripts/run_epoch2.sh linkbudget-cm && scripts/run_epoch2.sh eval-cm)" ;;
train-all)
    train_one ens_all$SUF "$ENS30" "$RECTROOM"          # CM3: 30 stanze -> the rectangular room
    log "train-all: fine" ;;
train-all-wide)   # insieme SENZA parita' di dati: 15000 finestre (2.5x; ens_all_g10 con 6000 va in overfit), RAM ~600 GB
    MAXW=${WIDE_MAXW:-15000}; MAXR=600
    TRAIN="--arch cnn --features doppler --activities $ACTS --n-steps $NSTEPS --max-train-windows $MAXW --max-real-windows $MAXR $AUG"
    train_one ${ALLW_TAG:-ens_allw$SUF} "$ENS30" "$RECTROOM"   # 13/11: ALLW_TAG=ens_allw60_g10 con ENS_ROOMS a 60 stanze
    log "train-all-wide: fine (ora: EVAL_GPU=.. scripts/run_epoch2.sh eval-cm && ENS=ens_allw python paper/make_cm_evidence.py)" ;;
eval-cm)
    # Matrici con il rumore del link budget per posizione (--linkgain, dallo stadio G). Per il modello
    # "stessa stanza" (rectroom su sim) si valuta solo il suo hold-out del 30 % (--holdout-from).
    for m in rectroom$SUF osroom$SUF lroom$SUF troom$SUF lroom_ap2$SUF ens_all$SUF ens_allw$SUF ${EXTRA_MODELS:-}; do   # 13/11: + T, L ap2, EXTRA_MODELS (es. ens_allw60_g10)
        [ -f "models/$m/$ACTS_DIR/cnn_doppler_sim.pt" ] || { log "  $m: modello assente, salto"; continue; }
        for g in $GRIDS; do
            name=${g%%:*}; ds=${g#*:}
            [ -f "dataset/$ds/dataset_har_activity.npz" ] || continue
            out="results/revision/cm_${m}_on_${name}.json"; [ -f "${out%.json}_lb.json" ] && continue
            lg="results/sp_indicator/$ds/linkgain.csv"; [ -f "$lg" ] || { log "  $name: manca linkgain.csv (stadio G), salto"; continue; }
            hold=""; [ "$m" = "rectroom$SUF" ] && [ "$name" = "sim" ] && hold="--holdout-from figs/$m/$ACTS_DIR/results.json"
            [ "$m" = "osroom$SUF" ] && [ "$name" = "open_space_room" ] && hold="--holdout-from figs/$m/$ACTS_DIR/results.json"
            [ "$m" = "lroom$SUF" ] && [ "$name" = "pred_lroom" ] && hold="--holdout-from figs/$m/$ACTS_DIR/results.json"
            [ "$m" = "troom$SUF" ] && [ "$name" = "pred_troom" ] && hold="--holdout-from figs/$m/$ACTS_DIR/results.json"
            [ "$m" = "lroom_ap2$SUF" ] && [ "$name" = "pred_lroom_ap2" ] && hold="--holdout-from figs/$m/$ACTS_DIR/results.json"
            CUDA_VISIBLE_DEVICES=$EVAL_GPU timed eval "${m}_on_${name}_lb" "$EVAL_GPU" "link budget" \
                $PY src/eval_cm.py --model "models/$m/$ACTS_DIR/cnn_doppler_sim.pt" --dataset "$ds" --n-steps $NSTEPS \
                    --linkgain "$lg" $hold --out "$out" > "$NVME/logs/eval_${m}_on_${name}.log" 2>&1 || log "  $m su $name: FALLITO"
        done
    done
    # E2: i due modelli (stanza singola / insieme) sul the rectangular room con rumore aggiunto 0-30 dB -> gamma per
    # finestra, per le matrici ristrette a gamma < 0 dB (make_observability_evidence.py)
    for m in osroom$SUF ens_all$SUF ens_allw$SUF; do
        [ -f "models/$m/$ACTS_DIR/cnn_doppler_sim.pt" ] || continue
        [ -f "results/revision/cm_${m}_on_sim_n30.json" ] && continue
        CUDA_VISIBLE_DEVICES=$EVAL_GPU timed eval "${m}_on_sim_noise" "$EVAL_GPU" "0-30 dB" \
            $PY src/eval_cm.py --model "models/$m/$ACTS_DIR/cnn_doppler_sim.pt" --dataset "$RECTROOM" --n-steps $NSTEPS \
                --add-noise-db 3,6,9,12,15,18,21,24,27,30 --out "results/revision/cm_${m}_on_sim.json" \
                > "$NVME/logs/eval_${m}_on_sim_noise.log" 2>&1 || log "  $m con rumore: FALLITO"
    done
    # g1 alle 120 posizioni dell'insieme col modello da stanza singola (open space)
    # g1 alle 120 posizioni dell'insieme col modello a stanza singola del paper (training room)
    [ -f results/ensemble/zeroshot_rectroom${SUF}_per_rx.csv ] || CUDA_VISIBLE_DEVICES=$EVAL_GPU timed eval zeroshot_rectroom "$EVAL_GPU" "" \
        $PY src/ensemble_zeroshot.py --tag rectroom$SUF --model "models/rectroom$SUF/$ACTS_DIR/cnn_doppler_sim.pt" \
            --sim "$RECTROOM" > "$NVME/logs/zeroshot_rectroom.log" 2>&1
    log "eval-cm: fine" ;;
collect)
    # 11/11: la tabella g1 e' del modello a stanza singola (rectroom$SUF), non dei fold ($LAW_SUF). Con
    # `SUF=$LAW_SUF G1_TABLE=...${SUF}...` bash espande ${SUF} gia' riassegnato -> cercava zeroshot_rectroom_g10w.
    G1=${G1_TABLE:-results/ensemble/zeroshot_rectroom${SUF}_per_rx.csv}   # 13/11: a 60 stanze zeroshot_rectroom_g10_60_per_rx.csv
    SUF=$LAW_SUF G1_TABLE=$G1 OUT_DIR=results/revision FOLDS_JSON=$FOLDS \
        $PY src/ensemble_folds_collect.py | tail -8
    # 11/11: --n-classes dal numero di classi (pavimento 2/K: con il default 5 il fit usava 0.40 invece di 0.33);
    # --g1-table e' la tabella zero-shot di questa epoca (il default era il file a 140 ms e il fit moriva).
    NCL=$(echo "$ACTS" | tr ',' '\n' | grep -c .)
    $PY src/fit_g.py --table results/revision/per_rx_g1_g2$LAW_SUF.csv --out results/revision/g_params$LAW_SUF.json \
        --n-boot 500 --n-classes "$NCL" --g1-table "$G1" | grep -A3 "forma SNR_body"
    cp results/revision/g_params$LAW_SUF.json results/ensemble/g_params$LAW_SUF.json
    log "collect: fine" ;;
predict)
    for g in $GRIDS; do
        name=${g%%:*}
        [ -f "results/predict/$name/map.csv" ] && [ -z "$PREDICT_FORCE" ] && continue
        # verita' per posizione = insieme (ens_all) valutato sulla griglia con il rumore del link budget (eval-cm)
        truth=""; t="results/revision/cm_${ENS_MODEL}${SUF}_on_${name}_lb.json"; [ -f "$t" ] && truth="--truth $t"
        timed predict "$name" "$ACQ_GPUS" "3 traiettorie per classe" \
            $PY src/predict_accuracy.py --scene-env "$name" --params $LAW_PARAMS \
                --gpus "$ACQ_GPUS" $truth > "$NVME/logs/predict_${name}.log" 2>&1 || log "  predict $name: FALLITO"
    done
    for i in ${TRANSFER_ROOMS:-30 31 32 33 34}; do
        [ -f "results/predict/ens_0$i/map.csv" ] && continue
        timed predict "ens_0$i" "$ACQ_GPUS" "" $PY src/predict_accuracy.py --scene-env "ens_0$i" \
            --params $LAW_PARAMS --gpus "$ACQ_GPUS" > "$NVME/logs/predict_ens_0$i.log" 2>&1 || log "  predict ens_0$i: FALLITO"
    done
    log "predict: fine" ;;
linkbudget)
    for rid in $(rooms_ens); do
        CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY src/sp_indicator_analysis.py --dataset "dataset_${rid}_grid_noris_rndmot" --stages G \
            >> "$NVME/logs/stage_g.log" 2>&1 || log "  $rid: stadio G FALLITO"
    done
    for g in $GRIDS; do CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY src/sp_indicator_analysis.py --dataset "${g#*:}" --stages G >> "$NVME/logs/stage_g.log" 2>&1 || log "  ${g%%:*}: stadio G FALLITO"; done
    { $PY src/link_budget.py --params $LAW_PARAMS --table results/revision/per_rx_g1_g2$LAW_SUF.csv
      $PY src/link_budget.py --params $LAW_PARAMS --table results/revision/per_rx_g1_g2$LAW_SUF.csv --anchor max
      for g in $GRIDS; do $PY src/link_budget.py --params $LAW_PARAMS --map "${g%%:*}" --anchor max; done
    } 2>&1 | tee "$NVME/logs/link_budget.txt" | tail -5
    log "linkbudget: fine" ;;
interventions)
    log "interventions: rumore 0-30 dB sui fold $LAW_SUF"
    [ -f results/revision/noise_intervention$LAW_SUF.csv ] || CUDA_VISIBLE_DEVICES=$EVAL_GPU timed noise folds "$EVAL_GPU" "" \
        $PY src/noise_intervention.py --levels 0,3,6,9,12,15,18,21,24,27,30 --model-suffix $LAW_SUF \
            --params $LAW_PARAMS --calib results/revision/per_rx_g1_g2$LAW_SUF.csv \
            --out results/revision/noise_intervention$LAW_SUF.csv > "$NVME/logs/noise_intervention$LAW_SUF.log" 2>&1
    log "interventions: fold con SNR randomizzato, CSI ratio, SISO sanitizzato (un fold alla volta)"
    for cfg in "${SUF}_snr:--augment 1 --aug-noise-db 30" "${SUF}_ratio:--frontend ratio" "${SUF}_san:--frontend sanitized"; do
        s=${cfg%%:*}; extra=${cfg#*:}
        SUF=$s EXTRA_ARGS="--n-steps $NSTEPS --max-train-windows $MAXW $extra" GPUS="$TRAIN_GPU" NVME="$NVME" \
            FOLDS_JSON=$FOLDS timed train "folds$s" "$TRAIN_GPU" "$extra" scripts/run_folds.sh
    done
    log "interventions: fine" ;;
planning)
    $PY paper/revision_analyses.py > "$NVME/logs/revision_analyses.log" 2>&1 && tail -3 "$NVME/logs/revision_analyses.log"
    $PY paper/make_cm_evidence.py && $PY paper/make_observability_evidence.py && $PY src/cost_accounting.py
    ENS=ens_allw60 $PY paper/make_cm_evidence.py > /dev/null && LAW_SUF=$LAW_SUF PARAMS=$LAW_PARAMS $PY paper/make_law_evidence.py || log "  legge in figura: FALLITO"
    # epoca 2, tutto con link budget: predetta contro misurata + mappe (Sez. 14.1-14.2) e planning (14.4)
    LAW_SUF=$LAW_SUF CUDA_VISIBLE_DEVICES= $PY paper/make_prediction_evidence.py || log "  prediction evidence: FALLITO"
    CUDA_VISIBLE_DEVICES= $PY src/planning_epoch2.py --suffix $LAW_SUF > "$NVME/logs/planning$LAW_SUF.log" 2>&1 && tail -4 "$NVME/logs/planning$LAW_SUF.log" || log "  planning_epoch2: FALLITO"
    log "planning: fine" ;;
recalibrate)      # 12/11: legge calibrata come la si usa (rumore del link budget per posizione sui 6 fold), poi rifit e mappe
    LB=results/revision/linkbudget_ensemble_ref18dB_max${LB_SUF:-}.csv   # 13/11: LB_SUF=_g60w per la tabella a 60 stanze
    [ -f "$LB" ] || $PY src/link_budget.py --params results/revision/g_params$LAW_SUF.json --table results/revision/per_rx_g1_g2$LAW_SUF.csv --anchor max --out-suffix "${LB_SUF:-}"
    [ -f results/revision/noise_intervention_lb$LAW_SUF.csv ] || CUDA_VISIBLE_DEVICES=$EVAL_GPU timed noise_lb folds "$EVAL_GPU" "rumore LB per posizione" \
        $PY src/noise_intervention.py --per-rx-db "$LB" --model-suffix $LAW_SUF --params results/revision/g_params$LAW_SUF.json \
            --calib results/revision/per_rx_g1_g2$LAW_SUF.csv --folds-json $FOLDS --out results/revision/noise_intervention_lb$LAW_SUF.csv > "$NVME/logs/noise_intervention_lb$LAW_SUF.log" 2>&1
    CUDA_VISIBLE_DEVICES= $PY src/fit_law_lb.py --suffix $LAW_SUF --n-boot 500 ${G1_TABLE:+--g1-table $G1_TABLE} | tail -6
    CUDA_VISIBLE_DEVICES= $PY src/compare_laws.py --a $LAW_SUF --b ${LAW_SUF}_lb | tail -9
    CUDA_VISIBLE_DEVICES= $PY src/apply_law_to_maps.py --params $LAW_PARAMS --backup-tag law18$LAW_SUF
    log "recalibrate: fine ($LAW_PARAMS); ora tolerance, envelope, planning" ;;
tolerance)        # quanto errore e' accettabile (dopo predict con --truth)
    $PY src/tolerance_analysis.py | tail -6
    log "tolerance: fine" ;;
envelope)         # dove la predizione si rompe (dopo collect, linkbudget, interventions, tolerance)
    $PY src/validity_envelope.py --params $LAW_PARAMS --noise results/revision/noise_intervention$LAW_SUF.csv \
        --impair "results/revision/impairment$LAW_SUF*.csv" --loro $LAW_TABLE --lb-loro results/revision/noise_intervention_lb$LAW_SUF.csv | tail -30
    log "envelope: fine" ;;
numbers)
    $PY src/tolerance_analysis.py > "$NVME/logs/tolerance.log" 2>&1 || log "  tolerance: FALLITO"
    $PY src/validity_envelope.py --params $LAW_PARAMS --noise results/revision/noise_intervention$LAW_SUF.csv \
        --impair "results/revision/impairment$LAW_SUF*.csv" --loro $LAW_TABLE --lb-loro results/revision/noise_intervention_lb$LAW_SUF.csv > "$NVME/logs/envelope.log" 2>&1 || log "  envelope: FALLITO"
    # 12/11: script dell'epoca 2 (i tre a 140 ms restano in paper/, non piu' chiamati)
    CUDA_VISIBLE_DEVICES= $PY paper/paper_numbers_epoch2.py && $PY paper/make_tables_epoch2.py && $PY paper/make_figures_epoch2.py
    log "numbers: fine" ;;
*)
    sed -n 2,20p "$SELF"; exit 1 ;;
esac
