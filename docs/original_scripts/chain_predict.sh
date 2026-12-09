#!/usr/bin/env bash
# Catena del problema 2 (6/11/2026): dalle acquisizioni alle mappe predette, alla tolleranza e ai limiti.
# Si lancia UNA volta (nohup ... &) e aspetta da sola i passi precedenti leggendo log/revision2/epoch2.log.
#   ramo A (GPU 0,2): a "acquire-ens: fine"  -> acquire-grids (corridoio, ens_030 densa)
#   ramo B (GPU 1):   a "train-all: fine"    -> train-folds (6 fold LORO, ~15 h)
#   poi, finiti A e B: eval-cm (ens_all sulle griglie nuove = verita'), collect (legge), predict
#   (mappe con --truth), linkbudget, tolerance, planning, noise_intervention (ore), envelope, numbers.
# Ogni passo di run_epoch2.sh e' riprendibile: se la catena muore si rilancia tale e quale.
set -u
cd "$(dirname "$0")/.."
LOG=log/revision2/epoch2.log; OUT=log/revision2/chain_predict.out
say() { echo "$(date '+%F %T') [chain] $*" | tee -a "$OUT"; }
waitfor() { say "aspetto '$1'"; until grep -q "$1" "$LOG"; do sleep 300; done; say "visto '$1'"; }

( waitfor "acquire-ens: fine"; ACQ_GPUS=0,2 scripts/run_epoch2.sh acquire-grids ) &
( waitfor "train-all: fine";   TRAIN_GPU=1 scripts/run_epoch2.sh train-folds ) &
wait
say "acquisizioni e fold finiti"
EVAL_GPU=2 scripts/run_epoch2.sh eval-cm          # ens_all e rectroom sulle griglie nuove (verita' per predict)
scripts/run_epoch2.sh collect
ACQ_GPUS=0,2 scripts/run_epoch2.sh predict
EVAL_GPU=2 scripts/run_epoch2.sh linkbudget
scripts/run_epoch2.sh tolerance
scripts/run_epoch2.sh planning
say "tolerance pronta: paper/figures/tolerance.png, results/revision/tolerance_summary.json"
# rumore 0-30 dB sui fold (solo valutazione, ore): serve alla riga 'SNR mismatch' dell'envelope
CUDA_VISIBLE_DEVICES=2 python src/noise_intervention.py --levels 0,3,6,9,12,15,18,21,24,27,30 --model-suffix ${LAW_SUF:-_g10} \
    --params results/revision/g_params${LAW_SUF:-_g10}.json --calib results/revision/per_rx_g1_g2${LAW_SUF:-_g10}.csv \
    --out results/revision/noise_intervention${LAW_SUF:-_g10}.csv > /mnt/nvme0n1/silvia/revision2/logs/noise_intervention${LAW_SUF:-_g10}.log 2>&1 \
    || say "noise_intervention: FALLITO (envelope senza la riga SNR)"
scripts/run_epoch2.sh envelope
scripts/run_epoch2.sh numbers
say "catena finita: paper/figures/validity.png, paper_numbers, tabelle, figure"
