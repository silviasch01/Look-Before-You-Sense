#!/usr/bin/env bash
# Esperimenti finali d10 (EXPERIMENTS.md, piano del 17/11/2026). Li lancia Silvia; ogni passo salta cio' che esiste,
# scrive "FALLITO" se non va, i tempi finiscono in log/revision2/timings.csv (nota "d10"), i log in log/d10/.
#   scripts/passi_gpu_d10.sh logits [GPUS]        # B7: noise_intervention con --save-logits sui 6 fold, spezzato per stanze (3 processi)
#   scripts/passi_gpu_d10.sh smoke ENV [GPUS]     # 1 posizione (rx 0) di ENV, poi check; niente npz/compressione
#   scripts/passi_gpu_d10.sh acq ENV [GPUS]       # acquisizione completa di ENV (k = 25, 50 IDLE), poi check
#   scripts/passi_gpu_d10.sh post ENV [GPU]       # npz (+ compressione dei CSV) -> stadi A/B -> G
#   scripts/passi_gpu_d10.sh train [GPU]          # lroom_d10 su pred_lroom_d10train (6000 finestre, come rectroom_g10)
#   scripts/passi_gpu_d10.sh evals [GPU]          # 1a-1e + verita' 3b (eval_cm con --linkgain-ref); LOGIT_BIAS="WALK:+b,RUN:-b" se adottato
#   scripts/passi_gpu_d10.sh predict-d10test      # B8 (solo se il criterio lo richiede): mappa k = 3 su pred_lroom_d10test
#   scripts/passi_gpu_d10.sh night                # B1 -> B2 in catena (GPU 0,1,2)
#   scripts/passi_gpu_d10.sh day-gpu01            # B3 -> B4 (GPU 0,1)
#   scripts/passi_gpu_d10.sh day-gpu2             # post(B1) -> train -> post(B2) -> evals (GPU 2)
# ENV: pred_lroom_d10train, pred_lroom_d10test, pred_rectroom_d10test, pred_ens_030_d10test ... pred_ens_034_d10test
# Mai due acquisizioni insieme (i log dei worker in log/acquisition/ non distinguono la stanza). Non modificare lo script mentre gira.
set -u
cd "$(dirname "$0")/.."
PY="$HOME/miniconda3/envs/sionna/bin/python"
export ACQ_N_STEPS=200 ACQ_RX_ANTENNAS=2 ACQ_FRAME_MS=10
ACTS=FALL,IDLE,JUMP,RUN,STAND,WALK; ACTS_DIR=FALL_IDLE_JUMP_RUN_STAND_WALK
NVME=${NVME:-/mnt/nvme0n1/silvia/revision2}
TIM=log/revision2/timings.csv; LOG=log/d10; mkdir -p "$LOG" results/d10 figs/d10
MIN_FREE_GB=${MIN_FREE_GB:-300}
ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(ts) $*"; }
timed() { local step=$1 item=$2 g=$3 note=$4; shift 4; local t0=$(date +%s); "$@"; local rc=$?
          echo "$(ts),$step,$item,$(( $(date +%s) - t0 )),$rc,\"$g\",\"$note\"" >> "$TIM"; return $rc; }
ds_of() { echo "dataset_${1}_grid_noris_rndmot"; }
free_gb() { df -BG --output=avail /mnt/nvme0n1 | tail -1 | tr -dc '0-9'; }
nvme_tag() { for sub in models figs; do [ -e "$sub/$1" ] || { mkdir -p "$NVME/$sub/$1" && ln -s "$NVME/$sub/$1" "$sub/$1"; }; done; }

check() {   # ENV [RX...]: per ogni rx attesa tutti i file H_activity_v{0..24}[_a1] (IDLE v0..49) presenti e non troncati
    local env=$1; shift; local ds; ds=$(ds_of "$env")
    $PY - "$env" "$ds" "$@" <<'PYEOF'
import json, sys
from pathlib import Path
env, ds, rxs = sys.argv[1], sys.argv[2], [int(r) for r in sys.argv[3:]]
spec = json.load(open(f'indoor_envs/ensemble/{env}/room_spec.json')); n_rx = len(spec['rx'])
rxs = rxs or list(range(n_rx))
root = Path('dataset') / ds; MIN = 200 * 1272 * 18   # frame x sottoportanti x ~18 byte per campione (csv); ~4.6 MB
acts = {'IDLE': ('furnished_idle', 50), 'FALL': ('fall_furnished', 25), 'JUMP': ('jump_furnished', 25),
        'RUN': ('run_furnished', 25), 'STAND': ('stand_furnished', 25), 'WALK': ('walk_furnished', 25)}
missing, short, ok = [], [], 0
for r in rxs:
    for act, (d, n) in acts.items():
        for v in range(n):
            for ant in ('', '_a1'):
                cands = [root / d / f'rx{r}' / f'H_activity_v{v}{ant}.csv', root / d / f'rx{r}' / f'H_activity_v{v}{ant}.csv.gz']
                f = next((c for c in cands if c.exists()), None)
                if f is None: missing.append(f'rx{r}/{d}/v{v}{ant}'); continue
                sz = f.stat().st_size
                if (f.suffix == '.csv' and sz < MIN) or (f.suffix == '.gz' and sz < MIN // 8): short.append(str(f)); continue
                ok += 1
print(f'{env}: {len(rxs)} rx attese ({n_rx} nello spec): {ok} file ok, {len(missing)} mancanti, {len(short)} troncati')
if short:
    bk = Path('backup/d10_truncated'); bk.mkdir(parents=True, exist_ok=True)
    for f in short:
        p = Path(f); p.rename(bk / f'{ds}__{p.parent.parent.name}__{p.parent.name}__{p.name}')
    print(f'  troncati spostati in {bk}/: rilanciare acq (riprende)')
sys.exit(0 if not missing and not short else 1)
PYEOF
}

acq() {     # ENV [GPUS] [--rx LIST]: acquisizione (riprende da sola i file mancanti)
    local env=$1 gpus=${2:-0,1,2}; shift; shift || true; local ds; ds=$(ds_of "$env")
    [ -f "indoor_envs/ensemble/$env/room_spec.json" ] || { log "$env: spec assente"; return 1; }
    [ -f "dataset/$ds/dataset_har_activity.npz" ] && { log "$env: npz presente, salto"; return 0; }
    [ "$(free_gb)" -ge "$MIN_FREE_GB" ] || { log "$env: solo $(free_gb) GB liberi su /mnt/nvme0n1 (< $MIN_FREE_GB), mi fermo"; return 1; }
    pgrep -f "run_acquisition_parallel_v2.py" >/dev/null && { log "$env: un'altra acquisizione e' in corso, mi fermo"; return 1; }
    log "$env: acquisizione (k = 25, 50 IDLE, 2 antenne, 10 ms) su GPU $gpus $*"
    timed acquire "${env}" "$gpus" "d10" \
        $PY src/run_acquisition_parallel_v2.py --sim --dataset-version v3 --no-ris --random-motion --activities "$ACTS" \
            --frame-ms 10 --n-steps 200 --rx-antennas 2 --max-variants 25 --allow-standard-names \
            --gpus "$gpus" --jobs-per-gpu 3 --scene-env "$env" "$@" > "$LOG/acq_${env}.log" 2>&1 \
        || log "$env: acquisizione FALLITA ($LOG/acq_${env}.log)"
}

post() {    # ENV [GPU]: npz + compressione -> stadi A/B -> G
    local env=$1 gpu=${2:-2}; local ds; ds=$(ds_of "$env")
    [ -d "dataset/$ds" ] || { log "$env: dataset assente"; return 1; }
    if [ ! -f "dataset/$ds/dataset_har_activity.npz" ]; then
        check "$env" || { log "$env: dataset incompleto, niente npz"; return 1; }
        timed npz "$env" "" "d10" $PY src/generate_npz_datasets.py --dataset "$ds" --variants activity --n-steps 200 --antennas 2 \
            --compress-csv > "$LOG/npz_${env}.log" 2>&1 || { log "$env: npz FALLITO ($LOG/npz_${env}.log)"; return 1; }
    fi
    [ -f "results/sp_indicator/$ds/energies.csv" ] || CUDA_VISIBLE_DEVICES=$gpu timed sp_indicator "$env" "$gpu" "d10" \
        $PY src/sp_indicator_analysis.py --dataset "$ds" --stages AB > "$LOG/sp_${env}.log" 2>&1 || log "$env: stadi A/B FALLITI ($LOG/sp_${env}.log)"
    [ -f "results/sp_indicator/$ds/linkgain.csv" ] || CUDA_VISIBLE_DEVICES=$gpu timed stage_g "$env" "$gpu" "d10" \
        $PY src/sp_indicator_analysis.py --dataset "$ds" --stages G > "$LOG/g_${env}.log" 2>&1 || log "$env: stadio G FALLITO ($LOG/g_${env}.log)"
    log "$env: post fatto ($(du -sh "dataset/$ds" 2>/dev/null | cut -f1); npz $( [ -f dataset/$ds/dataset_har_activity.npz ] && echo ok || echo ASSENTE ), energies $( [ -f results/sp_indicator/$ds/energies.csv ] && echo ok || echo ASSENTE ), linkgain $( [ -f results/sp_indicator/$ds/linkgain.csv ] && echo ok || echo ASSENTE ))"
}

evalcm() {  # MODELLO ENV NOME_USCITA GPU REF_LINKGAIN [extra eval_cm args] -> results/d10/cm_<NOME>_lb.json
    local model=$1 env=$2 name=$3 gpu=$4 ref=$5; shift 5; local ds; ds=$(ds_of "$env"); [ "$env" = sim ] && ds=dataset_v3_noris_rndmot
    local out="results/d10/cm_${name}.json"
    [ -f "${out%.json}_lb.json" ] && { log "  $name: gia' fatto"; return 0; }
    [ -f "models/$model/$ACTS_DIR/cnn_doppler_sim.pt" ] || { log "  $name: modello $model assente, salto"; return 1; }
    [ -f "dataset/$ds/dataset_har_activity.npz" ] || { log "  $name: npz di $ds assente, salto"; return 1; }
    local lg="results/sp_indicator/$ds/linkgain.csv"; [ -f "$lg" ] || { log "  $name: manca $lg (stadio G), salto"; return 1; }
    [ -f "$ref" ] || { log "  $name: manca il riferimento $ref, salto"; return 1; }
    CUDA_VISIBLE_DEVICES=$gpu timed eval "${name}_lb" "$gpu" "d10" $PY src/eval_cm.py --model "models/$model/$ACTS_DIR/cnn_doppler_sim.pt" \
        --dataset "$ds" --n-steps 200 --linkgain "$lg" --linkgain-ref "$ref" ${LOGIT_BIAS:+--logit-bias "$LOGIT_BIAS"} "$@" --out "$out" \
        > "$LOG/eval_${name}.log" 2>&1 && log "  $name: fatto ($(grep -o 'acc [0-9.]*%' "$LOG/eval_${name}.log" | tail -1))" || log "  $name: FALLITO ($LOG/eval_${name}.log)"
}

REF_L=results/sp_indicator/dataset_pred_lroom_d10train_grid_noris_rndmot/linkgain.csv
REF_T=results/sp_indicator/dataset_v3_noris_rndmot/linkgain.csv
ENS_TEST="pred_ens_030_d10test pred_ens_031_d10test pred_ens_032_d10test pred_ens_033_d10test pred_ens_034_d10test"

case "${1:-}" in
logits)     # B7: 3 processi (20 stanze l'uno) su 3 GPU; uscite results/d10/noise_lb_g60w_logits_p{1,2,3}.{csv,npz}
    GPUS=${2:-0,1,2}; IFS=, read -r g1 g2 g3 <<< "$GPUS"
    LB=results/revision/linkbudget_ensemble_ref18dB_max_g60w.csv
    parts=("$(seq -s, 0 19)" "$(seq -s, 20 29),$(seq -s, 35 44)" "$(seq -s, 45 64)")
    pids=(); i=0
    for g in $g1 $g2 $g3; do
        i=$((i+1)); out=results/d10/noise_lb_g60w_logits_p$i
        [ -f "$out.csv" ] && { log "  parte $i: gia' fatta"; continue; }
        log "  parte $i su GPU $g: stanze ${parts[$((i-1))]}"
        CUDA_VISIBLE_DEVICES=$g timed noise_lb "logits_p$i" "$g" "d10" $PY src/noise_intervention.py --per-rx-db "$LB" --model-suffix _g60w \
            --params results/revision/g_params_g60w.json --calib results/revision/per_rx_g1_g2_g60w.csv --folds-json results/ensemble/folds60.json \
            --rooms "${parts[$((i-1))]}" --save-logits "$out.npz" --out "$out.csv" > "$LOG/noise_logits_p$i.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || log "  un processo dei logit e' FALLITO"; done
    log "LOGITS: fine, $(ls results/d10/noise_lb_g60w_logits_p*.npz 2>/dev/null | wc -l) parti su 3 (ora Claude: confine WALK/RUN su CPU)" ;;
smoke)
    env=$2; gpus=${3:-0,1,2}
    log "SMOKE $env: rx 0 su GPU $gpus"
    acq "$env" "$gpus" --rx 0 && check "$env" 0 && log "SMOKE $env: ok (confronto motion_params e tempi: Claude)" || log "SMOKE $env: FALLITO" ;;
acq)
    acq "$2" "${3:-0,1,2}" && check "$2" && log "ACQ $2: completo" || log "ACQ $2: incompleto o FALLITO (rilanciare: riprende)" ;;
post)
    post "$2" "${3:-2}" ;;
train)
    GPU=${2:-2}; tag=lroom_d10; ds=$(ds_of pred_lroom_d10train)
    [ -f "figs/$tag/$ACTS_DIR/results.json" ] && { log "$tag: results.json presente, salto"; exit 0; }
    [ -f "dataset/$ds/dataset_har_activity.npz" ] || { log "$tag: npz di $ds assente"; exit 1; }
    nvme_tag "$tag"
    log "$tag: training su GPU $GPU (6000 finestre su 71 posizioni, --augment 1, come rectroom_g10)"
    timed train "$tag" "$GPU" "d10 max_train_windows=6000" $PY src/csi_har_benchmark_pt.py --arch cnn --features doppler --activities "$ACTS" \
        --n-steps 200 --max-train-windows 6000 --max-real-windows 1800 --augment 1 --aug-noise-db 30 --gpu "$GPU" --tag "$tag" \
        --dataset-sim "$ds" --dataset-real dataset_v3_noris_rndmot > "$NVME/logs/train_${tag}.log" 2>&1 \
        && { log "$tag: fatto"; grep -h "Best val_acc\|Sim test\|CNN " "$NVME/logs/train_${tag}.log" | tail -3 | sed 's/^/    /'; } \
        || log "$tag: training FALLITO ($NVME/logs/train_${tag}.log)" ;;
evals)
    GPU=${2:-2}; log "EVALS su GPU $GPU ${LOGIT_BIAS:+(logit bias $LOGIT_BIAS)}"
    evalcm rectroom_g10 pred_rectroom_d10test rectroom_g10_on_pred_rectroom_d10test "$GPU" "$REF_T"                                   # 1a
    evalcm lroom_d10 pred_lroom_d10test lroom_d10_on_pred_lroom_d10test "$GPU" "$REF_L"                                       # 1b
    evalcm lroom_d10 pred_lroom_d10train lroom_d10_on_pred_lroom_d10train_holdout "$GPU" "$REF_L" --holdout-from "figs/lroom_d10/$ACTS_DIR/results.json"   # 1b'
    evalcm lroom_d10 pred_lroom_ap2 lroom_d10_on_pred_lroom_ap2_ref71 "$GPU" "$REF_L"                                         # 1b''
    evalcm rectroom_g10 pred_lroom_d10test rectroom_g10_on_pred_lroom_d10test "$GPU" "$REF_L"                                     # 1c
    evalcm rectroom_g10 pred_lroom_ap2 rectroom_g10_on_pred_lroom_ap2_ref71 "$GPU" "$REF_L"
    for m in ens_allw60_g10 ens_allw_g10; do                                                                                  # 1d
        evalcm $m pred_lroom_d10test ${m}_on_pred_lroom_d10test "$GPU" "$REF_L"
        evalcm $m pred_lroom_ap2 ${m}_on_pred_lroom_ap2_ref71 "$GPU" "$REF_L"
    done
    evalcm ens_allw_g10 pred_lroom_d10train ens_allw_g10_on_pred_lroom_d10train "$GPU" "$REF_L"                               # verita' 3b (classificatore del paper, 18/11)
    evalcm ens_allw60_g10 pred_lroom_d10train ens_allw60_g10_on_pred_lroom_d10train "$GPU" "$REF_L"                           # controllo a 60 stanze
    for e in $ENS_TEST; do                                                                                                    # 1e
        n=${e#pred_}; n=${n%_d10test}; ref=results/sp_indicator/dataset_${n}_grid_noris_rndmot/linkgain.csv
        for m in ens_allw60_g10 ens_allw_g10; do evalcm $m "$e" ${m}_on_$e "$GPU" "$ref"; done
    done
    log "EVALS: fine (ora Claude: combine_cm, d10_problem1.py)" ;;
predict-d10test)
    GPUS=${2:-0,1,2}; truth=results/d10/cm_ens_allw_g10_on_pred_lroom_d10test_lb.json
    [ -f results/predict/pred_lroom_d10test/map.csv ] && { log "mappa d10test presente, salto"; exit 0; }
    [ -f "$truth" ] || { log "manca la verita' $truth (evals)"; exit 1; }
    timed predict pred_lroom_d10test "$GPUS" "d10 k=3" $PY src/predict_accuracy.py --scene-env pred_lroom_d10test --variants 3 \
        --params results/revision/g_params_g60w_lbf.json --linkgain-ref "$REF_L" --gpus "$GPUS" --truth "$truth" > "$LOG/predict_pred_lroom_d10test.log" 2>&1 \
        && log "mappa d10test: fatta" || log "mappa d10test: FALLITA" ;;
night)
    acq pred_lroom_d10train "${2:-0,1,2}"; check pred_lroom_d10train || log "B1: incompleto"
    acq pred_lroom_d10test "${2:-0,1,2}"; check pred_lroom_d10test || log "B2: incompleto"
    log "NIGHT: fine" ;;
day-gpu01)
    acq pred_rectroom_d10test "${2:-0,1}"; check pred_rectroom_d10test || log "B3: incompleto"
    for e in $ENS_TEST; do acq "$e" "${2:-0,1}"; check "$e" || log "B4 $e: incompleto"; done
    log "DAY-GPU01: fine" ;;
day-gpu2)
    GPU=${2:-2}
    post pred_lroom_d10train "$GPU"; "$0" train "$GPU"; post pred_lroom_d10test "$GPU"; "$0" evals "$GPU"
    log "DAY-GPU2: fine" ;;
*)
    sed -n 2,13p "$0" ;;
esac
