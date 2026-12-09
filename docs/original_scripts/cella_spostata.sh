#!/usr/bin/env bash
# Twin con la cella di attivita' sbagliata, stanza L (1/12/2026, completamento del twin sbagliato, paper v2 Sez. VI-B3).
# La predizione resta quella nominale (mappe pred_lroom_d10{train,test}, k = 3, delta = 3,9); il RIFERIMENTO si rifa' con la
# persona in una cella spostata: twin completo (25 traiettorie per classe mobile) sulle stesse 127 posizioni, stessa scena,
# stessa BS, stesse ancore. Le 50 finestre IDLE NON si risimulano: la scena vuota e' la stessa, si copiano dal twin esatto.
# Celle (registrate con predict_accuracy --no-acquire, stesse RX della L, verificate con src/cell_shift_check.py):
#   nominale  [-5.5,-2.0]x[-3.0,-0.2]  centro (-3.75,-1.60)   (riferimento gia' in results/d10/cm_ens_allw_g10_on_pred_lroom_*_lb.json)
#   cells     [-5.5,-2.0]x[-1.8, 1.0]  centro (-3.75,-0.40)   spostamento piccolo: +1,2 m lungo y (traiettorie libere 100 %)
#   cellb     [ 0.2, 4.9]x[-4.0,-0.3]  centro ( 2.55,-2.15)   spostamento grande: braccio sud, arredo dentro, rifiuto
#                                                            (accettazione WALK 13 %, RUN 11 %, JUMP 58 %, FALL 54 %, STAND 46 %)
# Uso (Silvia):  AFTER_MULTISEED=1 nohup scripts/cella_spostata.sh run > /dev/null 2>&1 &   # in coda: parte a "EVAL: fine" del multi-seed
#                scripts/cella_spostata.sh run [GPUS]     # subito; per ogni griglia, in ordine cells train/test, cellb train/test:
#                                                          acquisizione (classi mobili, --skip-idle) -> IDLE copiate -> npz ->
#                                                          linkgain copiato -> eval_cm (f_G del paper) ; default GPU 0,1,2
#                scripts/cella_spostata.sh post [GPU]     # solo i passi dopo l'acquisizione (npz, eval) per cio' che e' pronto
#                scripts/cella_spostata.sh idle           # solo la copia delle IDLE dal twin esatto (CPU, Claude); run la fa da solo se manca
#                CUDA_VISIBLE_DEVICES= python src/p2_cell_shift.py   # analisi (Claude)
# Costo misurato sulla L a 25 traiettorie, 3 GPU: ~6,4 h griglia + ~5,8 h test per cella (~37 GPU-h). Salta cio' che esiste,
# riprende per nome di file, FALLITO nel log log/d10/cella_spostata.out. Si rifiuta se un'altra acquisizione e' in corso.
set -u
cd "$(dirname "$0")/.."
PY=$HOME/miniconda3/envs/sionna/bin/python
export ACTS=FALL,IDLE,JUMP,RUN,STAND,WALK; ACTS_DIR=FALL_IDLE_JUMP_RUN_STAND_WALK
MOVING=FALL,JUMP,RUN,STAND,WALK
LOGD=log/d10/cella_spostata; mkdir -p "$LOGD"; LOG=$LOGD/cella_spostata.out
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
ENVS=${ENVS:-pred_lroom_cells_d10train pred_lroom_cells_d10test pred_lroom_cellb_d10train pred_lroom_cellb_d10test}
MODEL=models/ens_allw_g10/$ACTS_DIR/cnn_doppler_sim.pt
REF_L=results/sp_indicator/dataset_pred_lroom_d10train_grid_noris_rndmot/linkgain.csv
ds_of() { echo "dataset_${1}_grid_noris_rndmot"; }
exact_of() { case "$1" in *d10train) echo pred_lroom_d10train ;; *) echo pred_lroom_d10test ;; esac; }

complete_moving() {   # ENV: tutte le classi mobili con 25 varianti x 2 antenne per ogni rx, file non troncati
    $PY - "$1" "$(ds_of "$1")" <<'PYEOF'
import json, sys
from pathlib import Path
env, ds = sys.argv[1], sys.argv[2]
n_rx = len(json.load(open(f'indoor_envs/ensemble/{env}/room_spec.json'))['rx']); root = Path('dataset') / ds; MIN = 200 * 1272 * 18
missing = 0
for d in ('fall_furnished', 'jump_furnished', 'run_furnished', 'stand_furnished', 'walk_furnished'):
    for r in range(n_rx):
        for v in range(25):
            for suf in ('', '_a1'):
                f = root / d / f'rx{r}' / f'H_activity_v{v}{suf}.csv'
                g = f.with_suffix('.csv.gz')
                if not ((f.exists() and f.stat().st_size >= MIN) or g.exists()):
                    missing += 1
print(missing); sys.exit(0 if missing == 0 else 1)
PYEOF
}

idle_copy() {   # ENV: le 50 finestre IDLE (x 2 antenne) per rx dal twin esatto, decompresse. Servono PRIMA dell'acquisizione:
    # con --skip-idle ogni worker legge il prior statico H_s da furnished_idle/rxN/H_activity_v0.csv (2/12: le 4 acquisizioni
    # del 1/12 sono fallite tutte, 0/8875 job, proprio per questo file mancante). La scena IDLE e' la stanza senza persona:
    # non dipende dalla cella.
    local env=$1 ds ex exds; ds=$(ds_of "$env"); ex=$(exact_of "$env"); exds=$(ds_of "$ex")
    local src="dataset/$exds/furnished_idle" dst="dataset/$ds/furnished_idle"
    [ -f "$dst/.copiato" ] && return 0
    local n_rx; n_rx=$($PY -c "import json;print(len(json.load(open('indoor_envs/ensemble/$env/room_spec.json'))['rx']))")
    local t0=$(date +%s); log "  $env: copio le 50 finestre IDLE (x 2 antenne) per $n_rx rx dal twin esatto ($src)"
    mkdir -p "$dst"
    ( cd "$src" && find . -name 'H_activity_v*.csv.gz' -printf '%P\n' ) | xargs -P 32 -I{} sh -c 'f="{}"; mkdir -p "'"$dst"'/$(dirname "$f")"; gzip -dc "'"$src"'/$f" > "'"$dst"'/${f%.gz}"'
    local n_ok; n_ok=$(find "$dst" -name 'H_activity_v*.csv' | wc -l)
    if [ "$n_ok" -eq $((n_rx * 100)) ]; then touch "$dst/.copiato"; log "  $env: IDLE copiate ($n_ok file, $(( ($(date +%s)-t0)/60 )) min)"
    else log "  $env: copia IDLE FALLITA ($n_ok file su $((n_rx * 100)))"; return 1; fi
}

acquire() {   # ENV GPUS
    local env=$1 gpus=$2 ds; ds=$(ds_of "$env")
    [ -f "dataset/$ds/dataset_har_activity.npz" ] && { log "  $env: npz presente, salto l'acquisizione"; return 0; }
    if complete_moving "$env" >/dev/null; then log "  $env: classi mobili complete, salto l'acquisizione"; return 0; fi
    pgrep -f "run_acquisition_parallel_v2.py" >/dev/null && { log "  $env: un'altra acquisizione e' in corso, mi fermo"; return 1; }
    local free_gb; free_gb=$(df -BG --output=avail /mnt/nvme0n1 | tail -1 | tr -dc '0-9')   # 1/12: picco ~330 GB per griglia (csv + IDLE + npz prima della compressione)
    [ "$free_gb" -ge "${MIN_FREE_GB:-400}" ] || { log "  $env: solo $free_gb GB liberi su /mnt/nvme0n1 (< ${MIN_FREE_GB:-400}): mi fermo, liberare spazio (es. la cache delle feature del multi-seed) e rilanciare"; return 1; }
    idle_copy "$env" || return 1
    local t0=$(date +%s); log "  $env: acquisizione classi mobili (k = 25, --skip-idle, 2 antenne, 10 ms) su GPU $gpus"
    $PY src/run_acquisition_parallel_v2.py --sim --dataset-version v3 --no-ris --random-motion --activities "$MOVING" --skip-idle \
        --frame-ms 10 --n-steps 200 --rx-antennas 2 --max-variants 25 --allow-standard-names \
        --gpus "$gpus" --jobs-per-gpu 3 --scene-env "$env" > "$LOGD/acq_${env}.log" 2>&1 \
        && log "  $env: acquisizione finita in $(( ($(date +%s)-t0)/60 )) min" || { log "  $env: acquisizione FALLITA ($LOGD/acq_${env}.log)"; return 1; }
    complete_moving "$env" >/dev/null || { log "  $env: classi mobili incomplete ($(complete_moving "$env") file mancanti): rilanciare"; return 1; }
}

post() {   # ENV GPU: IDLE dal twin esatto -> npz -> linkgain -> eval_cm
    local env=$1 gpu=$2 ds ex exds; ds=$(ds_of "$env"); ex=$(exact_of "$env"); exds=$(ds_of "$ex")
    local out=results/d10/cm_ens_allw_g10_on_${env}.json
    [ -f "${out%.json}_lb.json" ] && { log "  $env: cm presente, tutto fatto"; return 0; }
    if [ ! -f "dataset/$ds/dataset_har_activity.npz" ]; then
        complete_moving "$env" >/dev/null || { log "  $env: classi mobili incomplete, niente post"; return 1; }
        idle_copy "$env" || return 1
        local t0=$(date +%s)
        $PY src/generate_npz_datasets.py --dataset "$ds" --variants activity --n-steps 200 --antennas 2 --compress-csv > "$LOGD/npz_${env}.log" 2>&1 \
            && log "  $env: npz fatto in $(( ($(date +%s)-t0)/60 )) min" || { log "  $env: npz FALLITO ($LOGD/npz_${env}.log)"; return 1; }
    fi
    local lg=results/sp_indicator/$ds/linkgain.csv
    [ -f "$lg" ] || { mkdir -p "$(dirname "$lg")"; cp "results/sp_indicator/$exds/linkgain.csv" "$lg"; log "  $env: linkgain copiato dal twin esatto (scena vuota identica)"; }
    local t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$gpu $PY -u src/eval_cm.py --model "$MODEL" --dataset "$ds" --n-steps 200 --linkgain "$lg" --linkgain-ref "$REF_L" --out "$out" \
        > "$LOGD/eval_${env}.log" 2>&1 && log "  $env: eval fatto in $(( ($(date +%s)-t0)/60 )) min ($(grep -o 'acc [0-9.]*%' "$LOGD/eval_${env}.log" | tail -1))" \
        || { log "  $env: eval FALLITO ($LOGD/eval_${env}.log)"; return 1; }
}

case "${1:-}" in
run)
    GPUS=${2:-0,1,2}; first=${GPUS%%,*}
    if [ "${AFTER_MULTISEED:-0}" = 1 ]; then   # 1/12: in coda al multi-seed: parte quando il suo log dice "EVAL: fine"
        while ! grep -q 'EVAL: fine' log/d10/multiseed/multiseed.out 2>/dev/null; do log "RUN: aspetto la fine dell'eval del multi-seed (controllo ogni 10 min)"; sleep 600; done
    fi
    log "RUN: $ENVS su GPU $GPUS"
    for env in $ENVS; do acquire "$env" "$GPUS" && post "$env" "$first"; done
    log "RUN: fine (ora: CUDA_VISIBLE_DEVICES= python src/p2_cell_shift.py)" ;;
post)
    GPU=${2:-0}; log "POST: $ENVS su GPU $GPU"; for env in $ENVS; do post "$env" "$GPU"; done; log "POST: fine" ;;
idle)
    log "IDLE: copia dal twin esatto per $ENVS (CPU)"; for env in $ENVS; do idle_copy "$env"; done; log "IDLE: fine" ;;
*) echo "uso: $0 run [GPUS] | post [GPU] | idle"; exit 1 ;;
esac
