#!/usr/bin/env bash
# Fase C2: leave-5-rooms-out sull'ensemble, 6 fold da results/ensemble/folds.json.
# Ogni fold: addestra la CNN (feature Doppler) sulle 25 stanze di train e la
# valuta zero-shot sulle 5 escluse. Ogni stanza e' esclusa esattamente una volta,
# quindi alla fine ogni posizione RX ha un'accuratezza g2 (modello che non l'ha
# vista, addestrato sull'ensemble), confrontabile con la g1 dello zero-shot
# the rectangular room.
#
# Un processo per fold, UNA GPU ciascuno, due fold alla volta: con DDP ogni
# rank caricherebbe i 30000 campioni e le loro feature (~300 GB a processo), e
# quattro rank supererebbero la RAM. Due processi singoli stanno in ~600 GB.
# Riprendibile: un fold con results.json gia' presente viene saltato.
# GPU 1 e 2: la 0 ospita un server ollama (22 GB) di un altro utente.
set -u
cd "$(dirname "$0")/.."   # lo script sta in scripts/, si lavora dalla radice
# Interprete: quello della shell se importa sionna, altrimenti l'ambiente conda
# `sionna`. Il 15/10 lo script e' partito dall'ambiente `sionna2` e tutti i
# worker sono morti all'import, in 3 secondi, senza un messaggio chiaro.
# Il 29/10 la shell importava sionna ma non seaborn (altro ambiente attivo) e i 6 fold sono morti
# all'import in 0 min: si controllano tutti i moduli che il benchmark usa.
if python -c "import sionna, seaborn, torch, sklearn" 2>/dev/null; then SIONNA_PY=python
elif [ -x "$HOME/miniconda3/envs/sionna/bin/python" ]; then SIONNA_PY="$HOME/miniconda3/envs/sionna/bin/python"; echo "uso $SIONNA_PY (sionna/seaborn/torch non importabili dalla shell)"
else echo "sionna non importabile: conda activate sionna"; exit 1; fi
# Configurazione: ACTS = classi (default le 6), SUF = suffisso dei tag/cartelle.
#   ACTS=FALL,IDLE,JUMP,RUN,WALK SUF=_5cl scripts/run_folds.sh   -> ens_fold0_5cl ... ens_fold5_5cl
ACTS=${ACTS:-FALL,IDLE,JUMP,RUN,STAND,WALK}
SUF=${SUF:-}
ACTS_DIR=$(echo "$ACTS" | tr ',' '\n' | sort | paste -sd_)
# Revisione: argomenti in piu' per il benchmark (es. "--max-train-windows 9000"), GPU da usare
# (una per fold, in parallelo), e radice su disco nvme per modelli, figure e log dei tag NUOVI
# (i tag gia' esistenti restano dove sono).
EXTRA_ARGS=${EXTRA_ARGS:-}
GPUS=(${GPUS:-1 2})
NVME=${NVME:-/mnt/nvme0n1/silvia/revision}
# Revisione 2: fold e dataset diversi dall'ensemble intero (sottoinsieme di 12 stanze a 10 ms,
# 2 antenne: FOLDS_JSON=results/revision/subset12.json DS_SUFFIX=_grid_noris_rndmot_f10_2ant).
# I fold da fare sono quelli del file, non piu' 0..5 fissi.
FOLDS_JSON=${FOLDS_JSON:-results/ensemble/folds.json}
DS_SUFFIX=${DS_SUFFIX:-_grid_noris_rndmot}
mkdir -p "$NVME/logs"
LOG=$NVME/logs/folds_run${SUF}.log
mkdir -p log; [ -e log/folds_run${SUF}.log ] || ln -s "$LOG" log/folds_run${SUF}.log
ts() { date '+%Y-%m-%d %H:%M:%S'; }
# Il file dei fold e' una lista (results/ensemble/folds.json) oppure un dict con la lista in 'folds'
# (results/revision/subset12.json): il 3/11 train-sub e' morto subito ("string indices must be
# integers") perche' si indicizzava il dict. Il fold si cerca per campo 'fold', non per posizione.
_folds_py='import json,sys; d=json.load(open(sys.argv[1])); d=d["folds"] if isinstance(d,dict) else d'
fold_list()  { python3 -c "$_folds_py; print(' '.join(str(f['fold']) for f in d))" "$FOLDS_JSON"; }
fold_field() { python3 -c "$_folds_py; f=[f for f in d if f['fold']==int(sys.argv[2])][0]; print(','.join('dataset_'+r+sys.argv[3] for r in f[sys.argv[4]]))" "$FOLDS_JSON" "$1" "$DS_SUFFIX" "$2"; }

run_fold() {
    k=$1; gpu=$2
    tag="ens_fold$k$SUF"
    if [ -f "figs/$tag/$ACTS_DIR/results.json" ]; then
        echo "$(ts) fold $k: results.json presente, saltato" | tee -a "$LOG"; return
    fi
    train=$(fold_field "$k" train)
    test=$(fold_field "$k" test)
    for sub in models figs; do                  # tag nuovo: cartelle su nvme, symlink nel progetto
        if [ ! -e "$sub/$tag" ]; then mkdir -p "$NVME/$sub/$tag" && ln -s "$NVME/$sub/$tag" "$sub/$tag"; fi
    done
    echo "$(ts) fold $k: avvio su GPU $gpu ${EXTRA_ARGS:+(}${EXTRA_ARGS}${EXTRA_ARGS:+)}" | tee -a "$LOG"
    t0=$(date +%s)
    $SIONNA_PY src/csi_har_benchmark_pt.py --arch cnn --features doppler --gpu "$gpu" --tag "$tag" \
        --activities "$ACTS" --dataset-sim "$train" --dataset-real "$test" $EXTRA_ARGS > "$NVME/logs/fold_$k$SUF.log" 2>&1
    rc=$?
    echo "$(ts) fold $k: finito rc=$rc in $(( ($(date +%s) - t0) / 60 )) min" | tee -a "$LOG"
}

# Guardia contro il doppio lancio: il 9/10 due istanze sovrapposte hanno fatto
# girare quattro fold insieme, e due sono morti per RAM esaurita (rc=137).
# Lock per configurazione (SUF): due configurazioni diverse possono girare insieme
# su GPU diverse, la stessa due volte no.
exec 9>"/tmp/run_folds${SUF:-_6cl}.lock"
if ! flock -n 9; then
    echo "$(ts) un'altra istanza di run_folds.sh con SUF=$SUF e' gia' in esecuzione, esco" | tee -a "$LOG"
    exit 1
fi

# solo i fold senza results.json, a coppie, cosi' i mancanti non girano in serie
todo=()
for k in $(fold_list); do
    [ -f "figs/ens_fold$k$SUF/$ACTS_DIR/results.json" ] || todo+=("$k")
done
echo "$(ts) avvio: fold da fare: ${todo[*]:-nessuno}" | tee -a "$LOG"
ng=${#GPUS[@]}
while [ ${#todo[@]} -gt 0 ]; do
    for ((j = 0; j < ng && j < ${#todo[@]}; j++)); do
        run_fold "${todo[$j]}" "${GPUS[$j]}" &
    done
    wait
    todo=("${todo[@]:$ng}")
done
echo "$(ts) fine" | tee -a "$LOG"
