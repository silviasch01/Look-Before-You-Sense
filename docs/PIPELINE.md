# The full pipeline (level 2)

All commands run from the repository root with the conda environment active (`environment.yml`). Every stage skips what
already exists and can be relaunched. `docs/original_scripts/` holds the orchestration scripts exactly as they were run on
our server for the paper (machine-specific paths inside, kept for provenance). Measured costs (NVIDIA RTX 6000 Ada, three
concurrent ray-tracing jobs per GPU, `log/revision2/timings.csv`, summarized by `results/make_figures.py --only cost`):
about 66 GPU-hours of ray tracing for the 60 calibration rooms, 16 for the held-out positions, 30 for training, 19 per full
twin of a 71-position room, 2.8 per reduced twin.

Names: `<room>` is a registered scene (`scenes/generated/<room>` or `scenes/test/<room>`, with `room_spec.json`); its dataset is
`dataset/dataset_<room>_grid_noris_rndmot` (the rectangular room's grid is the historical `dataset_v3_noris_rndmot`, scene `sim`).
`ACTS=FALL,IDLE,JUMP,RUN,STAND,WALK`; the models live in `models/<tag>/FALL_IDLE_JUMP_RUN_STAND_WALK/cnn_doppler_sim.pt`.

## 1. Rooms (`generator/`)

The 65 generated rooms are in `scenes/generated/ens_000..064`. They are a deterministic function of the seeds in
`generator/generate_ensemble.py` (`BASE_SEED` + block index; Latin hypercube over the design of Table I, 30 rooms per block):

```bash
python generator/generate_ensemble.py --n 30 --start 0  --out /tmp/regen   # block 0: R_tr (ens_000..029)
python generator/generate_ensemble.py --n 5  --start 30 --out /tmp/regen   # block 1: R_ho (ens_030..034)
python generator/generate_ensemble.py --n 30 --start 35 --out /tmp/regen   # block 2: extended family (ens_035..064)
python generator/generate_ensemble.py --seed-check                         # regenerates three rooms and compares them with scenes/generated
```
`generator/rooms.csv` lists every realized room. The three test rooms are modeled by hand (`scenes/test/rectroom_furnished_sim`,
`lroom_activity`, `troom_activity`); their receiver positions were drawn with `twin/sample_positions.py` (1.0 m grid + offset
test positions, `results/d10/positions_<room>.json`) and registered as scenes with `twin/predict_accuracy.py --no-acquire`:

```bash
python twin/sample_positions.py --room lroom --xml scenes/test/lroom_activity/lroom_activity.xml --tx=-5.85,-2.0,2.5 --train grid --out results/d10/positions_lroom.json
python twin/predict_accuracy.py --xml scenes/test/lroom_activity/lroom_activity.xml --tx=-5.85,-2.0,2.5 --name lroom_d10train \
       --rx "<x1,y1;x2,y2;...>" --activity-cell=-5.5,-2.0,-3.0,-0.2 --no-acquire        # -> scenes/test/pred_lroom_d10train
```
The wrong twins of the L-shaped room (`scenes/test/lroom_pert`, grids `pred_lroom_pert_{mat,furn,bs}_*`) are made by
`python twin/make_perturbed_lroom.py --register`; the shifted activity cell (`pred_lroom_cells_*`) is registered the same way
with another `--activity-cell`.

## 2. CSI simulation (`twin/run_acquisition_parallel_v2.py`)

One call per room: 25 trajectories per moving activity and 50 IDLE windows at every receiver position, 10 ms frames, 200
frames per window, two receive antennas, CSI-RS estimation noise added by the worker.

```bash
export ACQ_N_STEPS=200 ACQ_RX_ANTENNAS=2 ACQ_FRAME_MS=10
python twin/run_acquisition_parallel_v2.py --sim --dataset-version v3 --no-ris --random-motion --activities $ACTS \
       --frame-ms 10 --n-steps 200 --rx-antennas 2 --max-variants 25 --allow-standard-names --gpus 0,1,2 --jobs-per-gpu 3 --scene-env <room>
```
Output: `dataset/dataset_<room>_grid_noris_rndmot/<activity>/rx<k>/H_*.csv` (`dataset/README.md`). About 115 s per trajectory
and 80 s for the static scene, i.e. 2955 s per position on one GPU slot. `--rx 0` simulates one position; the run resumes from
the missing files. Set `ACQ_DATA_ROOT=/big/disk` to write the data elsewhere (a symlink is created under `dataset/`).

## 3. Datasets (`twin/generate_npz_datasets.py`)

```bash
python twin/generate_npz_datasets.py --dataset dataset_<room>_grid_noris_rndmot --variants activity --n-steps 200 --antennas 2 --compress-csv
```
Output: `dataset_har_activity.npz` (X: windows x 200 x 1272 x 8, y, rx_ids); `--compress-csv` gzips the CSVs.

## 4. Classifiers (`classifier/csi_har_benchmark_pt.py`)

```bash
TRAIN="--arch cnn --features doppler --activities $ACTS --n-steps 200 --augment 1 --aug-noise-db 30"
# f_G (tag ens_allw_g10): the 30 rooms of R_tr, 14 940 windows stratified by room and class, noise augmentation 0-30 dB
ENS30=$(seq -s, -f 'dataset_ens_%03g_grid_noris_rndmot' 0 29)
python classifier/csi_har_benchmark_pt.py $TRAIN --max-train-windows 15000 --max-real-windows 600 --gpu 0 --tag ens_allw_g10 \
       --dataset-sim "$ENS30" --dataset-real dataset_v3_noris_rndmot
# the three extra training runs (Sec. VI-D): same command with --seed 1|2|3 and --tag ens_allw_g10_s<seed>
# the six fold classifiers of the law (tags ens_fold<k>_g60w): same options, --dataset-sim = the 50 rooms outside fold k of
# results/ensemble/folds60.json, --dataset-real = the 10 rooms of the fold (docs/original_scripts/run_folds.sh builds the lists)
# room-specific classifiers of the test rooms (tags rectroom_g10, lroom_d10, troom_d10): one dataset, --max-train-windows 6000 --max-real-windows 1800
```
Output: `models/<tag>/FALL_IDLE_JUMP_RUN_STAND_WALK/cnn_doppler_sim.pt` + `scaler_doppler.npz`, `figs/<tag>/.../results.json`
(copied to `models/<tag>/training_results.json` in this repository). The features, the network and the training loop are in
`csi_har_benchmark_pt.py` (AdamW, lr 3e-4, weight decay 1e-4, batch 32, early stopping with patience 25 on the validation
accuracy; validation = 30% of the windows, seed 42).

## 5. Evaluation: reference accuracy per position (`classifier/eval_cm.py`)

```bash
python twin/sp_indicator_analysis.py --dataset dataset_<room>_grid_noris_rndmot --stages G        # static path gain (SNR anchor = best position)
python classifier/eval_cm.py --model models/ens_allw_g10/FALL_IDLE_JUMP_RUN_STAND_WALK/cnn_doppler_sim.pt \
       --dataset dataset_<room>_grid_noris_rndmot --n-steps 200 \
       --linkgain results/sp_indicator/dataset_<room>_grid_noris_rndmot/linkgain.csv \
       --linkgain-ref results/sp_indicator/<training-grid dataset of the same room>/linkgain.csv \
       --save-logits results/d10/logits_ens_allw_on_<room>_lb.npz --out results/d10/cm_ens_allw_g10_on_<room>.json   # writes cm_..._lb.json
```
`--linkgain-ref` makes the 18 dB anchor the best position of the room's training grid, so that grid and test positions share
one anchor. `--model a,b,c --out o1,o2,o3` evaluates several models in one pass (training runs).

## 6. Indicator and calibration pairs

```bash
python twin/sp_indicator_analysis.py --dataset dataset_<room>_grid_noris_rndmot --stages AB      # energies per class, sigma^2, S and SSNR per position
SUF=_g60w OUT_DIR=results/revision FOLDS_JSON=results/ensemble/folds60.json python classifier/ensemble_folds_collect.py   # per_rx_g1_g2_g60w.csv
python classifier/link_budget.py --params results/revision/g_params_g60w.json --table results/revision/per_rx_g1_g2_g60w.csv --anchor max --out-suffix _g60w
python classifier/noise_intervention.py --per-rx-db results/revision/linkbudget_ensemble_ref18dB_max_g60w.csv --model-suffix _g60w \
       --params results/revision/g_params_g60w.json --calib results/revision/per_rx_g1_g2_g60w.csv \
       --folds-json results/ensemble/folds60.json --out results/revision/noise_intervention_lb_g60w.csv   # fold accuracy at the 240 positions with the link-budget noise
```
`g_params_g60w.json` (the law at the nominal 18 dB, used only to size the per-position noise) is obtained with
`law.calibration.fit` on `per_rx_g1_g2_g60w.csv`. `twin/antenna_s_check.py` and `twin/idle_split_sigma2.py` recompute stage A
on both antennas / on half of the IDLE windows; `twin/variants_vs_error.py` gives the choice of k on R_tr.

## 7. Calibration of the law (`law/calibration.py`)

`python reproduce.py law`: calibration table with the link-budget noise, shape fit with LORO and bootstrap over rooms
(`g_params_g60w_lb.json`), level delta on R_ho (`g_params_g60w_lbf.json`, the predictor of the paper), the same two steps for
the link-SNR and free-space indicators, the checks of Sec. VI-B.

## 8. Reduced twin of a new room (`twin/predict_accuracy.py`)

```bash
python twin/predict_accuracy.py --scene-env <room> --variants 3 --params results/revision/g_params_g60w_lbf.json \
       --linkgain-ref results/sp_indicator/<training-grid dataset>/linkgain.csv --gpus 0,1,2 \
       --truth results/d10/cm_ens_allw_g10_on_<room>_lb.json     # optional: adds the reference accuracy to the map
```
Output: `results/predict/<room>/map.csv` (per position: S per activity, S, sigma^2, SNR_link, predicted accuracy, reference
if given). 3 trajectories per moving activity + 50 IDLE windows per position, about 425 s per position on one GPU slot. For
a room that is not registered yet: `--xml <scene.xml> --tx x,y,z [--rx "x1,y1;..."] --activity-cell x0,x1,y0,y1`.

## 9. Robustness experiments

* **Training runs**: `docs/original_scripts/multiseed.sh` (three seeds, evaluation of the 12 grids with `eval_cm.py`), then `python reproduce.py robustness`.
* **Wrong twin**: `docs/original_scripts/twin_perturbato.sh scene | predict | eval` (`make_perturbed_lroom.py`, stage G and
  `predict_accuracy.py --variants 3` on the six perturbed grids).
* **Wrong activity cell**: `docs/original_scripts/cella_spostata.sh` (full twin of the L-shaped room with the person in the
  shifted cell, IDLE windows copied from the exact twin, `eval_cm.py`).
* **Choice of k**: `python twin/variants_vs_error.py --rooms 0-29 --params results/revision/g_params_g60w_lbf.json` on the 120
  positions of R_tr (reads the npz); in the test rooms `python reproduce.py robustness --k` (per-trajectory energies cached in
  `results/d10/energies_cache/`).
