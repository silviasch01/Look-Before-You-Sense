# Look Before You Sense: Environment-Aware Digital Twins for Active CSI Sensing toward 6G IoT

Code, scene files, generator, trained classifiers and intermediate results of the paper

> *Look Before You Sense: Environment-Aware Digital Twins for Active CSI Sensing toward 6G IoT*, submitted to the IEEE Internet of Things Journal, 2026.

The framework predicts, from the 3-D model of an unseen room and the base-station position alone, the accuracy of a
CSI-based human-activity classifier at every candidate receiver position, and uses the prediction to choose where to
install the receiver. A stochastic room generator trains a single classifier and calibrates an observability law
that maps the ray-traced sensing SNR (SSNR) to accuracy; in a new room a reduced ray-traced twin computes the SSNR and
the law turns it into a predicted accuracy. Everything is simulated with [Sionna RT](https://nvlabs.github.io/sionna/) 2.0.0.

Two levels of reproduction:

| level | what it reproduces | needs | time |
|---|---|---|---|
| **1. Tables and figures** | every number, table and figure of the paper, from the released intermediate results in `results/` | CPU, Python | 2 min (10 with the k sensitivity) |
| **2. Full pipeline** | the intermediate results themselves: room generation, ray tracing, classifier training, evaluation, indicator, calibration, reduced-twin prediction | 3-4 GPUs (we used NVIDIA RTX 6000 Ada), about 4 TB of disk | about 400 GPU-hours |

The simulated CSI (several TB) is not distributed; level 2 regenerates it from the scene files and the seeds in this repository.

## Layout

```
README.md, LICENSE, CITATION.cff, environment.yml
reproduce.py           level 1: python reproduce.py  (law -> classifiers -> predict -> placement -> robustness -> exports -> figures)
paths.py               repository layout and naming conventions shared by all modules
generator/             stochastic room generator (Table I): generate_ensemble.py, seeds of the blocks of 30, rooms.csv (the 65 realized rooms)
scenes/
  generated/           Sionna XML + meshes + room_spec.json of the 65 generated rooms (ens_000-029 = R_tr, 035-064 extended family, 030-034 = R_ho)
                       and the receiver grids registered on the held-out rooms (pred_ens_03x_d10test, pred_ens_030_dense)
  test/                the three hand-modeled test rooms (rectroom_furnished_sim = rectangular, lroom_activity, troom_activity),
                       their registered grids (pred_<room>_d10train / d10test), the three wrong twins (lroom_pert, pred_lroom_pert_*)
                       and the shifted activity cell (pred_lroom_cells_*)
  meshes/, limbs/      shared furniture meshes, limbs of the articulated body
twin/                  ray tracing of the CSI (run_acquisition_parallel_v2.py: body model, trajectories, CSI-RS estimate), datasets
                       (generate_npz_datasets.py), indicator (sp_indicator_analysis.py), reduced twin of a new room (predict_accuracy.py),
                       wrong twins (make_perturbed_lroom.py), receiver positions (sample_positions.py), antenna / IDLE checks
classifier/            the 23 features, the 2-D CNN and its training (csi_har_benchmark_pt.py), evaluation with the link-budget noise
                       (eval_cm.py), fold classifiers and calibration pairs (make_folds.py, noise_intervention.py, link_budget.py)
law/                   observability law: SSNR, fit of the shape on R_cal, level delta on R_ho, LORO, bootstrap, baselines, checks (calibration.py)
evaluation/            metrics and block bootstrap (common.py), Table III (classifiers.py), Table IV (predict.py), exact R_K and R(m)
                       with and without measurement noise (placement.py), training runs / wrong twin / wrong cell / k (robustness.py),
                       full-precision CSVs (exports.py)
results/               released intermediate results and the files regenerated from them; make_figures.py rebuilds Figs. 2-4,
                       the k and cost figures and writes the tables of the paper to results/tables.md
models/                the trained classifiers (PyTorch checkpoint + feature scaler + training summary)
docs/supplementary.pdf supplementary material of the paper (Table S1, room generator); source in docs/supplementary.tex
docs/PIPELINE.md       level 2, stage by stage, with the exact commands and their measured cost; docs/original_scripts/ = the
                       orchestration scripts as they were run for the paper (machine-specific, kept for provenance)
paper/figures/         the figures as submitted (Fig. 1 is a drawing; the others are regenerated into figs/ by level 1)
dataset/               empty: the simulated CSI goes here when the pipeline is rerun
```

## Setup

```bash
conda env create -f environment.yml && conda activate kwtl
```
Level 1 needs only numpy, scipy, pandas, scikit-learn and matplotlib. Sionna RT and PyTorch (CUDA) are needed for level 2.

## Level 1: reproduce the tables and figures

```bash
python reproduce.py                      # about 2 min on one CPU core; add "robustness --k" for the k sensitivity (10 min)
python results/make_figures.py           # figures and tables only, from the CSV files
```
What each step produces and where the paper uses it:

| step | paper | produced files |
|---|---|---|
| `law` | law parameters and intervals (Fig. 3, Sec. VI-B), level delta and per-room contributions, baselines' laws and offsets, free floor / A_max / shape checks, SSNR ranges | `results/revision/per_rx_g1_g2_g60w_lb.csv`, `g_params_g60w_lb.json`, `g_params_g60w_lbf.json`, `law_transfer_g60w_lb_positions.csv`; `results/d10/law_baselines.*`, `baseline_offsets.json`, `law_checks.json`, `ssnr_range.json` |
| `classifiers` | Table III (accuracy of f_0, f_G, f_E* at the test positions, recovery ratio) | `results/d10/p1_table.csv`, `p1_accuracy.csv` |
| `predict` | Table IV (bias, RMSE, within-10, Spearman of the five predictors, paired block bootstrap), reference without the shared windows | `results/d10/p2_table.csv`, `p2_positions_full.csv` |
| `placement` | Fig. 4 (R_10, R(m)), noisy verification measurements | `results/d10/placement_regret.csv`, `placement_regret_m.csv`, `placement_noisy.csv` |
| `robustness` | Sec. VI-D: training runs, Table V (wrong twin, shifted cell); with `--k`: sensitivity to k and N in the test rooms | `results/d10/multiseed*.csv`, `p2_perturbed.csv`, `p2_cell_shift.csv`, `breakpoint_p2*.csv` |
| `exports` | the calibration data at full precision | `results/d10/calib_rcal.csv` (240 pairs), `calib_rho.csv` (59 positions, with the extra training runs) |
| `figures` | Figs. 2-4, choice of k, costs, Tables III-V as Markdown | `figs/*.pdf`, `results/cost.csv`, `results/tables.md` |

Fig. 1 is a drawing. The inputs of level 1 are: the per-position accuracy of every classifier (`results/d10/cm_*.json`,
`results/revision/cm_*.json`, with the per-window decisions), the logits of f_G in the test rooms (`logits_*.npz`), the
reduced-twin maps (`results/predict/<grid>/map.csv`), the energies and path gains (`results/sp_indicator/`), the 240
calibration pairs (`results/revision/per_rx_g1_g2_g60w.csv` + `noise_intervention_lb_g60w.csv`), the folds
(`results/ensemble/folds60.json`), the per-trajectory energies of the test rooms (`results/d10/energies_cache/`) and the
timings of every GPU stage (`log/revision2/timings.csv`).

## Level 2: the full pipeline (GPU)

`docs/PIPELINE.md` gives the nine stages with the exact commands and parameters used for the paper: rooms (`generator/`),
CSI simulation and datasets (`twin/`), classifiers and their evaluation (`classifier/`), indicator (`twin/sp_indicator_analysis.py`),
calibration pairs (`classifier/noise_intervention.py`), law (`law/`), reduced twin of a new room (`twin/predict_accuracy.py`) and
the robustness experiments. The scripts under `twin/` and `classifier/` are the ones that produced the data of the paper and are
distributed as they were run (comments partly in Italian); a reduced twin of your own room needs its Sionna scene (XML +
meshes), the base-station position and the activity cell:

```bash
python twin/predict_accuracy.py --xml my_room/my_room_activity.xml --tx=x,y,z --name my_room --activity-cell x0,x1,y0,y1 \
       --variants 3 --params results/revision/g_params_g60w_lbf.json --gpus 0,1,2     # -> results/predict/pred_my_room/map.csv
```

## Room generator

The parameters of the stochastic room generator (Section IV-A of the paper, Table S1 of `docs/supplementary.pdf`). They are
the module-level constants of `generator/generate_ensemble.py`, the file the generator reads them from: change them there.
Each realized room logs its own draw in `scenes/generated/<room>/room_spec.json`; `generator/rooms.csv` lists the 65 rooms.

| | Value | Constant in `generator/generate_ensemble.py` |
|---|---|---|
| Shell | U[5, 17] x U[2.6, 8.5] x U[2.5, 4.5] m | `SHELL` |
| Extended family | 0/1/2 corner blocks in 21/6/3 rooms of 30, concrete pillars in 7 (as realized; the design is `SHAPE_STRATA_V2`) | `SHAPE_STRATA_V2`, `CORNER_CUT_FRAC`, `PILLAR_SIDE`, `N_PILLARS_CHOICES` |
| Partitions | 0/1/2 with probability 0.3/0.5/0.2, with doorway; minimum activity cell 3.0 x 2.6 m | `N_PARTITIONS_P`, `DOOR_WIDTH`, `PARTITION_THICKNESS`, `ACTIVITY_CELL_MIN` |
| Materials | walls: concrete, brick, plasterboard; partitions also glass, wood; floor: concrete, wood, marble (ITU-R P.2040 classes) | `MATERIALS` |
| Furniture | intensity U[0.15, 0.8] m^-2, hard-core radius U[0.2, 0.6] m, metallic fraction U[0, 0.6]; 12 types | `LAMBDA_FURNITURE`, `HARDCORE_RH`, `RHO_METAL`, `CATALOGUE` |
| Nodes | BS on a perimeter wall at U[1.8, 2.6] m; 4 receivers at 1.0 m | `TX_Z`, `N_RX`, `RX_Z`, `RX_RX_MIN`, `RX_TX_MIN`, `RX_WALL_MARGIN` |
| Seeds | one seed per room: `BASE_SEED` + room index; Latin hypercube design in blocks of 30 | `BASE_SEED`, `DESIGN_SIZE` |

## Naming used in the code and in the result files

`sim` / `rectroom` / `v3`: the rectangular room (its training grid is the historical scene `sim`); `lroom`, `troom`: the L- and
T-shaped rooms; `ens_NNN`: generated room NNN; `pred_<room>_d10train` / `_d10test`: the registered 1.0 m training grid and the
test positions of a room; `_lb`: with the link-budget noise; `g60w`: the six fold classifiers of the law (trained on 50 of the
60 calibration rooms); `ens_allw_g10` (`allw`): f_G; `_s1.._s3`: its extra training runs; `twin` in old column names: our predictor.

## License and citation

Code under the MIT License (`LICENSE`); scene files, models and results under CC BY 4.0. Please cite the paper (`CITATION.cff`).
