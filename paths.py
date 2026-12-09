"""Repository layout and naming conventions shared by all modules (import as `import paths`, from the repository root)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
D10 = RESULTS / 'd10'               # per-position results of the test rooms, tables of the paper
REV = RESULTS / 'revision'          # calibration data: fold accuracies, law parameters, held-out rooms
PRED = RESULTS / 'predict'          # reduced-twin maps, one folder per registered grid
SP = RESULTS / 'sp_indicator'       # energies, SSNR and static path gain per dataset
ENSR = RESULTS / 'ensemble'         # folds of the calibration rooms
SCENES = ROOT / 'scenes'
GENERATED = SCENES / 'generated'    # the 65 generated rooms and the grids registered on them (pred_ens_*)
TEST_SCENES = SCENES / 'test'       # the hand-modeled test rooms, their grids, the wrong twins and shifted cells
GENERATOR = ROOT / 'generator'
MODELS = ROOT / 'models'
FIGS = ROOT / 'figs' / 'd10'
DATA = ROOT / 'dataset'
LOGS = ROOT / 'log'

ACTS = ['FALL', 'IDLE', 'JUMP', 'RUN', 'STAND', 'WALK']
MOVING = ['FALL', 'JUMP', 'RUN', 'STAND', 'WALK']
ACTS_DIR = '_'.join(ACTS)
N_WINDOWS = {a: 25 for a in ACTS}; N_WINDOWS['IDLE'] = 50     # windows per class in the reference (175 per position)
N_REF = sum(N_WINDOWS.values())

CLASSIFIER = 'ens_allw_g10'                                    # f_G, the deployed classifier
SEEDS = [1, 2, 3]                                              # its three extra training runs (ens_allw_g10_s<seed>)
FOLD_MODEL = 'ens_fold0_g60w'

# test rooms: (training grid, test positions); the rectangular room's grid is the historical scene `sim`
TEST_ROOMS = {'rectangular': ('sim', 'pred_rectroom_d10test'),
              'L': ('pred_lroom_d10train', 'pred_lroom_d10test'),
              'T': ('pred_troom_d10train', 'pred_troom_d10test')}
ROOM_LABEL = {'rectangular': 'rectangular room', 'L': 'L-shaped room', 'T': 'T-shaped room'}
HELD_OUT = ['ens_030', 'ens_031', 'ens_032', 'ens_033', 'ens_034', 'pred_ens_030_dense']   # R_ho: 5 rooms, ens_030 also on a dense grid

CAL_TABLE = REV / 'per_rx_g1_g2_g60w_lb.csv'                   # 240 calibration pairs (fold classifiers, link-budget noise)
LAW_SHAPE = REV / 'g_params_g60w_lb.json'                      # step 1: shape fitted on R_cal
LAW = REV / 'g_params_g60w_lbf.json'                           # step 2: + level delta estimated on R_ho (the predictor of the paper)
LEVEL_TABLE = REV / 'law_transfer_g60w_lb_positions.csv'       # the 59 positions of R_ho
BASELINE_LAWS = D10 / 'law_baselines.json'
BASELINE_OFFSETS = D10 / 'baseline_offsets.json'


def dataset_of(grid):
    return 'dataset_v3_noris_rndmot' if grid == 'sim' else f'dataset_{grid}_grid_noris_rndmot'


def room_id(grid):
    """generated room of a registered grid: pred_ens_030_dense -> ens_030"""
    return grid.replace('pred_', '').replace('_dense', '').replace('_d10test', '')


def scene_dir(grid):
    """folder of a registered scene: scenes/generated/<grid> or scenes/test/<grid>."""
    for d in (GENERATED, TEST_SCENES):
        if (d / grid / 'room_spec.json').exists():
            return d / grid
    raise FileNotFoundError(f'no room_spec.json for {grid} under {SCENES}')


def room_spec(grid):
    return json.loads((scene_dir(grid) / 'room_spec.json').read_text())


def engine_on_path():
    """make the engine folders importable (twin/, classifier/, law/, generator/ are plain script folders)."""
    import sys
    for d in ('twin', 'classifier', 'law', 'generator'):
        p = str(ROOT / d)
        if p not in sys.path:
            sys.path.insert(0, p)


def load_map(grid, with_truth=False):
    m = pd.read_csv(PRED / grid / 'map.csv')
    return m.dropna(subset=['acc_true']).reset_index(drop=True) if with_truth else m


def cm_path(model, grid):
    for d in (D10, D10 / 'multiseed', REV):
        f = d / f'cm_{model}_on_{grid}_lb.json'
        if f.exists():
            return f
    return None


def load_cm(model, grid):
    f = cm_path(model, grid)
    return None if f is None else json.loads(f.read_text())


def per_position_accuracy(model, grid):
    """{rx: accuracy} of a classifier on a grid, with the link-budget noise; None if not evaluated."""
    j = load_cm(model, grid)
    return None if j is None else {int(k): float(v[0]) for k, v in j['per_group'].items()}


def law_params(path=LAW):
    P = json.loads(Path(path).read_text())
    return P['fits'][P['default']]
