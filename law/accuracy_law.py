"""Compatibility module for the twin/ and classifier/ scripts: the law lives in law/calibration.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from law.calibration import CORR, SNRB_MIN, corr, snr_body, s_of_gamma, g_eval, g_inv, describe, fit, predict, s_lb  # noqa: F401,E402


def floor_of(p):
    return p.get('floor', 2.0 / 6)


def form_of(p):
    return 'snrb'
