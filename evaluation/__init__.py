"""Evaluation of the three problems of the paper from the released per-position results.

  classifiers   (P1) accuracy of the three classifiers at the test positions, recovery ratio rho   -> Table III
  predict       (P2) prediction vs reference at every position, five predictors, paired block bootstrap -> Table IV
  placement     (P3) exact regret R_K, regret R(m) with and without measurement noise              -> Fig. 4
  robustness    training runs, wrong twin, wrong activity cell, number of trajectories             -> Sec. VI-D, Table V
  exports       full-precision per-position and calibration CSVs
Run from the repository root: python reproduce.py, or python -m evaluation.<module>.
"""
