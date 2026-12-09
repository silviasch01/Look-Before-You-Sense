# dataset/

This folder is empty in the repository. It is where the pipeline of `docs/PIPELINE.md` writes the simulated CSI
when you rerun the simulation yourself (level 2). The CSI is not distributed because it amounts to about 4 TB for
the 65 generated rooms, the three test rooms and the robustness experiments; everything the paper reports can be
regenerated without it from the released intermediate results in `results/` (level 1).

If you rerun the simulation, expect about 60 GB per room (71 positions) before compression; put this folder on a
disk with enough space.

Layout written by the simulation for one room (dataset `dataset_<room>_grid_noris_rndmot`):

```
dataset_<room>_grid_noris_rndmot/
  fall_furnished/rx<k>/H_activity_v<j>.csv, H_activity_v<j>_a1.csv, H_combined_v<j>.csv ...   (j = 0..24, 2 antennas)
  jump_furnished/, run_furnished/, stand_furnished/, walk_furnished/                          (same)
  furnished_idle/rx<k>/H_activity_v<j>.csv, _a1.csv                                           (j = 0..49)
  dataset_har_activity.npz      X (N, 200, 1272, 8) float32: [Re, Im, |H|, phase] of antenna 0 then antenna 1;
                                y (labels); rx_ids
```

Each CSV is one window: 200 frames (10 ms) × 1272 subcarriers of complex CSI. `H_activity` is the channel with the
person (static part included), `H_combined` the same plus the estimation noise of the CSI-RS estimate; the IDLE
windows (`furnished_idle`) share one static simulation of the empty room and differ only in the noise.
