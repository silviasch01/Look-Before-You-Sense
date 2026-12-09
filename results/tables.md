## Table III: accuracy (%) of the three classifiers at the test positions, recovery ratio

| room | f_0 trained in | f_0 | f_G | f_E* | rho |
|---|---|---|---|---|---|
| L | rectangular room | 78.3 | 84.4 | 87.4 | 0.67 |
| T | rectangular room | 80.4 | 85.4 | 88.1 | 0.64 |
| rectangular | L-shaped room | 78.6 | 85.4 | 85.3 | 1.00 |
| rectangular | T-shaped room | 80.6 | 85.4 | 85.3 | 1.00 |

## Table IV: prediction in the test rooms (bias and RMSE in points); * = baseline significantly worse than ours (paired 2 x 2 m block bootstrap)

| room | predictor | bias | RMSE | within 10 | Spearman |
|---|---|---|---|---|---|
| rectangular | Our approach (ray-traced SSNR) | -1.6 | 4.8 | 97% | 0.73 |
| rectangular | Direct estimate | -2.0 | 6.5* | 88% | 0.60 |
| rectangular | Constant | -3.7 | 6.0 | 90% | -- |
| rectangular | Link SNR | -5.2 | 6.9* | 82% | 0.50* |
| rectangular | Free-space SSNR | -1.8 | 4.5 | 100% | 0.53 |
| L | Our approach (ray-traced SSNR) | -2.8 | 6.2 | 94% | 0.73 |
| L | Direct estimate | -0.8 | 7.6 | 80% | 0.68 |
| L | Constant | -2.5 | 8.0* | 75% | -- |
| L | Link SNR | -2.3 | 7.8* | 78% | 0.51* |
| L | Free-space SSNR | -2.7 | 6.8 | 86% | 0.62 |
| T | Our approach (ray-traced SSNR) | -0.5 | 4.9 | 96% | 0.56 |
| T | Direct estimate | -1.0 | 7.6* | 84% | 0.53 |
| T | Constant | -3.3 | 6.3* | 93% | -- |
| T | Link SNR | -3.0 | 6.2* | 93% | 0.05* |
| T | Free-space SSNR | -2.4 | 5.3 | 97% | 0.51 |

## Table V: prediction from a wrong twin, L-shaped room (points)

| twin | bias | RMSE | RMSE_0 | within 10 | Spearman | R_10 |
|---|---|---|---|---|---|---|
| exact twin | -2.8 | 6.2 | 5.6 | 94% | 0.73 | 2.2 |
| wrong materials | -7.4 | 9.8 | 6.4 | 61% | 0.65 | 2.5 |
| no furniture | -3.1 | 6.0 | 5.1 | 93% | 0.78 | 1.9 |
| BS shifted 0.3 m | -3.0 | 6.6 | 5.9 | 87% | 0.68 | 2.1 |
| activity cell shifted by 1.2 m | -3.3 | 6.5 | 5.6 | 89% | 0.67 | 2.8 |

## Training runs (Sec. VI-D): mean +- sd over the four runs of f_G

| room | mean accuracy | bias | RMSE | Spearman | R_10 ours | R_10 random |
|---|---|---|---|---|---|---|
| L | 82.9 +- 1.1 | -2.5 +- 0.6 | 6.5 +- 0.5 | 0.73 +- 0.02 | 2.6 +- 0.4 | 10.1 +- 0.6 |
| T | 83.8 +- 1.0 | -0.3 +- 0.4 | 4.8 +- 0.9 | 0.65 +- 0.07 | 3.6 +- 0.6 | 7.8 +- 0.7 |
| rectangular | 84.6 +- 0.9 | -1.7 +- 0.2 | 4.8 +- 0.6 | 0.75 +- 0.05 | 1.0 +- 0.3 | 7.9 +- 0.4 |
