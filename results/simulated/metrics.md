# Simulated experiment results (SIMULATED DATA)

All numbers below come from **simulated** stacks (`bhudrishti.sim`). They test the method,
not any real place. Velocities are LOS, cm/yr. 'Deforming' = true rate below -1.0 cm/yr. Coverage = share of pixels inside the 95% interval.

| Test set | Method | RMSE | RMSE deforming | RMSE stable | Bias | F1 | 95% coverage |
|---|---|---|---|---|---|---|---|
| Sentinel-1 2-6 months | Classical baseline | 6.75 | 6.95 | 6.73 | +0.22 | 0.15 | 0.90 |
| Sentinel-1 2-6 months | U-Net, Sentinel-1 sims only | 0.82 | 3.24 | 0.24 | +0.04 | 0.11 | 0.96 |
| Sentinel-1 2-6 months | U-Net, fine-tuned on NISAR sims | 0.82 | 3.23 | 0.25 | +0.00 | 0.09 | 0.97 |
| NISAR 5 dates | Classical baseline | 18.72 | 18.80 | 18.71 | +0.17 | 0.11 | 0.85 |
| NISAR 5 dates | U-Net, Sentinel-1 sims only | 0.83 | 3.25 | 0.25 | +0.03 | 0.00 | 0.96 |
| NISAR 5 dates | U-Net, fine-tuned on NISAR sims | 0.82 | 3.23 | 0.25 | -0.00 | 0.00 | 0.96 |
| NISAR 8 dates | Classical baseline | 9.28 | 9.23 | 9.28 | +0.18 | 0.13 | 0.90 |
| NISAR 8 dates | U-Net, Sentinel-1 sims only | 0.87 | 3.28 | 0.29 | +0.03 | 0.03 | 0.95 |
| NISAR 8 dates | U-Net, fine-tuned on NISAR sims | 0.86 | 3.27 | 0.27 | +0.01 | 0.01 | 0.96 |
| NISAR 11 dates | Classical baseline | 5.92 | 6.20 | 5.91 | +0.17 | 0.09 | 0.90 |
| NISAR 11 dates | U-Net, Sentinel-1 sims only | 0.76 | 3.33 | 0.34 | -0.03 | 0.08 | 0.97 |
| NISAR 11 dates | U-Net, fine-tuned on NISAR sims | 0.75 | 3.32 | 0.32 | -0.07 | 0.07 | 0.97 |
| NISAR 15 dates | Classical baseline | 3.78 | 4.11 | 3.76 | +0.15 | 0.16 | 0.91 |
| NISAR 15 dates | U-Net, Sentinel-1 sims only | 0.77 | 2.95 | 0.31 | +0.02 | 0.20 | 0.96 |
| NISAR 15 dates | U-Net, fine-tuned on NISAR sims | 0.77 | 2.99 | 0.29 | -0.02 | 0.18 | 0.97 |
