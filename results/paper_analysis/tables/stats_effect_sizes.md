| metric | algorithm | mean_diff_vs_GWO | hedges_g_vs_GWO | cliffs_delta_vs_GWO | cliffs_magnitude | paired_dz | seeds_better_than_GWO |
|---|---|---|---|---|---|---|---|
| Best search fitness (6-epoch val. acc.) | PSO | -0.0014 | -0.1336 | 0.1111 | negligible | -0.2663 | 2 |
| Best search fitness (6-epoch val. acc.) | WOA | -0.0165 | -0.7291 | -0.5556 | large | -1.2188 | 0 |
| Best search fitness (6-epoch val. acc.) | BWRP | -0.0196 | -1.8737 | -1.0000 | large | -1.6304 | 0 |
| Test accuracy | PSO | -0.0087 | -0.5252 | -0.3333 | medium | -0.6266 | 1 |
| Test accuracy | WOA | -0.0158 | -0.6523 | -0.5556 | large | -0.7914 | 1 |
| Test accuracy | BWRP | -0.0193 | -0.8881 | -0.7778 | large | -0.7407 | 0 |
| Test macro-F1 | PSO | -0.0082 | -0.4810 | -0.3333 | medium | -0.5702 | 1 |
| Test macro-F1 | WOA | -0.0154 | -0.6316 | -0.5556 | large | -0.7724 | 1 |
| Test macro-F1 | BWRP | -0.0191 | -0.8612 | -0.7778 | large | -0.7272 | 0 |

*Positive = algorithm better than GWO. Hedges g: pooled-SD, small-sample corrected, n=3 vs 3 (very imprecise). Cliff's delta over 9 pairs. dz = mean/sd of seed-matched differences.*
