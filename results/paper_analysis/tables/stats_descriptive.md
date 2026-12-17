| metric | algorithm | n | mean | std | boot_ci_lo | boot_ci_hi | t_ci_lo | t_ci_hi | min | max |
|---|---|---|---|---|---|---|---|---|---|---|
| Best search fitness (6-epoch val. acc.) | GWO | 3 | 0.8061 | 0.0101 | 0.7968 | 0.8168 | 0.7810 | 0.8311 | 0.7968 | 0.8168 |
| Best search fitness (6-epoch val. acc.) | PSO | 3 | 0.8047 | 0.0062 | 0.7976 | 0.8094 | 0.7892 | 0.8202 | 0.7976 | 0.8094 |
| Best search fitness (6-epoch val. acc.) | WOA | 3 | 0.7895 | 0.0236 | 0.7692 | 0.8154 | 0.7309 | 0.8481 | 0.7692 | 0.8154 |
| Best search fitness (6-epoch val. acc.) | BWRP | 3 | 0.7865 | 0.0062 | 0.7794 | 0.7910 | 0.7711 | 0.8019 | 0.7794 | 0.7910 |
| Test accuracy | GWO | 3 | 0.8671 | 0.0153 | 0.8499 | 0.8793 | 0.8290 | 0.9052 | 0.8499 | 0.8793 |
| Test accuracy | PSO | 3 | 0.8584 | 0.0109 | 0.8500 | 0.8707 | 0.8314 | 0.8854 | 0.8500 | 0.8707 |
| Test accuracy | WOA | 3 | 0.8513 | 0.0227 | 0.8332 | 0.8768 | 0.7949 | 0.9077 | 0.8332 | 0.8768 |
| Test accuracy | BWRP | 3 | 0.8479 | 0.0192 | 0.8300 | 0.8681 | 0.8003 | 0.8955 | 0.8300 | 0.8681 |
| Test macro-F1 | GWO | 3 | 0.8665 | 0.0157 | 0.8488 | 0.8788 | 0.8274 | 0.9056 | 0.8488 | 0.8788 |
| Test macro-F1 | PSO | 3 | 0.8583 | 0.0110 | 0.8501 | 0.8708 | 0.8311 | 0.8856 | 0.8501 | 0.8708 |
| Test macro-F1 | WOA | 3 | 0.8511 | 0.0227 | 0.8331 | 0.8766 | 0.7947 | 0.9075 | 0.8331 | 0.8766 |
| Test macro-F1 | BWRP | 3 | 0.8474 | 0.0195 | 0.8294 | 0.8682 | 0.7990 | 0.8959 | 0.8294 | 0.8682 |

*n=3 seeds per algorithm; std with ddof=1; bootstrap = percentile, 10000 resamples of the 3 values (degenerate for n=3, bounded by min/max); t-CI uses t(2)=4.303.*
