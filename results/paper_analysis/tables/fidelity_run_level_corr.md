| subset | x | y | n | pearson_r | pearson_p | spearman_rho | spearman_p | spearman_boot_lo | spearman_boot_hi |
|---|---|---|---|---|---|---|---|---|---|
| main (12 runs) | fitness_6ep | test_acc | 12 | 0.8263 | 0.000923 | 0.8392 | 0.0006428 | 0.5053 | 1 |
| main (12 runs) | val_50ep | test_acc | 12 | 0.9498 | 2.318e-06 | 0.8741 | 0.0002007 | 0.5269 | 1 |
| main (12 runs) | fitness_6ep | val_50ep | 12 | 0.7812 | 0.002697 | 0.8042 | 0.001615 | 0.3093 | 0.9574 |

*fitness_6ep = best 6-epoch search fitness of the run; val_50ep = best 50-epoch validation/monitor accuracy; test_acc = 50-epoch test accuracy. Runs share seeds/initial populations and select similar configurations, so they are not independent; restricted range (most selected configs have 256 filters, batch 32).*
