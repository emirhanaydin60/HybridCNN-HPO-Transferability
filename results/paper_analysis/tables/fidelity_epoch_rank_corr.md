| dataset | n | epoch_k | target | spearman | ci_lo | ci_hi | pearson |
|---|---|---|---|---|---|---|---|
| main (all trained evaluations) | 1468 | 1 | epoch-6 val. acc. | 0.5343 | 0.4970 | 0.5725 | 0.6212 |
| main (all trained evaluations) | 1468 | 1 | fitness = max over 6 epochs | 0.5470 | 0.5058 | 0.5815 | 0.6338 |
| main (all trained evaluations) | 1468 | 2 | epoch-6 val. acc. | 0.6766 | 0.6458 | 0.7057 | 0.7766 |
| main (all trained evaluations) | 1468 | 2 | fitness = max over 6 epochs | 0.6897 | 0.6585 | 0.7180 | 0.7894 |
| main (all trained evaluations) | 1468 | 3 | epoch-6 val. acc. | 0.7969 | 0.7725 | 0.8177 | 0.8786 |
| main (all trained evaluations) | 1468 | 3 | fitness = max over 6 epochs | 0.8076 | 0.7843 | 0.8281 | 0.8888 |
| main (all trained evaluations) | 1468 | 4 | epoch-6 val. acc. | 0.8517 | 0.8330 | 0.8674 | 0.9086 |
| main (all trained evaluations) | 1468 | 4 | fitness = max over 6 epochs | 0.8631 | 0.8450 | 0.8783 | 0.9209 |
| main (all trained evaluations) | 1468 | 5 | epoch-6 val. acc. | 0.8737 | 0.8571 | 0.8872 | 0.9279 |
| main (all trained evaluations) | 1468 | 5 | fitness = max over 6 epochs | 0.8952 | 0.8822 | 0.9077 | 0.9452 |
| main / GWO | 371 | 1 | epoch-6 val. acc. | 0.4673 |  |  | 0.5923 |
| main / GWO | 371 | 2 | epoch-6 val. acc. | 0.5925 |  |  | 0.7516 |
| main / GWO | 371 | 3 | epoch-6 val. acc. | 0.7217 |  |  | 0.8584 |
| main / GWO | 371 | 4 | epoch-6 val. acc. | 0.7990 |  |  | 0.9057 |
| main / GWO | 371 | 5 | epoch-6 val. acc. | 0.8570 |  |  | 0.9321 |
| main / PSO | 381 | 1 | epoch-6 val. acc. | 0.3879 |  |  | 0.5933 |
| main / PSO | 381 | 2 | epoch-6 val. acc. | 0.4967 |  |  | 0.7416 |
| main / PSO | 381 | 3 | epoch-6 val. acc. | 0.6202 |  |  | 0.8643 |
| main / PSO | 381 | 4 | epoch-6 val. acc. | 0.6775 |  |  | 0.8928 |
| main / PSO | 381 | 5 | epoch-6 val. acc. | 0.6903 |  |  | 0.9019 |
| main / WOA | 354 | 1 | epoch-6 val. acc. | 0.5776 |  |  | 0.6763 |
| main / WOA | 354 | 2 | epoch-6 val. acc. | 0.7731 |  |  | 0.8239 |
| main / WOA | 354 | 3 | epoch-6 val. acc. | 0.8773 |  |  | 0.9065 |
| main / WOA | 354 | 4 | epoch-6 val. acc. | 0.9136 |  |  | 0.9332 |
| main / WOA | 354 | 5 | epoch-6 val. acc. | 0.9311 |  |  | 0.9476 |
| main / BWRP | 362 | 1 | epoch-6 val. acc. | 0.4750 |  |  | 0.4924 |
| main / BWRP | 362 | 2 | epoch-6 val. acc. | 0.5679 |  |  | 0.6319 |
| main / BWRP | 362 | 3 | epoch-6 val. acc. | 0.6992 |  |  | 0.7807 |
| main / BWRP | 362 | 4 | epoch-6 val. acc. | 0.7270 |  |  | 0.8021 |
| main / BWRP | 362 | 5 | epoch-6 val. acc. | 0.7497 |  |  | 0.8358 |
| main, within-population (run x iteration, >=5 trained) | 186 | 1 | epoch-6 val. acc. | 0.3784 | -0.3988 | 0.8899 |  |
| main, within-population (run x iteration, >=5 trained) | 186 | 2 | epoch-6 val. acc. | 0.4305 | -0.4464 | 0.9568 |  |
| main, within-population (run x iteration, >=5 trained) | 186 | 3 | epoch-6 val. acc. | 0.5084 | -0.3750 | 0.9851 |  |
| main, within-population (run x iteration, >=5 trained) | 186 | 4 | epoch-6 val. acc. | 0.5571 | -0.3214 | 0.9762 |  |
| main, within-population (run x iteration, >=5 trained) | 186 | 5 | epoch-6 val. acc. | 0.5215 | -0.4524 | 1.0000 |  |

*Pooled rows: CI = percentile bootstrap over candidates (2000 resamples). Within-population rows: mean of per-population Spearman, interval = 2.5-97.5% range ACROSS populations (not a CI of the mean). Candidates are not independent.*
