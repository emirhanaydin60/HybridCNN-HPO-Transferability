| algorithm | mean_epoch_s | median_epoch_s | mean_params_M | frac_candidates_256_filters | frac_candidates_batch32 | est_6epoch_training_share | non_epoch_overhead_s_per_trained_candidate | cache_hit_cost_s_total |
|---|---|---|---|---|---|---|---|---|
| GWO | 111.728 | 121.254 | 3.200 | 0.571 | 0.728 | 1.000 | 0.051 | 0.000 |
| PSO | 117.687 | 126.787 | 3.201 | 0.806 | 0.827 | 1.000 | 0.022 | 0.000 |
| WOA | 104.138 | 45.394 | 3.152 | 0.379 | 0.565 | 1.000 | 0.018 | 0.000 |
| BWRP | 124.479 | 118.915 | 3.836 | 0.494 | 0.610 | 1.000 | -0.001 | 0.000 |

*Epoch time estimated from log timestamps (epoch 1 -> 6). 'Overhead' = time between consecutive candidate log lines not explained by 6 epochs of training (data-loader start, validation pass, optimiser update, cache lookup); it cannot be split further from logs.*
