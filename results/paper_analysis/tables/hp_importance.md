| dataset | n_unique_configs | cv | hyperparameter | perm_importance_mean | perm_importance_sd_over_folds | cv_r2_mean | cv_r2_sd | pd_main_effect_variance_fraction |
|---|---|---|---|---|---|---|---|---|
| main | 1396 | random5 | Kernel size | 0.0172 | 0.0042 | 0.8970 | 0.0115 | 0.0031 |
| main | 1396 | random5 | Base filters | 0.9764 | 0.0685 | 0.8970 | 0.0115 | 0.4906 |
| main | 1396 | random5 | Dilation | 0.1190 | 0.0172 | 0.8970 | 0.0115 | 0.0711 |
| main | 1396 | random5 | Final neurons | 0.0036 | 0.0010 | 0.8970 | 0.0115 | 0.0006 |
| main | 1396 | random5 | Dropout | 0.0499 | 0.0082 | 0.8970 | 0.0115 | 0.0247 |
| main | 1396 | random5 | Learning rate (log10) | 0.2205 | 0.0223 | 0.8970 | 0.0115 | 0.0896 |
| main | 1396 | random5 | Batch size | 0.0377 | 0.0087 | 0.8970 | 0.0115 | 0.0149 |
| main | 1396 | random5 | SE ratio | -0.0007 | 0.0004 | 0.8970 | 0.0115 | 0.0000 |
| main | 1396 | grouped_by_run5 | Kernel size | 0.0123 | 0.0051 | 0.8537 | 0.0461 | 0.0031 |
| main | 1396 | grouped_by_run5 | Base filters | 0.8747 | 0.2969 | 0.8537 | 0.0461 | 0.4906 |
| main | 1396 | grouped_by_run5 | Dilation | 0.1622 | 0.0855 | 0.8537 | 0.0461 | 0.0711 |
| main | 1396 | grouped_by_run5 | Final neurons | 0.0086 | 0.0168 | 0.8537 | 0.0461 | 0.0006 |
| main | 1396 | grouped_by_run5 | Dropout | 0.0298 | 0.0104 | 0.8537 | 0.0461 | 0.0247 |
| main | 1396 | grouped_by_run5 | Learning rate (log10) | 0.2455 | 0.1121 | 0.8537 | 0.0461 | 0.0896 |
| main | 1396 | grouped_by_run5 | Batch size | 0.0447 | 0.0160 | 0.8537 | 0.0461 | 0.0149 |
| main | 1396 | grouped_by_run5 | SE ratio | -0.0014 | 0.0020 | 0.8537 | 0.0461 | 0.0000 |

*Random forest (300 trees, min_samples_leaf=2) on unique configurations; permutation importance = drop in held-out R2 (10 repeats per fold, 5 folds; grouped CV holds out whole runs). PD main-effect fraction = variance of 1-D partial dependence / variance of RF predictions. Candidates come from optimiser-guided search, not a uniform design; importances describe the sampled region only.*
