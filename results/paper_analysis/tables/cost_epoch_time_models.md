| dataset | n | term | coef_log_epoch_time_per_unit | std_coef | ols_r2 | rf_grouped_cv_r2 |
|---|---|---|---|---|---|---|
| main candidates | 1468 | log2 base filters | 0.7122 | 0.8229 | 0.9495 | 0.9996 |
| main candidates | 1468 | log2 batch size | -0.0834 | -0.0456 | 0.9495 | 0.9996 |
| main candidates | 1468 | kernel size | 0.2173 | 0.2942 | 0.9495 | 0.9996 |
| main candidates | 1468 | dilation | -0.0612 | -0.0393 | 0.9495 | 0.9996 |
| main candidates | 1468 | log2 final neurons | -0.0119 | -0.0100 | 0.9495 | 0.9996 |
| main candidates | 1468 | SE ratio | 0.0021 | 0.0084 | 0.9495 | 0.9996 |
| main candidates | 1468 | dropout | 0.0548 | 0.0091 | 0.9495 | 0.9996 |

*OLS of ln(seconds per epoch) on configuration; for 'log2 base filters' the coefficient equals the exponent e in time ~ filters^e. RF R2 is grouped 5-fold CV over runs.*
