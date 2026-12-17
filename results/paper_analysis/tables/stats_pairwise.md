| metric | A | B | mean_diff_A_minus_B | W | p_wilcoxon_exact | p_wilcoxon_normal_approx | p_stored_file | p_paired_t | p_paired_t_holm | significant_005 |
|---|---|---|---|---|---|---|---|---|---|---|
| test_acc | GWO | PSO | 0.0087 | 1.0000 | 0.5000 | 0.4227 | 0.4227 | 0.3912 | 1.0000 | False |
| test_acc | GWO | WOA | 0.0158 | 1.0000 | 0.5000 | 0.4227 | 0.4227 | 0.3040 | 1.0000 | False |
| test_acc | GWO | BWRP | 0.0193 | 0.0000 | 0.2500 | 0.1814 | 0.1814 | 0.3281 | 1.0000 | False |
| test_acc | PSO | WOA | 0.0071 | 1.0000 | 0.5000 | 0.4227 | 0.4227 | 0.4095 | 1.0000 | False |
| test_acc | PSO | BWRP | 0.0105 | 0.0000 | 0.2500 | 0.1814 | 0.1814 | 0.2715 | 1.0000 | False |
| test_acc | WOA | BWRP | 0.0035 | 2.0000 | 0.7500 | 0.7893 | 0.7893 | 0.7080 | 1.0000 | False |
| test_f1 | GWO | PSO | 0.0082 | 2.0000 | 0.7500 | 0.7893 |  | 0.4274 | 1.0000 | False |
| test_f1 | GWO | WOA | 0.0154 | 1.0000 | 0.5000 | 0.4227 |  | 0.3128 | 1.0000 | False |
| test_f1 | GWO | BWRP | 0.0191 | 0.0000 | 0.2500 | 0.1814 |  | 0.3349 | 1.0000 | False |
| test_f1 | PSO | WOA | 0.0073 | 1.0000 | 0.5000 | 0.4227 |  | 0.3966 | 1.0000 | False |
| test_f1 | PSO | BWRP | 0.0109 | 0.0000 | 0.2500 | 0.1814 |  | 0.2575 | 1.0000 | False |
| test_f1 | WOA | BWRP | 0.0037 | 2.0000 | 0.7500 | 0.7893 |  | 0.6851 | 1.0000 | False |
| best_search_fitness | GWO | PSO | 0.0014 | 3.0000 | 1.0000 | 1.0000 |  | 0.6899 | 1.0000 | False |
| best_search_fitness | GWO | WOA | 0.0165 | 0.0000 | 0.2500 | 0.1814 |  | 0.1692 | 0.6768 | False |
| best_search_fitness | GWO | BWRP | 0.0196 | 0.0000 | 0.2500 | 0.1814 |  | 0.1059 | 0.5882 | False |
| best_search_fitness | PSO | WOA | 0.0151 | 1.0000 | 0.5000 | 0.4227 |  | 0.2922 | 0.8767 | False |
| best_search_fitness | PSO | BWRP | 0.0182 | 0.0000 | 0.2500 | 0.1814 |  | 0.0980 | 0.5882 | False |
| best_search_fitness | WOA | BWRP | 0.0031 | 2.0000 | 0.7500 | 0.7893 |  | 0.8462 | 1.0000 | False |

*Wilcoxon signed-rank with n=3 pairs: the smallest attainable two-sided exact p is 0.25, so the test can never reach 0.05. Stored file values (test_acc only) reproduce the normal approximation WITH continuity correction (verified). Paired t assumes normal differences (untestable with n=3). Holm applied across the 6 paired-t tests per metric.*
