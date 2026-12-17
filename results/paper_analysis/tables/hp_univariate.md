| hyperparameter | spearman_rho | spearman_p | kruskal_H | kruskal_p | best_level | mean_fitness_by_level |
|---|---|---|---|---|---|---|
| Kernel size | -0.1506 | 1.583e-08 | 32.19 | 1.022e-07 | 3 | 3:0.747(n=849); 5:0.735(n=415); 7:0.727(n=132) |
| Base filters | 0.7 | 5.016e-206 | 710.3 | 2.043e-152 | 256 | 16:0.597(n=46); 32:0.660(n=76); 64:0.706(n=192); 128:0.742(n=256); 256:0.766(n=826) |
| Dilation | -0.3721 | 4.533e-47 | 243.2 | 1.534e-53 | 1 | 1:0.753(n=548); 2:0.743(n=716); 3:0.687(n=132) |
| Final neurons | 0.1424 | 9.168e-08 | 29.2 | 4.568e-07 | 512 | 128:0.735(n=493); 256:0.740(n=406); 512:0.749(n=497) |
| Dropout | -0.3846 | 1.913e-50 |  |  |  |  |
| Learning rate | -0.1955 | 1.716e-13 |  |  |  |  |
| Batch size | -0.4873 | 3.624e-84 | 332.6 | 6.032e-73 | 32 | 32:0.756(n=991); 64:0.712(n=365); 128:0.670(n=40) |
| SE ratio | 0.004095 | 0.8785 | 112.9 | 3.108e-25 | 16 | 4:0.745(n=686); 8:0.731(n=517); 16:0.756(n=193) |

*Unique configurations pooled over algorithms; p-values are descriptive (non-i.i.d., optimiser-guided samples).*
