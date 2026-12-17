| Model | Input | CIFAR-10 Acc | CIFAR-10 F1 | CIFAR-100 Acc | CIFAR-100 F1 | DermaMNIST Acc | DermaMNIST F1 | OrganSMNIST Acc | OrganSMNIST F1 | Params (CIFAR-10, M) |
|---|---|---|---|---|---|---|---|---|---|---|
| HybridCNN_GWO_Run1 | 32 | 0.8779 | 0.8783 | 0.5865 | 0.5868 | 0.7521 | 0.5303 | 0.8091 | 0.7706 | 7.4294 |
| HybridCNN_GWO_Run3 | 32 | 0.8624 | 0.8634 | 0.5968 | 0.5981 | 0.7666 | 0.5327 | 0.8011 | 0.7606 | 3.2392 |
| HybridCNN_WOA_Run3 | 32 | 0.8753 | 0.8754 | 0.5723 | 0.5745 | 0.7546 | 0.5491 | 0.8106 | 0.7770 | 7.4117 |
| efficientnet-b0 | 224 | 0.9093 | 0.9091 | 0.6524 | 0.6529 | 0.7636 | 0.5243 | 0.8190 | 0.7797 | 4.0204 |
| mobilenetv3-large | 224 | 0.8943 | 0.8941 | 0.6220 | 0.6197 | 0.6953 | 0.4190 | 0.8151 | 0.7731 | 4.2148 |
| shufflenetv2-1.5x | 224 | 0.8712 | 0.8710 | 0.6066 | 0.6053 | 0.7312 | 0.4608 | 0.7902 | 0.7509 | 2.4889 |

*Single run (seed 42) per cell; no repeated trials, no significance testing. HybridCNN inputs are 32x32, torchvision baselines 224x224 (from scratch, ToTensor only); differences in resolution confound model comparisons. HybridCNN rows are CIFAR-10-optimised configurations (GWO run 1 and 3, WOA run 3); PSO/BWRP configurations were not transferred.*
