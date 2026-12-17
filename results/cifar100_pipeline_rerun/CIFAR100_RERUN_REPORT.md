# CIFAR-100 Six-Model Pipeline Rerun

This report tracks fresh-scratch runs of all six selected configurations using the same CIFAR-10 pipeline protocol. This is one run per configuration, not a statistical comparison.

## Protocol

- Official CIFAR-100 train/test splits; official 50,000-image training split divided into 45,000 train and 5,000 validation examples using seed 42; official 10,000-image test split held out.
- HybridCNN inputs are 32x32 RGB; torchvision baselines use 224x224 RGB bilinear resize, matching their CIFAR-10 reruns. All use ToTensor only, without normalization, augmentation, or pretrained weights.
- Adam, each model's CIFAR-10 baseline or selected HybridCNN learning rate, batch 32, maximum 50 epochs. Validation Macro-F1 selects checkpoints and drives ReduceLROnPlateau (factor 0.5, patience 4) and early stopping (patience 10).
- Python, NumPy, PyTorch, and CUDA seeds are 42; cuDNN deterministic mode is enabled and benchmark mode disabled. PyTorch global deterministic algorithms are not enabled, so fully deterministic execution is not guaranteed.

## Results

| Model | Status | Resolution | Accuracy | Macro precision | Macro recall | Macro-F1 | Balanced accuracy | Test loss | Best epoch | Parameters | Train seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HybridCNN_GWO_Run1 | completed | 32 | 0.586500 | 0.591637 | 0.586500 | 0.586805 | 0.586500 | 3.078494 | 50 | 7452548 | 11794.54 |
| HybridCNN_GWO_Run3 | completed | 32 | 0.596800 | 0.604810 | 0.596800 | 0.598071 | 0.596800 | 2.800572 | 49 | 3262372 | 6269.23 |
| HybridCNN_WOA_Run3 | completed | 32 | 0.572300 | 0.580731 | 0.572300 | 0.574501 | 0.572300 | 3.081660 | 45 | 7423268 | 11610.54 |
| efficientnet-b0 | completed | 224 | 0.652400 | 0.657947 | 0.652400 | 0.652905 | 0.652400 | 2.228650 | 45 | 4135648 | 9347.27 |
| mobilenetv3-large | completed | 224 | 0.622000 | 0.621822 | 0.622000 | 0.619749 | 0.622000 | 3.255838 | 49 | 4330132 | 6216.27 |
| shufflenetv2-1.5x | completed | 224 | 0.606600 | 0.608437 | 0.606600 | 0.605299 | 0.606600 | 2.638204 | 43 | 2581124 | 4824.83 |

## Run artifacts

- HybridCNN_GWO_Run1: `results\cifar100_pipeline_rerun\runs\HybridCNN_GWO_Run1` (completed)
- HybridCNN_GWO_Run3: `results\cifar100_pipeline_rerun\runs\HybridCNN_GWO_Run3` (completed)
- HybridCNN_WOA_Run3: `results\cifar100_pipeline_rerun\runs\HybridCNN_WOA_Run3` (completed)
- efficientnet-b0: `results\cifar100_pipeline_rerun\runs\efficientnet-b0` (completed)
- mobilenetv3-large: `results\cifar100_pipeline_rerun\runs\mobilenetv3-large` (completed)
- shufflenetv2-1.5x: `results\cifar100_pipeline_rerun\runs\shufflenetv2-1.5x` (completed)

CIFAR-10 checkpoints are not used as weights. The three HybridCNN CIFAR-10 runs provide only the selected architecture and hyperparameter definitions. No new optimization was performed.
