# Do Cheap Searches Generalize? Transferability of Metaheuristic-Optimized CNN Hyperparameters Across Epochs and Datasets — code and data

Four metaheuristics (GWO, PSO, WOA, and BWRP) tune eight HybridCNN hyperparameters on CIFAR-10 using three seeds (42, 43, and 44) and a six-epoch fitness evaluation. The best configurations are retrained with a 50-epoch budget and transferred to CIFAR-100, DermaMNIST, and OrganSMNIST.

**Naming note.** BWRP (Best–Worst and Random-Peer based optimization; implemented in optimizers/rao.py, results folder RAO). The paper uses BWRP, while the code and saved results use RAO.

## Repository structure

- `config.py` defines experiment defaults and the hyperparameter search space.
- `data_loader.py` loads datasets and builds data splits and loaders.
- `experiment_runner.py` runs hyperparameter search, final training, and evaluation.
- `metrics.py` contains training, evaluation, and confusion-matrix routines.
- `model.py` defines HybridCNN, and `model_factory.py` constructs HybridCNN and baseline models.
- `train.py` calls the experiment runner with the same CLI.
- `utils.py` provides seeding, logging, and JSON helpers.
- `plotting.py` produces experiment plots, and `plot_colors.py` defines the algorithm palette.
- `research_analysis.py` aggregates experiment results and builds the runner's final report.
- `requirements.txt` lists project dependencies.
- `README.md` documents the repository, and `.gitignore` excludes local data, checkpoints, and caches.
- `optimizers/` contains the shared optimizer interface (`optimizers/base_optimizer.py`) and four implementations (`optimizers/gwo.py`, `optimizers/pso.py`, `optimizers/woa.py`, and `optimizers/rao.py`).
- `scripts/` contains the CIFAR-10 HybridCNN rerun (`scripts/run_cifar10_hybrid_rerun.py`), the CIFAR-100 six-model rerun (`scripts/run_cifar100_all_models_rerun.py`), and the MedMNIST transfer study (`scripts/run_medmnist_transfer.py`).
  - `scripts/paper_analysis/` contains candidate parsing, statistical, cost, and transfer analyses and figure scripts. `scripts/paper_analysis/run_all.py` runs the analysis steps.
- `results/` contains archived experiment data and analysis outputs.
  - `results/main_experiment/` contains the CIFAR-10 searches, final training summaries, and the main run log. BWRP runs are stored in `results/main_experiment/RAO/`.
  - `results/medmnist_transfer/` contains DermaMNIST and OrganSMNIST transfer results.
  - `results/cifar10_pipeline_rerun/` contains the selected HybridCNN reruns on CIFAR-10.
  - `results/cifar10_baseline_pipeline_rerun/` contains the CIFAR-10 baseline reruns.
  - `results/cifar100_pipeline_rerun/` contains the HybridCNN and baseline reruns on CIFAR-100.
  - `results/paper_analysis/` contains generated tables and figures.
- `misc/` contains the editable HybridCNN diagram (`misc/HybridCNN-Diagram.drawio`) and its PNG export (`misc/HybridCNN-Diagram.drawio.png`).

## Reproducing the analyses (CPU only)

From the repository root, use Python 3.10 or newer and install the project dependencies plus pandas, SciPy, and scikit-learn. Matplotlib is listed in `requirements.txt`, and CPU builds of PyTorch and torchvision are sufficient.

```sh
python -m pip install -r requirements.txt pandas scipy scikit-learn
python -I scripts/paper_analysis/run_all.py
python -I scripts/paper_analysis/p09_ea_figures.py en
python -I scripts/paper_analysis/p09_ea_figures.py tr
python -I scripts/paper_analysis/p10_supp_figures.py en
python -I scripts/paper_analysis/p10_supp_figures.py tr
```

The analyses read stored CSV and JSON files under `results/`. The first step builds candidate tables from `results/main_experiment/run.log` and checks them against the per-run summaries. Outputs are written under `results/paper_analysis/`. No retraining is required.

## How the experiments were run

The saved configuration in `results/main_experiment/config_used.json` records a population of 8, 15 iterations, and three runs per optimizer. The current runner increments the starting seed by one for each run. This command uses the current CLI with those settings and the six- and 50-epoch budgets.

```sh
python train.py --dataset cifar10 --runs 3 --random-seed 42 --population-size 8 --iteration-count 15 --search-epochs 6 --final-epochs 50
```

`train.py` and `experiment_runner.py` accept the same options. By default all four optimizers run. Use `--optimizer` with `gwo`, `pso`, `woa`, or `rao` to select one. Use `--config` for a JSON configuration and `--results-dir` to direct new outputs. Other overrides include `--batch-size`, `--learning-rate`, `--subset-size`, `--patience`, `--train-size`, `--val-size`, `--num-workers`, and `--data-dir`.

The rerun and transfer scripts expose these entry points.

```sh
python scripts/run_cifar10_hybrid_rerun.py
python scripts/run_cifar100_all_models_rerun.py
python scripts/run_medmnist_transfer.py --epochs 50
```

The CIFAR-10 script also accepts `--finalize-existing` to rebuild reports from existing artifacts. The CIFAR-100 script uses settings defined in the script. The MedMNIST script accepts `--smoke-only` to verify the official splits and run one-batch checks.

`scripts/run_medmnist_transfer.py` reads the selected CIFAR-10 source runs from `results/main_experiment/<ALGORITHM>/run_XX/best_model.pth`. These checkpoints are not included in this repository, so the transfer script cannot run from this checkout as is. The CIFAR-10 and CIFAR-100 rerun scripts build fresh models and do not load these checkpoints. The files under `results/` are the archived outputs of the original runs; because the code was refactored afterwards, a rerun may not reproduce them bit for bit.

## Datasets

Datasets are not included. CIFAR-10 and CIFAR-100 are downloaded automatically via torchvision; MedMNIST v2 datasets (DermaMNIST, OrganSMNIST) via the medmnist package.
