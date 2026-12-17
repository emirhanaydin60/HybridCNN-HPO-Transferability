"""Train the six selected models on CIFAR-100 with the CIFAR-10 pipeline."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from torch.utils.data import Subset, random_split
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_cifar10_hybrid_rerun as cifar10_hybrid_rerun
import run_medmnist_transfer as pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "results" / "cifar100_pipeline_rerun"
DATA_ROOT = PROJECT_ROOT / "data"
SEED = 42
TRAIN_SIZE = 45_000
VALIDATION_SIZE = 5_000
TEST_SIZE = 10_000
NUM_CLASSES = 100
MODEL_NAMES = pipeline.MODEL_NAMES
HYBRID_NAMES = tuple(pipeline.SOURCE_RUNS)
BASELINE_NAMES = tuple(name for name in MODEL_NAMES if name not in HYBRID_NAMES)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cifar100():
    datasets_by_resolution = {}
    classes: tuple[str, ...] | None = None
    split_indices = None
    for resolution in (32, 224):
        operations = []
        if resolution != 32:
            operations.append(
                transforms.Resize(
                    (resolution, resolution),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                )
            )
        operations.append(transforms.ToTensor())
        transform = transforms.Compose(operations)
        official_train = datasets.CIFAR100(
            root=str(DATA_ROOT),
            train=True,
            download=True,
            transform=transform,
        )
        official_test = datasets.CIFAR100(
            root=str(DATA_ROOT),
            train=False,
            download=True,
            transform=transform,
        )
        if len(official_train) != 50_000 or len(official_test) != TEST_SIZE:
            raise ValueError(
                f"Unexpected CIFAR-100 split sizes: {len(official_train)} train, "
                f"{len(official_test)} test"
            )
        current_classes = tuple(official_train.classes)
        if (
            len(current_classes) != NUM_CLASSES
            or len(set(current_classes)) != NUM_CLASSES
            or tuple(official_test.classes) != current_classes
        ):
            raise ValueError("Unexpected CIFAR-100 fine-class mapping")
        if classes is not None and current_classes != classes:
            raise ValueError("CIFAR-100 class mapping changed between transforms")
        classes = current_classes
        for split_name, targets in (
            ("train", official_train.targets),
            ("test", official_test.targets),
        ):
            if sorted(set(int(label) for label in targets)) != list(
                range(NUM_CLASSES)
            ):
                raise ValueError(f"Invalid CIFAR-100 fine labels in {split_name}")

        if split_indices is None:
            generator = torch.Generator().manual_seed(SEED)
            train_subset, validation_subset = random_split(
                official_train,
                [TRAIN_SIZE, VALIDATION_SIZE],
                generator=generator,
            )
            split_indices = (
                [int(index) for index in train_subset.indices],
                [int(index) for index in validation_subset.indices],
            )
        train_indices, validation_indices = split_indices
        if set(train_indices).intersection(validation_indices):
            raise ValueError("CIFAR-100 train and validation indices overlap")
        if len(set(train_indices + validation_indices)) != len(official_train):
            raise ValueError("Train/validation split does not cover official train")
        datasets_by_resolution[resolution] = {
            "train": Subset(official_train, train_indices),
            "val": Subset(official_train, validation_indices),
            "test": official_test,
        }

    assert classes is not None and split_indices is not None
    names_by_model = {
        name: pipeline.experiment_resolution(name) for name in MODEL_NAMES
    }
    data_sets_by_model = {
        name: datasets_by_resolution[names_by_model[name]] for name in MODEL_NAMES
    }
    train_indices, validation_indices = split_indices
    split_manifest = {
        "source": "torchvision.datasets.CIFAR100 official train/test splits",
        "torchvision_version": torchvision.__version__,
        "official_train_size": 50_000,
        "train_size": TRAIN_SIZE,
        "validation_size": VALIDATION_SIZE,
        "test_size": TEST_SIZE,
        "split_seed": SEED,
        "split_policy": "random_split 45,000/5,000 from official train split",
        "class_names": list(classes),
        "class_indices": list(range(NUM_CLASSES)),
        "transforms_by_model_resolution": {
            "32": "ToTensor only",
            "224": "bilinear Resize 224x224 then ToTensor",
        },
        "resolution_by_model": names_by_model,
    }
    split_payload = {
        "seed": SEED,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
    }
    return data_sets_by_model, split_manifest, split_payload, list(classes)


def build_configs(
    source_configs: dict[str, dict[str, Any]],
    class_names: list[str],
) -> dict[str, dict[str, Any]]:
    configs = {}
    for model_name in MODEL_NAMES:
        source = source_configs.get(model_name)
        resolution = pipeline.experiment_resolution(model_name)
        protocol = copy.deepcopy(pipeline.TRAINING_SETTINGS)
        protocol["seed"] = SEED
        config = {
            "experiment_id": f"CIFAR100-{model_name}",
            "dataset": "CIFAR100",
            "model": model_name,
            "num_classes": NUM_CLASSES,
            "class_names": class_names,
            "input_size": [3, resolution, resolution],
            "resize": (
                "none; CIFAR-100 images are already 32x32"
                if resolution == 32
                else {
                    "size": [resolution, resolution],
                    "interpolation": "bilinear",
                }
            ),
            "grayscale_to_rgb": False,
            "normalization": (
                "none; ToTensor scales uint8 [0,255] to float32 [0,1]"
            ),
            "training": pipeline.experiment_training_config(source),
            "protocol": protocol,
            "pretrained": False,
            "initialization": "random; no CIFAR-10 checkpoint weights loaded",
            "source_run": source,
        }
        if source is not None:
            hp = source["hyperparameters"]
            config["architecture"] = {
                "in_channels": 3,
                "img_size": 32,
                "shared_conv_kernel_size": hp["shared_conv_kernel_size"],
                "base_filters": hp["base_filters"],
                "dilation": hp["dilation"],
                "final_neurons": hp["final_neurons"],
                "dropout": hp["dropout"],
                "se_ratio": hp["se_ratio"],
                "num_classes": NUM_CLASSES,
            }
        else:
            config["architecture"] = {
                "factory": "torchvision via model_factory.create_model",
                "num_classes": NUM_CLASSES,
                "pretrained": False,
            }
        configs[model_name] = config
    return configs


def update_summaries(entries: dict[str, dict[str, Any]]) -> None:
    rows = []
    for model_name in MODEL_NAMES:
        entry = entries[model_name]
        config = entry["config"]
        metrics = entry.get("metrics", {})
        rows.append(
            {
                "configuration": model_name,
                "status": entry["status"],
                "seed": SEED,
                "input_resolution": config["input_size"][1],
                "accuracy": metrics.get("accuracy"),
                "macro_precision": metrics.get("macro_precision"),
                "macro_recall": metrics.get("macro_recall"),
                "macro_f1": metrics.get("macro_f1"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "test_loss": metrics.get("loss"),
                "best_validation_macro_f1": metrics.get("best_validation_macro_f1"),
                "best_epoch": metrics.get("best_epoch"),
                "trainable_parameters": metrics.get("trainable_parameters"),
                "total_training_seconds": metrics.get("total_training_seconds"),
                "test_evaluation_seconds": metrics.get("test_evaluation_seconds"),
                "run_directory": str(entry["dir"].relative_to(PROJECT_ROOT)),
                "error": entry.get("error"),
            }
        )
    pipeline.write_json(OUTPUT_ROOT / "summary.json", {"runs": rows})
    with (OUTPUT_ROOT / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pipeline.write_json(OUTPUT_ROOT / "results.json", {"experiments": rows})


def validate_completed_run(
    entry: dict[str, Any],
    class_names: list[str],
) -> None:
    run_dir = entry["dir"]
    with (run_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    with (run_dir / "history.json").open("r", encoding="utf-8") as handle:
        history = json.load(handle)["epochs"]
    with (run_dir / "confusion_matrix.json").open(
        "r", encoding="utf-8"
    ) as handle:
        matrix_payload = json.load(handle)
    matrix = np.asarray(matrix_payload["matrix"], dtype=np.int64)
    if matrix.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"Expected a 100x100 confusion matrix, got {matrix.shape}")
    if int(matrix.sum()) != TEST_SIZE:
        raise ValueError(f"Confusion matrix total {matrix.sum()} != {TEST_SIZE}")
    if matrix_payload.get("class_names") != class_names:
        raise ValueError("Confusion matrix class order does not match CIFAR-100")
    recomputed = pipeline.confusion_metrics(matrix)
    for metric_name in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "balanced_accuracy",
    ):
        if not np.isclose(
            recomputed[metric_name], metrics[metric_name], rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"{metric_name} disagrees with confusion matrix for "
                f"{entry['config']['model']}"
            )
    if not np.isclose(
        metrics["macro_recall"], metrics["balanced_accuracy"], rtol=0.0, atol=1e-12
    ):
        raise ValueError("CIFAR-100 balanced accuracy must equal macro recall")
    best_record = max(history, key=lambda item: item["validation_macro_f1"])
    if best_record["epoch"] != metrics["best_epoch"]:
        raise ValueError("Best checkpoint does not match validation Macro-F1 history")
    if not np.isclose(
        best_record["validation_macro_f1"],
        metrics["best_validation_macro_f1"],
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("Best validation Macro-F1 disagrees with history")
    if metrics["trainable_parameters"] != metrics["parameter_count"]:
        raise ValueError("Trainable parameter count disagrees with model parameter count")
    entry["metrics"] = metrics


def render_report(entries: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# CIFAR-100 Six-Model Pipeline Rerun",
        "",
        "This report tracks fresh-scratch runs of all six selected configurations "
        "using the same CIFAR-10 pipeline protocol. This is one run per configuration, "
        "not a statistical comparison.",
        "",
        "## Protocol",
        "",
        "- Official CIFAR-100 train/test splits; official 50,000-image training "
        "split divided into 45,000 train and 5,000 validation examples using seed 42; "
        "official 10,000-image test split held out.",
        "- HybridCNN inputs are 32x32 RGB; torchvision baselines use 224x224 RGB "
        "bilinear resize, matching their CIFAR-10 reruns. All use ToTensor only, "
        "without normalization, augmentation, or pretrained weights.",
        "- Adam, each model's CIFAR-10 baseline or selected HybridCNN learning rate, "
        "batch 32, maximum 50 epochs. Validation Macro-F1 selects checkpoints and "
        "drives ReduceLROnPlateau (factor 0.5, patience 4) and early stopping "
        "(patience 10).",
        "- Python, NumPy, PyTorch, and CUDA seeds are 42; cuDNN deterministic mode "
        "is enabled and benchmark mode disabled. PyTorch global deterministic "
        "algorithms are not enabled, so fully deterministic execution is not guaranteed.",
        "",
        "## Results",
        "",
        "| Model | Status | Resolution | Accuracy | Macro precision | Macro recall | "
        "Macro-F1 | Balanced accuracy | Test loss | Best epoch | Parameters | "
        "Train seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_NAMES:
        entry = entries[model_name]
        metrics = entry.get("metrics", {})
        resolution = entry["config"]["input_size"][1]
        if not metrics:
            lines.append(
                f"| {model_name} | {entry['status']} | {resolution} | — | — | — | "
                "— | — | — | — | — | — |"
            )
            continue
        lines.append(
            f"| {model_name} | {entry['status']} | {resolution} | "
            f"{metrics['accuracy']:.6f} | {metrics['macro_precision']:.6f} | "
            f"{metrics['macro_recall']:.6f} | {metrics['macro_f1']:.6f} | "
            f"{metrics['balanced_accuracy']:.6f} | {metrics['loss']:.6f} | "
            f"{metrics['best_epoch']} | {metrics['trainable_parameters']} | "
            f"{metrics['total_training_seconds']:.2f} |"
        )
    lines.extend(["", "## Run artifacts", ""])
    for model_name in MODEL_NAMES:
        entry = entries[model_name]
        lines.append(
            f"- {model_name}: `{entry['dir'].relative_to(PROJECT_ROOT)}` "
            f"({entry['status']})"
        )
    lines.extend(
        [
            "",
            "CIFAR-10 checkpoints are not used as weights. The three HybridCNN "
            "CIFAR-10 runs provide only the selected architecture and hyperparameter "
            "definitions. No new optimization was performed.",
            "",
        ]
    )
    (OUTPUT_ROOT / "CIFAR100_RERUN_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run() -> int:
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing CIFAR-100 outputs in {OUTPUT_ROOT}"
        )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    source_configs = pipeline.source_configurations()
    cifar10_hybrid_rerun.verify_hyperparameters(source_configs)
    data_sets_by_model, split_manifest, split_indices, class_names = load_cifar100()
    configs = build_configs(source_configs, class_names)
    pipeline.write_json(OUTPUT_ROOT / "split_manifest.json", split_manifest)
    pipeline.write_json(OUTPUT_ROOT / "split_indices.json", split_indices)

    pipeline.set_global_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    study = {
        "study": "CIFAR-100 six-model pipeline rerun",
        "dataset": "CIFAR100",
        "official_train_size": 50_000,
        "official_test_size": TEST_SIZE,
        "train_size": TRAIN_SIZE,
        "validation_size": VALIDATION_SIZE,
        "test_size": TEST_SIZE,
        "seed": SEED,
        "device": str(device),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "training_protocol": pipeline.TRAINING_SETTINGS,
        "selected_hybrid_source_runs": source_configs,
        "all_models_initialized_from_scratch": True,
    }
    pipeline.write_json(OUTPUT_ROOT / "study.json", study)

    entries = {}
    for model_name in MODEL_NAMES:
        run_dir = OUTPUT_ROOT / "runs" / model_name
        run_dir.mkdir(parents=True, exist_ok=False)
        config = configs[model_name]
        pipeline.save_yaml(run_dir / "config.yaml", config)
        pipeline.write_json(
            run_dir / "experiment.json",
            {"experiment_id": config["experiment_id"], "status": "planned"},
        )
        entries[model_name] = {
            "config": config,
            "dir": run_dir,
            "status": "planned",
            "metrics": {},
        }
    update_summaries(entries)
    render_report(entries)

    preflight = []
    for model_name in MODEL_NAMES:
        source = source_configs.get(model_name)
        try:
            result = pipeline.smoke_test(
                "CIFAR100",
                model_name,
                data_sets_by_model[model_name],
                NUM_CLASSES,
                source,
                device,
                SEED,
            )
            expected_shape = [
                32,
                3,
                pipeline.experiment_resolution(model_name),
                pipeline.experiment_resolution(model_name),
            ]
            if result["input_batch_shape"] != expected_shape:
                raise ValueError(
                    f"Unexpected preflight input shape: "
                    f"{result['input_batch_shape']} != {expected_shape}"
                )
            result["class_count"] = NUM_CLASSES
            preflight.append(result)
        except Exception as error:
            preflight.append(
                {
                    "status": "failed",
                    "dataset": "CIFAR100",
                    "model": model_name,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    pipeline.write_json(OUTPUT_ROOT / "preflight.json", {"checks": preflight})
    preflight_failures = [
        check for check in preflight if check["status"] != "passed"
    ]
    if preflight_failures:
        for model_name in MODEL_NAMES:
            entry = entries[model_name]
            failure = next(
                (check for check in preflight_failures if check["model"] == model_name),
                None,
            )
            entry["status"] = "failed" if failure else "blocked"
            if failure:
                entry["error"] = failure["error"]
            pipeline.write_json(
                entry["dir"] / "experiment.json",
                {
                    "experiment_id": entry["config"]["experiment_id"],
                    "status": entry["status"],
                    "phase": "preflight",
                    "error": entry.get("error"),
                },
            )
        update_summaries(entries)
        render_report(entries)
        return 1

    for model_name in MODEL_NAMES:
        entry = entries[model_name]
        config = entry["config"]
        run_dir = entry["dir"]
        source = source_configs.get(model_name)
        entry["status"] = "running"
        pipeline.write_json(
            run_dir / "experiment.json",
            {"experiment_id": config["experiment_id"], "status": "running"},
        )
        update_summaries(entries)
        started = time.perf_counter()
        try:
            metrics = pipeline.train_experiment(
                config,
                run_dir,
                data_sets_by_model[model_name],
                NUM_CLASSES,
                source,
                device,
                epochs=50,
            )
            metrics["trainable_parameters"] = metrics["parameter_count"]
            entry["metrics"] = metrics
            matrix_path = run_dir / "confusion_matrix.json"
            with matrix_path.open("r", encoding="utf-8") as handle:
                matrix_payload = json.load(handle)
            matrix_payload["class_names"] = class_names
            pipeline.write_json(matrix_path, matrix_payload)
            validate_completed_run(entry, class_names)

            pipeline.write_json(
                run_dir / "run_metadata.json",
                {
                    "seed": SEED,
                    "status": "completed",
                    "device": str(device),
                    "cuda_device_name": study["cuda_device_name"],
                    "python_version": platform.python_version(),
                    "torch_version": torch.__version__,
                    "torchvision_version": torchvision.__version__,
                    "numpy_version": np.__version__,
                    "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark,
                    "deterministic_algorithms": (
                        torch.are_deterministic_algorithms_enabled()
                    ),
                    "source_checkpoint_loaded": False,
                    "best_checkpoint_sha256": file_sha256(
                        run_dir / "best_checkpoint.pth"
                    ),
                    "wall_seconds_including_test_evaluation": (
                        time.perf_counter() - started
                    ),
                },
            )
            entry["status"] = "completed"
            pipeline.write_json(
                run_dir / "experiment.json",
                {
                    "experiment_id": config["experiment_id"],
                    "status": "completed",
                    "best_epoch": metrics["best_epoch"],
                },
            )
        except Exception as error:
            entry["status"] = "failed"
            entry["error"] = f"{type(error).__name__}: {error}"
            pipeline.write_json(
                run_dir / "experiment.json",
                {
                    "experiment_id": config["experiment_id"],
                    "status": "failed",
                    "error": entry["error"],
                },
            )
        update_summaries(entries)
        render_report(entries)

    return int(any(entry["status"] != "completed" for entry in entries.values()))


if __name__ == "__main__":
    raise SystemExit(run())
