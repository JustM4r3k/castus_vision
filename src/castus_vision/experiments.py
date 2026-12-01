"""Ultralytics training, evaluation and comparison metadata helpers."""
from __future__ import annotations

import csv
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import yaml

from castus_vision.coco_io import save_json


def train_experiment(config: dict, dataset: dict, resume: bool = False) -> Path:
    from ultralytics import YOLO

    root = Path(config["_root"])
    model_dir = root / "models" / config["experiment"]["name"]
    if model_dir.exists() and not resume:
        raise FileExistsError(f"Model directory already exists: {model_dir}")
    if resume and not (model_dir / "weights" / "last.pt").is_file():
        raise FileNotFoundError(f"Cannot resume; missing {model_dir / 'weights' / 'last.pt'}")
    if not (Path(dataset["output"]) / "data.yaml").is_file():
        raise FileNotFoundError(f"Prepared dataset is incomplete: {dataset['output']}")

    resolved = {key: value for key, value in config.items() if not key.startswith("_")}
    resolved["dataset_build_id"] = dataset["build_id"]
    if resume:
        config_path = model_dir / "config.yaml"
        manifest_path = model_dir / "dataset_manifest.json"
        if not config_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Cannot resume without saved experiment metadata in {model_dir}")
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != resolved:
            raise ValueError("Resume configuration differs from the original saved configuration")
        current_manifest = json.loads(
            (Path(dataset["output"]) / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        if json.loads(manifest_path.read_text(encoding="utf-8")) != current_manifest:
            raise ValueError("Resume dataset manifest differs from the original training dataset")
        previous_metrics_path = model_dir / "metrics.json"
        previous_duration = (
            json.loads(previous_metrics_path.read_text(encoding="utf-8")).get(
                "training_duration_seconds", 0
            )
            if previous_metrics_path.is_file() else 0
        )
    else:
        previous_duration = 0
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
        )
        shutil.copy2(Path(dataset["output"]) / "taxonomy.yaml", model_dir / "taxonomy.yaml")
        shutil.copy2(
            Path(dataset["output"]) / "dataset_manifest.json", model_dir / "dataset_manifest.json"
        )
        shutil.copy2(
            Path(dataset["output"]) / "dataset_summary.json", model_dir / "dataset_summary.json"
        )
    notes = model_dir / "notes.md"
    if not notes.exists():
        notes.write_text(
            f"# Model: {config['experiment']['name']}\n\n"
            "## Purpose\n\n"
            f"{config['experiment'].get('purpose', '(Add purpose.)')}\n\n"
            "## Dataset\n\n"
            f"Build: {dataset['build_id']}\n\n"
            "## Observations\n\n(Add observations here.)\n\n"
            "## Problems\n\n(Add discovered issues here.)\n\n"
            "## Next experiment\n\n(Add planned changes here.)\n",
            encoding="utf-8",
        )

    model_name = config["model"]["pretrained"]
    local_model = root / model_name
    if not Path(model_name).is_absolute() and local_model.is_file():
        model_name = str(local_model)
    if resume:
        model_name = str(model_dir / "weights" / "last.pt")
    model = YOLO(model_name)
    options = dict(config["train"])
    if options.get("device") == "auto":
        options.pop("device")
    started = time.perf_counter()
    result = model.train(
        data=str(Path(dataset["output"]) / "data.yaml"),
        project=str(root / "models"),
        name=config["experiment"]["name"],
        exist_ok=True,
        resume=resume,
        **options,
    )
    weights = model_dir / "weights"
    for filename in ("best.pt", "last.pt"):
        candidate = weights / filename
        if candidate.is_file():
            shutil.copy2(candidate, model_dir / filename)
    if not (model_dir / "best.pt").is_file():
        raise FileNotFoundError(f"Ultralytics did not produce {weights / 'best.pt'}")

    metrics = result if isinstance(result, dict) else getattr(result, "results_dict", {})
    csv_path = model_dir / "results.csv"
    best_epoch = None
    epoch_losses = {}
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if rows:
            mask_map_key = next(
                (key for key in ("metrics/mAP50-95(M)", "metrics/mAP50-95(Mask)") if key in rows[0]),
                None,
            )
            box_map_key = next(
                (key for key in ("metrics/mAP50-95(B)", "metrics/mAP50-95(Box)") if key in rows[0]),
                None,
            )
            if mask_map_key:
                def fitness(row):
                    mask_score = float(row[mask_map_key])
                    return (
                        (mask_score + float(row[box_map_key])) / 2
                        if box_map_key else mask_score
                    )

                best_epoch = int(float(max(rows, key=fitness)["epoch"]))
            epoch_losses = {
                key: float(value) for key, value in rows[-1].items()
                if value not in (None, "") and ("loss" in key.lower())
            }
    if best_epoch is None:
        raise RuntimeError("Could not determine the best epoch from Ultralytics results.csv")
    if not any(key.startswith("train/") for key in epoch_losses) or not any(
        key.startswith("val/") for key in epoch_losses
    ):
        raise RuntimeError("Ultralytics results.csv is missing training or validation losses")
    save_json({
        "training": metrics,
        "training_duration_seconds": previous_duration + time.perf_counter() - started,
        "best_epoch": best_epoch,
        "last_epoch_losses": epoch_losses,
    }, model_dir / "metrics.json")
    if csv_path.is_file():
        shutil.copy2(csv_path, model_dir / "metrics.csv")
    import torch
    import ultralytics
    save_json({
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "architecture": config["model"]["pretrained"],
        "imgsz": config["train"].get("imgsz", 640),
        "seed": config["train"].get("seed"),
    }, model_dir / "environment.json")
    return model_dir


def evaluate_model(
    model_dir: Path, dataset_dir: Path, confidence: float, iou: float, imgsz: int
) -> Path:
    from ultralytics import YOLO

    weights = model_dir / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {weights}")
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    taxonomy = yaml.safe_load((model_dir / "taxonomy.yaml").read_text(encoding="utf-8"))
    benchmark_taxonomy = yaml.safe_load((dataset_dir / "taxonomy.yaml").read_text(encoding="utf-8"))
    if taxonomy.get("classes") != benchmark_taxonomy.get("classes"):
        raise ValueError("Model and benchmark taxonomies differ; evaluation is not compatible")
    data_yaml = dataset_dir / "data.yaml"
    model = YOLO(str(weights))
    result = model.val(
        data=str(data_yaml), split="test", conf=confidence, iou=iou,
        imgsz=imgsz, plots=True, project=str(model_dir / "evaluations"),
        name=dataset_dir.name, exist_ok=False,
    )
    per_class = {}
    names = result.names
    for position, class_id in enumerate(result.box.ap_class_index):
        bp, br, bap50, bap = result.box.class_result(position)
        mp, mr, map50, mapc = result.seg.class_result(position)
        name = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
        per_class[str(name)] = {
            "box": {"precision": float(bp), "recall": float(br), "ap50": float(bap50), "ap50_95": float(bap)},
            "mask": {"precision": float(mp), "recall": float(mr), "ap50": float(map50), "ap50_95": float(mapc)},
        }
    dataset_summary = json.loads(
        (dataset_dir / "dataset_summary.json").read_text(encoding="utf-8")
    )
    report = {
        "benchmark_id": dataset_dir.name,
        "dataset_manifest_sha256": _sha256_file(manifest_path),
        "taxonomy": taxonomy,
        "settings": {"split": "test", "confidence": confidence, "iou": iou, "imgsz": imgsz},
        "box": {"map50": float(result.box.map50), "map50_95": float(result.box.map)},
        "mask": {"map50": float(result.seg.map50), "map50_95": float(result.seg.map)},
        "per_class": per_class,
        "evaluated_images": dataset_summary["splits"]["test"]["images"],
        "evaluated_instances": dataset_summary["splits"]["test"]["instances"],
        "speed_ms_per_image": result.speed,
    }
    evaluation_dir = model_dir / "evaluations" / dataset_dir.name
    report_path = evaluation_dir / "metrics.json"
    save_json(report, report_path)
    return report_path


def compare_models(model_dirs: list[Path], output: Path) -> tuple[Path, Path]:
    records = []
    evaluations_by_model = []
    for model_dir in model_dirs:
        metadata_path = model_dir / "config.yaml"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Model configuration not found: {metadata_path}")
        config = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        metric_files = sorted((model_dir / "evaluations").glob("*/metrics.json"))
        if not metric_files:
            raise FileNotFoundError(f"No saved test evaluation for {model_dir}")
        evaluations = {}
        for path in metric_files:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            evaluations[metrics["benchmark_id"]] = metrics
        evaluations_by_model.append(evaluations)
        training_metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        dataset_summary_path = model_dir / "dataset_summary.json"
        dataset_summary = (
            json.loads(dataset_summary_path.read_text(encoding="utf-8"))
            if dataset_summary_path.is_file() else {}
        )
        training_split = dataset_summary.get("splits", {}).get("train", {})
        records.append({
            "model": model_dir.name,
            "dataset": ", ".join(config["datasets"]),
            "config": config,
            "train": config["train"],
            "architecture": config["model"]["pretrained"],
            "dataset_build_id": config.get("dataset_build_id"),
            "training_duration_seconds": training_metrics.get("training_duration_seconds"),
            "imgsz": config["train"].get("imgsz", 640),
            "training_images": training_split.get("images"),
            "training_instances": training_split.get("instances"),
        })
    shared_benchmarks = set.intersection(
        *(set(evaluations) for evaluations in evaluations_by_model)
    )
    benchmark = sorted(shared_benchmarks)[-1] if shared_benchmarks else None
    for index, record in enumerate(records):
        selected_benchmark = benchmark or sorted(evaluations_by_model[index])[-1]
        metrics = evaluations_by_model[index][selected_benchmark]
        record.update({
            "benchmark": metrics["benchmark_id"],
            "taxonomy": metrics["taxonomy"]["classes"],
            "mask_map50": metrics["mask"]["map50"],
            "mask_map50_95": metrics["mask"]["map50_95"],
            "box_map50": metrics["box"]["map50"],
            "box_map50_95": metrics["box"]["map50_95"],
            "per_class": metrics["per_class"],
        })
        record.pop("config")
    compatible = len({
        (tuple(record["taxonomy"]), record["benchmark"]) for record in records
    }) == 1
    if compatible:
        records.sort(key=lambda record: record["mask_map50"], reverse=True)
        for rank, record in enumerate(records, start=1):
            record["rank"] = rank
    else:
        for record in records:
            record["rank"] = None
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "rank", "model", "dataset", "benchmark", "taxonomy", "mask_map50",
            "mask_map50_95", "box_map50", "box_map50_95", "architecture",
            "dataset_build_id", "training_duration_seconds", "imgsz",
            "training_images", "training_instances",
        ])
        writer.writeheader()
        for record in records:
            row = {key: record[key] for key in writer.fieldnames}
            row["taxonomy"] = " | ".join(record["taxonomy"])
            writer.writerow(row)
    rows = [
        "| Rank | Model | Dataset | Benchmark | Mask mAP50 | Box mAP50 | Directly comparable? |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for record in records:
        rows.append(
            f"| {record['rank'] if compatible else 'n/a'} | {record['model']} | "
            f"{record['dataset']} | {record['benchmark']} | "
            f"{record['mask_map50']:.4f} | {record['box_map50']:.4f} | "
            f"{'yes' if compatible else 'no'} |"
        )
    if not compatible:
        rows.extend(["", "Models use different taxonomies or test benchmarks; scores are not directly comparable."])
    rows.extend(["", "## Per-class metrics", ""])
    for record in records:
        rows.append(f"### {record['model']}")
        rows.append("")
        rows.append("| Class | Mask AP50 | Box AP50 | Mask precision | Mask recall |")
        rows.append("|---|---:|---:|---:|---:|")
        for class_name, class_metrics in record["per_class"].items():
            mask = class_metrics["mask"]
            box = class_metrics["box"]
            rows.append(
                f"| {class_name} | {mask['ap50']:.4f} | {box['ap50']:.4f} | "
                f"{mask['precision']:.4f} | {mask['recall']:.4f} |"
            )
        rows.append("")
    rows.extend(["", "## Training context", ""])
    rows.extend([
        "| Model | Architecture | Input resolution | Train images | Train instances | Duration (seconds) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for record in records:
        rows.append(
            f"| {record['model']} | {record['architecture']} | {record['imgsz']} | "
            f"{record['training_images']} | {record['training_instances']} | "
            f"{record['training_duration_seconds']} |"
        )
    markdown_path = output / "comparison.md"
    markdown_path.write_text("\n".join(rows), encoding="utf-8")
    return markdown_path, csv_path


def _sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
