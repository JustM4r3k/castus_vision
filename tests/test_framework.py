import json
import sys
import types

import pytest
import yaml
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from castus_vision.annotations import normalize_annotation
from castus_vision.configuration import load_experiment_config
from castus_vision.data.build import build_dataset
from castus_vision.data.import_coco import _validate_source_structure
from castus_vision.data.mask_export import decode_segmentation
from scripts.convert_to_coco import convert_labelme, import_coco as convert_coco
from castus_vision.experiments import compare_models, train_experiment


def test_configuration_validates_split_and_reads_taxonomy(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "taxonomy.yaml").write_text(
        "name: one\nclasses:\n  - litter\n", encoding="utf-8"
    )
    config_path = tmp_path / "config" / "train.yaml"
    config_path.write_text(yaml.safe_dump({
        "experiment": {"name": "small"},
        "taxonomy": "config/taxonomy.yaml",
        "datasets": ["tiny"],
        "split": {"train": 0.8, "val": 0.1, "test": 0.1, "seed": 1},
        "model": {"pretrained": "model.pt"},
        "train": {"epochs": 1},
    }), encoding="utf-8")
    assert load_experiment_config(config_path)["experiment"]["name"] == "small"
    invalid = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    invalid["split"]["test"] = 0.3
    config_path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1"):
        load_experiment_config(config_path)


def test_nested_experiment_config_resolves_repository_root(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (tmp_path / "config" / "experiments").mkdir(parents=True)
    (tmp_path / "config" / "taxonomy.yaml").write_text(
        "classes:\n  - litter\n", encoding="utf-8"
    )
    config_path = tmp_path / "config" / "experiments" / "nested.yaml"
    config_path.write_text(yaml.safe_dump({
        "experiment": {"name": "nested"},
        "taxonomy": "config/taxonomy.yaml",
        "datasets": ["tiny"],
        "split": {"train": 1, "val": 0, "test": 0},
        "model": {"pretrained": "model.pt"},
        "train": {"epochs": 1},
    }), encoding="utf-8")
    assert load_experiment_config(config_path)["_root"] == str(tmp_path)


def test_coco_validation_rejects_dangling_annotation(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "a.png", "width": 10, "height": 10}],
        "categories": [{"id": 1, "name": "can"}],
        "annotations": [{"id": 1, "image_id": 2, "category_id": 1, "segmentation": []}],
    }
    with pytest.raises(ValueError, match="unknown image"):
        _validate_source_structure(coco, tmp_path / "annotations.json")


def test_build_creates_deterministic_dynamic_class_dataset(tmp_path):
    dataset = tmp_path / "datasets" / "tiny"
    (dataset / "images").mkdir(parents=True)
    Image.new("RGB", (40, 40), (120, 25, 30)).save(dataset / "images" / "one.png")
    (dataset / "annotations.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "one.png", "width": 40, "height": 40}],
        "categories": [{"id": 7, "name": "Tin"}],
        "annotations": [{
            "id": 3, "image_id": 1, "category_id": 7,
            "segmentation": [[3, 3, 20, 3, 20, 20, 3, 20]],
            "bbox": [3, 3, 17, 17], "area": 289, "iscrowd": 0,
        }],
    }), encoding="utf-8")
    (dataset / "mapping.yaml").write_text("labels:\n  Tin: can\n", encoding="utf-8")
    (tmp_path / "config").mkdir()
    taxonomy = tmp_path / "config" / "taxonomy.yaml"
    taxonomy.write_text("name: one\nclasses:\n  - can\n", encoding="utf-8")
    config_path = tmp_path / "config" / "train.yaml"
    config_path.write_text(yaml.safe_dump({
        "experiment": {"name": "small"},
        "taxonomy": "config/taxonomy.yaml",
        "datasets": ["tiny"],
        "split": {"train": 1, "val": 0, "test": 0, "seed": 42},
        "model": {"pretrained": "model.pt"},
        "train": {"epochs": 1},
    }), encoding="utf-8")
    config = load_experiment_config(config_path)
    dry = build_dataset(config, dry_run=True)
    assert not (tmp_path / "final_dataset").exists()
    created = build_dataset(config)
    assert created["build_id"] == dry["build_id"]
    dataset_dir = tmp_path / "final_dataset" / created["build_id"]
    data = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data["path"] == str(dataset_dir.resolve())
    assert (dataset_dir / data["val"]).is_dir()
    label = (
        dataset_dir / "labels" / "train" / "tiny" / "one.txt"
    )
    assert label.is_file() and label.read_text(encoding="utf-8").startswith("0 ")
    assert build_dataset(config)["already_built"]
    label.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="files differ"):
        build_dataset(config)


def test_labelme_polygon_conversion_preserves_instances_and_rejects_rectangles(tmp_path):
    source = tmp_path / "incoming"
    source.mkdir()
    Image.new("RGB", (20, 20)).save(source / "image.png")
    (source / "image.json").write_text(json.dumps({
        "imagePath": "image.png",
        "imageWidth": 20,
        "imageHeight": 20,
        "shapes": [{
            "label": "Bottle",
            "shape_type": "polygon",
            "points": [[2, 2], [12, 2], [12, 12], [2, 12]],
        }],
    }), encoding="utf-8")
    output = convert_labelme(source, "labelme", tmp_path / "datasets")
    coco = json.loads((output / "annotations.json").read_text(encoding="utf-8"))
    assert coco["annotations"][0]["category_id"] == 1
    assert coco["annotations"][0]["segmentation"] == [[2, 2, 12, 2, 12, 12, 2, 12]]
    assert json.loads((output / "conversion_report.json").read_text())["converted_instances"] == 1

    bad_source = tmp_path / "bad"
    bad_source.mkdir()
    Image.new("RGB", (20, 20)).save(bad_source / "image.png")
    (bad_source / "image.json").write_text(json.dumps({
        "imagePath": "image.png",
        "shapes": [{"label": "box", "shape_type": "rectangle", "points": [[2, 2], [10, 10]]}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="only true polygons"):
        convert_labelme(bad_source, "bad", tmp_path / "datasets")
    assert not (tmp_path / "datasets" / "bad").exists()


def test_coco_converter_validates_and_copies_source_images(tmp_path):
    images = tmp_path / "source_images"
    images.mkdir()
    Image.new("RGB", (20, 20)).save(images / "nested.png")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "nested.png", "width": 20, "height": 20}],
        "categories": [{"id": 3, "name": "Can"}],
        "annotations": [{
            "id": 8, "image_id": 1, "category_id": 3,
            "segmentation": [[2, 2, 12, 2, 12, 12, 2, 12]],
            "bbox": [2, 2, 10, 10], "area": 100, "iscrowd": 0,
        }],
    }), encoding="utf-8")
    output = convert_coco(annotations, images, "coco", tmp_path / "datasets")
    assert (output / "images" / "nested.png").is_file()
    assert json.loads((output / "conversion_report.json").read_text())["validated_instances"] == 1
    assert "Can: review" in (output / "mapping.yaml").read_text(encoding="utf-8")


def test_uncompressed_coco_rle_is_decoded_and_normalized():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 3:7] = 1
    flat = mask.flatten(order="F")
    counts = []
    current = 0
    run_length = 0
    for pixel in flat:
        if int(pixel) == current:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            current = int(pixel)
    counts.append(run_length)
    segmentation = {"size": [8, 8], "counts": counts}
    assert np.array_equal(decode_segmentation(segmentation, 8, 8), mask)
    normalized = normalize_annotation(segmentation, None, 8, 8)
    assert normalized["area"] == 16


def test_comparison_marks_different_taxonomies_as_incompatible(tmp_path):
    model_dirs = []
    for name, classes in (("one", ["litter"]), ("two", ["plastic", "non_plastic"])):
        model = tmp_path / "models" / name
        evaluation = model / "evaluations" / "benchmark"
        evaluation.mkdir(parents=True)
        (model / "config.yaml").write_text(yaml.safe_dump({
            "datasets": ["tiny"],
            "model": {"pretrained": "model.pt"},
            "train": {"imgsz": 640},
        }), encoding="utf-8")
        (model / "metrics.json").write_text(json.dumps({"training_duration_seconds": 10}))
        (model / "dataset_summary.json").write_text(json.dumps({
            "splits": {"train": {"images": 4, "instances": 8}}
        }))
        (evaluation / "metrics.json").write_text(json.dumps({
            "benchmark_id": "benchmark",
            "taxonomy": {"classes": classes},
            "mask": {"map50": 0.5, "map50_95": 0.3},
            "box": {"map50": 0.6, "map50_95": 0.4},
            "per_class": {},
        }))
        model_dirs.append(model)
    markdown, csv_path = compare_models(model_dirs, tmp_path / "comparison")
    assert "not directly comparable" in markdown.read_text(encoding="utf-8")
    assert csv_path.is_file()
    second_metrics_path = model_dirs[1] / "evaluations" / "benchmark" / "metrics.json"
    second_metrics = json.loads(second_metrics_path.read_text(encoding="utf-8"))
    second_metrics["taxonomy"]["classes"] = ["litter"]
    second_metrics["mask"]["map50"] = 0.4
    second_metrics_path.write_text(json.dumps(second_metrics), encoding="utf-8")
    markdown, _ = compare_models(model_dirs, tmp_path / "compatible")
    lines = markdown.read_text(encoding="utf-8").splitlines()
    assert lines[2].startswith("| 1 | one |")


def test_training_metadata_and_resume_preserve_handwritten_notes(tmp_path, monkeypatch):
    class FakeYOLO:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def train(self, **options):
            run = tmp_path / "models" / "experiment"
            weights = run / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best")
            (weights / "last.pt").write_bytes(b"last")
            (run / "results.csv").write_text(
                "epoch,metrics/mAP50-95(B),metrics/mAP50-95(M),train/box_loss,val/box_loss\n"
                "0,0.2,0.3,1.0,1.1\n"
                "1,0.4,0.5,0.8,0.9\n",
                encoding="utf-8",
            )
            return {"metrics/mAP50(M)": 0.5}

    ultralytics = types.ModuleType("ultralytics")
    ultralytics.__version__ = "test"
    ultralytics.YOLO = FakeYOLO
    torch = types.ModuleType("torch")
    torch.__version__ = "test"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    monkeypatch.setitem(sys.modules, "torch", torch)
    dataset_dir = tmp_path / "final_dataset" / "build"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "data.yaml").write_text("names: {0: can}\n")
    (dataset_dir / "taxonomy.yaml").write_text("name: one\nclasses: [can]\n")
    (dataset_dir / "dataset_manifest.json").write_text('{"assignments": {"tiny/a.png": "train"}}')
    (dataset_dir / "dataset_summary.json").write_text('{"splits": {"train": {"images": 1}}}')
    config = {
        "_root": str(tmp_path),
        "experiment": {"name": "experiment", "purpose": "test"},
        "taxonomy": "config/taxonomy.yaml",
        "datasets": ["tiny"],
        "split": {"train": 1, "val": 0, "test": 0, "seed": 1},
        "model": {"pretrained": "checkpoint.pt"},
        "train": {"epochs": 2, "imgsz": 64},
    }
    model_dir = train_experiment(config, {"build_id": "build", "output": str(dataset_dir)})
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["best_epoch"] == 1
    assert metrics["last_epoch_losses"] == {"train/box_loss": 0.8, "val/box_loss": 0.9}
    notes = model_dir / "notes.md"
    notes.write_text("handwritten observations", encoding="utf-8")
    train_experiment(config, {"build_id": "build", "output": str(dataset_dir)}, resume=True)
    assert notes.read_text(encoding="utf-8") == "handwritten observations"
    assert (model_dir / "metrics.csv").is_file()
