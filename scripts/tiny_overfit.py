"""Train a deterministic 20-30 image pipeline sanity-check subset.

This deliberately evaluates on the same images used for training; it is not evidence
of generalization. Existing dataset and run directories are never modified.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml


def _image_list(dataset_root: Path, list_path: Path) -> list[Path]:
    lines = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    paths = []
    for line in lines:
        path = Path(line)
        paths.append(path if path.is_absolute() else (dataset_root / path).resolve())
    return sorted(paths)


def prepare_subset(dataset_root: Path, list_path: Path, output: Path, count: int, seed: int) -> Path:
    if not 20 <= count <= 30:
        raise ValueError("--count must be between 20 and 30")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic output: {output}")
    images = _image_list(dataset_root, list_path)
    if len(images) < count:
        raise ValueError(f"{list_path} has {len(images)} images; {count} required")
    selected = random.Random(seed).sample(images, count)
    names = yaml.safe_load((dataset_root / "data.yaml").read_text(encoding="utf-8"))["names"]
    transfers = []
    for image in selected:
        if not image.is_file():
            raise FileNotFoundError(f"Training image not found: {image}")
        parts = list(image.parts)
        if "images" not in parts:
            raise ValueError(f"Image path must contain an 'images' directory: {image}")
        parts[parts.index("images")] = "labels"
        source_label = Path(*parts).with_suffix(".txt")
        if not source_label.is_file():
            raise FileNotFoundError(f"Label file not found: {source_label}")
        if not source_label.read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty label file; refusing a partial-label overfit set: {source_label}")
        transfers.append((image, source_label))

    for split in ("images/train", "labels/train"):
        (output / split).mkdir(parents=True, exist_ok=True)
    lines = []
    for index, (image, source_label) in enumerate(transfers):
        name = f"sample_{index:03d}{image.suffix.lower()}"
        shutil.copy2(image, output / "images/train" / name)
        shutil.copy2(source_label, output / "labels/train" / f"sample_{index:03d}.txt")
        lines.append(f"./images/train/{name}")
    (output / "train.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "data.yaml").write_text(yaml.safe_dump({
        "path": str(output.resolve()), "train": "train.txt", "val": "train.txt",
        "test": "train.txt", "names": names,
    }, sort_keys=False), encoding="utf-8")
    return output / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/mapping_v2/yolo"))
    parser.add_argument("--list", type=Path, default=Path("datasets/mapping_v2/yolo/train_taco.txt"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/tiny_overfit_v2"))
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.imgsz < 1:
        parser.error("--epochs and --imgsz must be positive")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    dataset_root = args.dataset_root.resolve()
    list_path = args.list.resolve()
    data_yaml = prepare_subset(dataset_root, list_path, args.output.resolve(), args.count, args.seed)
    from ultralytics import YOLO

    YOLO(str(weights)).train(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=4,
        device=args.device, workers=0, cache=False, project=str(args.output.resolve().parent),
        name=args.output.resolve().name, exist_ok=True, plots=True,
    )
    print(f"Sanity-check run complete at {args.output.resolve()}; same-image validation is not generalization evidence.")


if __name__ == "__main__":
    main()
