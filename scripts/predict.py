"""Predict every supported image in predictinput using a saved model."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castus_vision.inference import save_prediction_outputs

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, default=ROOT / "predictinput")
    parser.add_argument("--output", type=Path, default=ROOT / "predictoutput")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    args = parser.parse_args()
    if args.model in {".", ".."} or Path(args.model).name != args.model:
        parser.error("--model must be a model directory name")
    from ultralytics import YOLO

    model_dir = ROOT / "models" / args.model
    weights = model_dir / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {weights}")
    image_paths = sorted(
        path for path in args.input.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {args.input}")
    output_root = args.output / args.model
    model = YOLO(str(weights))
    for image_path in image_paths:
        relative = image_path.relative_to(args.input)
        destination = output_root / relative.parent / relative.stem
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite prediction output: {destination}")
        results = model.predict(
            source=str(image_path), device=args.device, conf=args.conf, iou=args.iou,
            retina_masks=True, save=False, verbose=False,
        )
        if not results:
            raise RuntimeError(f"No inference result returned for {image_path}")
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, destination / f"original{image_path.suffix.lower()}")
        save_prediction_outputs(results[0], destination, source=image_path)
        print(destination)


if __name__ == "__main__":
    main()
