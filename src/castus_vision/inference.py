"""Local image prediction and machine-readable output for YOLO segmentation weights."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def save_prediction_outputs(result, output: Path | str) -> tuple[Path, Path]:
    """Save an Ultralytics result overlay and per-instance masks/metadata."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    height, width = result.orig_shape
    annotated_bgr = np.asarray(result.plot())
    if annotated_bgr.ndim != 3 or annotated_bgr.shape[:2] != (height, width):
        raise ValueError(f"Unexpected annotated image shape: {annotated_bgr.shape}")
    annotated_path = output / "annotated.png"
    Image.fromarray(annotated_bgr[:, :, ::-1]).save(annotated_path)

    boxes = result.boxes
    xyxy = _as_numpy(boxes.xyxy).reshape(-1, 4)
    classes = _as_numpy(boxes.cls).reshape(-1).astype(int)
    confidences = _as_numpy(boxes.conf).reshape(-1)
    segments = result.masks.xy if result.masks is not None else []
    records = []
    mask_dir = output / "masks"
    for index, (box, class_id, confidence) in enumerate(zip(xyxy, classes, confidences)):
        mask_path = None
        if index < len(segments) and len(segments[index]) >= 3:
            mask_image = Image.new("L", (width, height), 0)
            polygon = [tuple(map(float, point)) for point in segments[index]]
            ImageDraw.Draw(mask_image).polygon(polygon, fill=255)
            mask_dir.mkdir(parents=True, exist_ok=True)
            name = f"{index:04d}.png"
            mask_image.save(mask_dir / name)
            mask_path = f"masks/{name}"
        class_name = result.names.get(int(class_id), str(class_id)) if isinstance(result.names, dict) else result.names[int(class_id)]
        records.append({
            "class_id": int(class_id),
            "class_name": str(class_name),
            "confidence": float(confidence),
            "bbox_xyxy": [float(value) for value in box],
            "coordinates": "original_image_pixels",
            "mask_file": mask_path,
        })

    record_path = output / "predictions.json"
    record_path.write_text(json.dumps({
        "image_size": {"width": width, "height": height},
        "coordinate_system": "original_image_pixels, origin at top-left",
        "predictions": records,
    }, indent=2), encoding="utf-8")
    return annotated_path, record_path


def predict_image(
    weights: Path | str, image: Path | str, output: Path | str,
    device: str = "cpu", confidence: float = 0.25,
) -> tuple[Path, Path]:
    """Run one image through Ultralytics and save outputs without modifying the input."""
    weights, image = Path(weights), Path(image)
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")
    from ultralytics import YOLO

    results = YOLO(str(weights)).predict(
        source=str(image), device=device, conf=confidence, save=False, verbose=False
    )
    if not results:
        raise RuntimeError(f"No inference result returned for {image}")
    return save_prediction_outputs(results[0], output)
