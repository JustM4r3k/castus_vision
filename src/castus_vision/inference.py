"""Local image prediction and machine-readable output for YOLO segmentation weights."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def save_prediction_outputs(
    result, output: Path | str, source: Path | str | None = None
) -> tuple[Path, Path]:
    """Save original-size overlays, binary instance masks and machine-readable metadata."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    height, width = result.orig_shape
    annotated_bgr = np.asarray(result.plot())
    if annotated_bgr.ndim != 3 or annotated_bgr.shape[:2] != (height, width):
        raise ValueError(f"Unexpected annotated image shape: {annotated_bgr.shape}")
    annotated_path = output / "labeled.png"
    annotated = Image.fromarray(annotated_bgr[:, :, ::-1])
    annotated.save(annotated_path)
    overlay_bgr = np.asarray(result.plot(labels=False, conf=False))
    if overlay_bgr.ndim != 3 or overlay_bgr.shape[:2] != (height, width):
        raise ValueError(f"Unexpected overlay image shape: {overlay_bgr.shape}")
    Image.fromarray(overlay_bgr[:, :, ::-1]).save(output / "overlay.png")
    if source is not None:
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(f"Image not found: {source}")
        shutil.copy2(source, output / f"original{source.suffix.lower()}")

    boxes = result.boxes
    if boxes is None:
        xyxy = np.empty((0, 4))
        classes = np.empty((0,), dtype=int)
        confidences = np.empty((0,))
    else:
        xyxy = _as_numpy(boxes.xyxy).reshape(-1, 4)
        classes = _as_numpy(boxes.cls).reshape(-1).astype(int)
        confidences = _as_numpy(boxes.conf).reshape(-1)
    segments = result.masks.xy if result.masks is not None else []
    records = []
    mask_dir = output / "masks"
    masks_canvas = Image.new("RGB", (width, height), (0, 0, 0))
    colors = [(255, 70, 70), (70, 220, 100), (70, 130, 255), (255, 210, 50)]
    mask_data = _as_numpy(result.masks.data) if result.masks is not None and hasattr(result.masks, "data") else None
    for index, (box, class_id, confidence) in enumerate(zip(xyxy, classes, confidences)):
        mask_path = None
        if mask_data is not None and index < len(mask_data):
            mask_array = (mask_data[index] > 0).astype(np.uint8) * 255
            mask_image = Image.fromarray(mask_array, mode="L")
            if mask_image.size != (width, height):
                mask_image = mask_image.resize((width, height), Image.Resampling.NEAREST)
        elif index < len(segments) and len(segments[index]) >= 3:
            mask_image = Image.new("L", (width, height), 0)
            polygon = [tuple(map(float, point)) for point in segments[index]]
            ImageDraw.Draw(mask_image).polygon(polygon, fill=255)
        else:
            mask_image = None
        if mask_image is not None:
            mask_dir.mkdir(parents=True, exist_ok=True)
            name = f"{index:04d}.png"
            mask_image.save(mask_dir / name)
            colored = Image.new("RGB", (width, height), colors[index % len(colors)])
            masks_canvas.paste(colored, mask=mask_image)
            mask_path = f"masks/{name}"
        class_name = result.names.get(int(class_id), str(class_id)) if isinstance(result.names, dict) else result.names[int(class_id)]
        records.append({
            "class_id": int(class_id),
            "class_name": str(class_name),
            "confidence": float(confidence),
            "bbox_xyxy": [float(value) for value in box],
            "coordinates": "original_image_pixels",
            "mask_file": mask_path,
            "segmentation": {"format": "binary_mask_png", "file": mask_path} if mask_path else None,
        })

    masks_canvas.save(output / "masks.png")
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
        source=str(image), device=device, conf=confidence, retina_masks=True, save=False, verbose=False
    )
    if not results:
        raise RuntimeError(f"No inference result returned for {image}")
    return save_prediction_outputs(results[0], output, source=image)
