"""Conservative conversion checks for masks exported to one YOLO polygon."""
from __future__ import annotations

import warnings

import cv2
import numpy as np
from pycocotools import mask as mask_utils


MIN_MASK_AREA_PIXELS = 4
MIN_POLYGON_IOU = 0.95


def decode_segmentation(segmentation, width: int, height: int) -> np.ndarray:
    """Decode polygon or RLE COCO segmentation to a binary image mask."""
    if isinstance(segmentation, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation, dict):
        counts = segmentation.get("counts")
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(segmentation, height, width)
        else:
            rle = {
                "size": segmentation.get("size"),
                "counts": counts.encode() if isinstance(counts, str) else counts,
            }
    else:
        raise ValueError(f"Unsupported COCO segmentation type: {type(segmentation).__name__}")
    with warnings.catch_warnings():
        # Older pycocotools emits this NumPy-2 compatibility warning on every decode.
        warnings.filterwarnings(
            "ignore",
            message=r"__array__ implementation doesn't accept a copy keyword.*",
            category=DeprecationWarning,
            module=r"pycocotools\.mask",
        )
        return np.ascontiguousarray(mask_utils.decode(rle).astype(np.uint8))


def inspect_mask_export(ann: dict, width: int, height: int) -> dict:
    """Return a mask, candidate polygon, round-trip metrics, and an exclusion reason."""
    seg = ann["segmentation"]
    if isinstance(seg, list) and not seg:
        return {"reason": "empty_mask", "components": 0, "holes": 0, "area": 0}
    if not isinstance(seg, (list, dict)):
        return {"reason": "unsupported_segmentation", "components": 0, "holes": 0, "area": 0}
    mask = decode_segmentation(seg, width, height)
    if mask.ndim != 2 or mask.shape != (height, width):
        return {"reason": "mask_size_mismatch", "components": 0, "holes": 0, "area": 0}

    area = int(mask.sum())
    if area == 0:
        return {"reason": "empty_mask", "components": 0, "holes": 0, "area": 0}
    components = int(cv2.connectedComponents(mask, connectivity=8)[0] - 1)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0 if hierarchy is None else sum(int(item[3] >= 0) for item in hierarchy[0])

    reason = None
    if components != 1:
        reason = "unsupported_multipart"
    elif holes:
        reason = "unsupported_holes"
    elif area < MIN_MASK_AREA_PIXELS:
        reason = "tiny_mask"

    polygon = None
    iou = 0.0
    retained_area = 0
    if reason is None:
        outer = max(contours, key=cv2.contourArea)
        if len(outer) < 3:
            x, y, w, h = cv2.boundingRect(outer)
            points = np.array([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]])
        else:
            points = cv2.approxPolyDP(outer, 0.0, True).reshape(-1, 2)
        points = np.asarray(points, dtype=np.float32)
        rendered = np.zeros_like(mask)
        normalized = points / np.array([width, height], dtype=np.float32)
        serialized = np.array([float(f"{value:.6f}") for value in normalized.flatten()])
        raster_points = np.rint(serialized.reshape(-1, 2) * [width, height]).astype(np.int32)
        cv2.fillPoly(rendered, [raster_points], 1)
        intersection = int(np.logical_and(mask, rendered).sum())
        union = int(np.logical_or(mask, rendered).sum())
        retained_area = int(rendered.sum())
        iou = intersection / union if union else 0.0
        if iou < MIN_POLYGON_IOU:
            reason = "low_polygon_iou"
        else:
            polygon = points

    return {
        "mask": mask,
        "polygon": polygon,
        "reason": reason,
        "components": components,
        "holes": holes,
        "area": area,
        "retained_area": retained_area,
        "iou": iou,
    }
