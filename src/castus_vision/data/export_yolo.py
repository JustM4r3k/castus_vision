"""Export the merged COCO dataset + split manifest to the Ultralytics YOLO segmentation layout.

Images with a non-trivial EXIF orientation are re-saved upright so labels and pixels agree
regardless of the training library. Other images are copied (or hard-linked).
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from castus_vision.coco_io import image_path
from castus_vision.data.mask_export import inspect_mask_export
from castus_vision.data.split import SPLITS


def annotation_to_polygon(ann: dict, width: int, height: int) -> tuple[list[float] | None, str]:
    """Return (flat normalised polygon [x1,y1,...] or None, note).

    Unsupported masks return None and a reason; the containing image must be excluded.
    """
    inspected = inspect_mask_export(ann, width, height)
    if inspected["reason"]:
        return None, inspected["reason"]
    return _normalise(inspected["polygon"], width, height), ""


def _normalise(pts: np.ndarray, width: int, height: int) -> list[float]:
    pts = pts.copy()
    pts[:, 0] = (pts[:, 0] / width).clip(0, 1)
    pts[:, 1] = (pts[:, 1] / height).clip(0, 1)
    return pts.flatten().tolist()


def _write_image(src: Path, dst: Path, link: bool) -> None:
    with Image.open(src) as im:
        needs_transpose = im.getexif().get(274, 1) in range(2, 9)
        if needs_transpose:
            fmt = im.format
            up = ImageOps.exif_transpose(im)
            up.save(dst, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
            return
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def export_yolo(
    coco: dict,
    assignment: dict,
    out_dir: Path,
    link: bool = False,
    dataset_root: Path | None = None,
) -> dict:
    out_dir = Path(out_dir)
    for sub in ("images", "labels"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    for s in SPLITS:
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

    anns: dict[int, list] = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    stats = Counter()
    annotation_counts = Counter(a["image_id"] for a in coco["annotations"])
    for im in coco["images"]:
        split = assignment.get(im["key"])
        if not split:
            continue
        if im.get("has_unverified_objects"):
            raise ValueError(f"{im['key']}: refusing to export an image with unverified objects")
        if not annotation_counts[im["id"]]:
            raise ValueError(f"{im['key']}: refusing to export an image with no annotations")
        relative = Path(im["key"])
        image_relative = relative.with_suffix(relative.suffix.lower())
        label_relative = relative.with_suffix(".txt")
        image_destination = out_dir / "images" / split / image_relative
        label_destination = out_dir / "labels" / split / label_relative
        image_destination.parent.mkdir(parents=True, exist_ok=True)
        label_destination.parent.mkdir(parents=True, exist_ok=True)
        _write_image(image_path(coco, im), image_destination, link)
        lines = []
        for a in anns.get(im["id"], []):
            poly, note = annotation_to_polygon(a, im["width"], im["height"])
            if poly is None:
                raise ValueError(f"{im['key']} annotation {a['id']}: unsupported mask ({note}); exclude the image")
            if note:
                stats[note] += 1
            lines.append(f"{a['category_id']} " + " ".join(f"{v:.6f}" for v in poly))
        label_destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats[f"images_{split}"] += 1
        stats["instances"] += len(lines)

    names = {c["id"]: c["name"] for c in coco["categories"]}
    data = {
        "path": str((dataset_root or out_dir).resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return dict(stats)
