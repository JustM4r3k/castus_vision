"""Measure COCO-to-YOLO mask fidelity and make deterministic overlay examples.

    python scripts/audit_masks.py --merged datasets/mapping_v2/merged/merged.coco.json --output outputs/mask_audit
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from castus_vision.coco_io import load_coco
from castus_vision.data.mask_export import MIN_MASK_AREA_PIXELS, MIN_POLYGON_IOU, inspect_mask_export
from castus_vision.data.mask_viz import render_comparison
from castus_vision.data.report import size_bin


def audit_masks(coco: dict, imgsz: int = 640) -> tuple[dict, list[dict]]:
    categories = {category["id"]: category["name"] for category in coco["categories"]}
    images = {image["id"]: image for image in coco["images"]}
    groups: dict[str, dict] = {}
    rows = []
    for ann in coco["annotations"]:
        image = images[ann["image_id"]]
        inspected = inspect_mask_export(ann, image["width"], image["height"])
        scale = imgsz / max(image["width"], image["height"])
        area = inspected.get("area", 0)
        mask_size = size_bin(math.sqrt(area) * scale)
        category = categories[ann["category_id"]]
        group_key = "|".join((image["source"], category, mask_size))
        group = groups.setdefault(group_key, {
            "dataset": image["source"], "class": category, "object_size": mask_size,
            "instances": 0, "exported_instances": 0, "iou_sum": 0.0, "retained_area_fraction_sum": 0.0,
            "components_sum": 0, "holes_sum": 0, "exclusions": Counter(),
        })
        retained = inspected.get("retained_area", 0) / area if area else 0.0
        group["instances"] += 1
        group["exported_instances"] += inspected.get("reason") is None
        group["iou_sum"] += inspected.get("iou", 0.0)
        group["retained_area_fraction_sum"] += retained
        group["components_sum"] += inspected.get("components", 0)
        group["holes_sum"] += inspected.get("holes", 0)
        if inspected.get("reason"):
            group["exclusions"][inspected["reason"]] += 1
        rows.append({
            "image_key": image["key"], "annotation_id": ann["id"],
            "dataset": image["source"], "class": category, "object_size": mask_size,
            "area_pixels": area, "retained_area_pixels": inspected.get("retained_area", 0),
            "retained_area_fraction": retained, "polygon_iou": inspected.get("iou", 0.0),
            "connected_components": inspected.get("components", 0), "holes": inspected.get("holes", 0),
            "exported": inspected.get("reason") is None,
            "export_exclusion_reason": inspected.get("reason"),
        })
    summary = {}
    for key, group in sorted(groups.items()):
        count = group["instances"]
        summary[key] = {
            "dataset": group["dataset"], "class": group["class"], "object_size": group["object_size"],
            "instances": count, "exported_instances": group["exported_instances"],
            "mean_polygon_iou": group["iou_sum"] / count,
            "mean_retained_area_fraction": group["retained_area_fraction_sum"] / count,
            "mean_connected_components": group["components_sum"] / count,
            "mean_holes": group["holes_sum"] / count, "excluded": dict(group["exclusions"]),
        }
    return {
        "thresholds": {"minimum_mask_area_pixels": MIN_MASK_AREA_PIXELS, "minimum_polygon_iou": MIN_POLYGON_IOU},
        "by_dataset_class_size": summary,
        "instances": rows,
    }, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged", type=Path, default=Path("datasets/mapping_v2/merged/merged.coco.json"))
    parser.add_argument("--output", type=Path, required=True, help="directory for mask_audit.json and gallery/")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--gallery-count", type=int, default=12)
    args = parser.parse_args()
    if args.imgsz < 1 or args.gallery_count < 0:
        parser.error("--imgsz must be positive and --gallery-count cannot be negative")

    coco = load_coco(args.merged)
    report, _ = audit_masks(coco, args.imgsz)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "mask_audit.json").write_text(json.dumps(report), encoding="utf-8")
    if args.gallery_count:
        by_key = {image["key"]: image for image in coco["images"]}
        anns_by_image: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)
        selected = sorted(by_key.values(), key=lambda image: image["key"])[:args.gallery_count]
        for index, image in enumerate(selected):
            output = args.output / "gallery" / f"{index:03d}_{image['key'].replace('/', '_')}.png"
            render_comparison(coco, image, anns_by_image.get(image["id"], []), output)
    print(f"Audit report: {args.output / 'mask_audit.json'}")


if __name__ == "__main__":
    main()
