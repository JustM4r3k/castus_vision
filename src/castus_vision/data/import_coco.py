"""Import a COCO-format source dataset into the internal CASTUS COCO format.

Every source label is looked up in an explicit mapping file. Labels mapped to
"ignore" or "review" are never turned into training labels, and the image that
contained them is flagged `has_unverified_objects` so it is not later treated as a
genuine negative.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from pathlib import PureWindowsPath

from castus_vision.annotations import AnnotationError, normalize_annotation
from castus_vision.coco_io import load_coco, sha256_file, upright_size
from castus_vision.taxonomy import (
    DEFAULT_TAXONOMY,
    IGNORE,
    REVIEW,
    load_mapping,
    load_taxonomy,
    mapping_requires_complete_audit,
)

SCALE_TOLERANCE = 0.01  # max relative difference between x and y scale factors


def _load_manual_audit(path: Path | None, source_files: set[str]) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"file_name", "status", "reviewer", "reviewed_at", "notes"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: manual audit CSV must include columns {sorted(required)}")
        audit = {}
        for row in reader:
            file_name = (row.get("file_name") or "").strip()
            status = (row.get("status") or "").strip().lower()
            if not file_name or file_name in audit:
                raise ValueError(f"{path}: missing or duplicate file_name {file_name!r}")
            if file_name not in source_files:
                raise ValueError(f"{path}: image not present in source COCO: {file_name}")
            if status not in {"complete", "incomplete", "pending"}:
                raise ValueError(f"{path}: invalid audit status {status!r} for {file_name}")
            if status == "complete" and not all(
                (row.get(column) or "").strip() for column in ("reviewer", "reviewed_at", "notes")
            ):
                raise ValueError(f"{path}: complete audit requires reviewer, reviewed_at, and notes for {file_name}")
            audit[file_name] = {key: (value or "").strip() for key, value in row.items()}
    return audit


def import_coco(dataset: str, source_json: Path, image_root: Path, mapping_path: Path,
                taxonomy_path: Path = DEFAULT_TAXONOMY, check_images: bool = True,
                manual_audit_path: Path | None = None):
    """Return (internal_coco, report)."""
    taxonomy = load_taxonomy(taxonomy_path)
    name_to_id = {n: i for i, n in taxonomy.items()}
    mapping = load_mapping(mapping_path, taxonomy)
    audit_required = mapping_requires_complete_audit(mapping_path)
    src = load_coco(source_json)

    _validate_source_structure(src, source_json)
    src_cats = {c["id"]: c["name"] for c in src["categories"]}
    manual_audit = _load_manual_audit(
        manual_audit_path, {str(image["file_name"]) for image in src["images"]}
    )
    unmapped = sorted(n for n in src_cats.values() if n not in mapping)
    if unmapped:
        raise ValueError(f"Source labels missing from mapping {mapping_path}: {unmapped}")
    unused_mapping = sorted(set(mapping) - set(src_cats.values()))

    anns_by_image: dict[int, list] = {}
    for a in src["annotations"]:
        anns_by_image.setdefault(a["image_id"], []).append(a)

    images_out, anns_out = [], []
    rejected_images: Counter = Counter()
    rejected_anns: Counter = Counter()
    label_stats = {n: {"action": mapping[n], "instances": 0} for n in src_cats.values()}
    kept_per_class: Counter = Counter()
    n_rescaled = n_bbox_mismatch = 0

    for img in src["images"]:
        relative = Path(img["file_name"])
        path = (Path(image_root) / relative).resolve()
        try:
            path.relative_to(Path(image_root).resolve())
        except ValueError as error:
            raise ValueError(f"{source_json}: image path escapes image root: {img['file_name']}") from error
        w, h = img["width"], img["height"]
        sx = sy = 1.0
        rescaled = False
        if check_images:
            if not path.is_file():
                rejected_images["missing_file"] += 1
                continue
            try:
                aw, ah = upright_size(path)
            except (OSError, ValueError):
                rejected_images["unreadable_file"] += 1
                continue
            if (aw, ah) != (w, h):
                sx, sy = aw / w, ah / h
                if abs(sx - sy) / sx > SCALE_TOLERANCE:
                    rejected_images["size_mismatch_not_uniform"] += 1
                    continue
                w, h, rescaled = aw, ah, True
                n_rescaled += 1

        new_id = len(images_out) + 1
        unverified_reasons = set()
        kept_here = []
        for a in anns_by_image.get(img["id"], []):
            label = src_cats[a["category_id"]]
            label_stats[label]["instances"] += 1
            action = mapping[label]
            if action in (IGNORE, REVIEW):
                unverified_reasons.add(f"{action}:{label}")
                continue
            if a.get("iscrowd", 0):
                rejected_anns["iscrowd"] += 1
                unverified_reasons.add("invalid:iscrowd")
                continue
            try:
                norm = normalize_annotation(a.get("segmentation"), a.get("bbox"), w, h, sx, sy)
            except AnnotationError as e:
                rejected_anns[e.reason] += 1
                unverified_reasons.add(f"invalid:{e.reason}")
                continue
            n_bbox_mismatch += norm.pop("bbox_mismatch")
            kept_here.append({
                "image_id": new_id,
                "category_id": name_to_id[action],
                "iscrowd": 0,
                "source_category": label,
                "source_annotation_id": a["id"],
                **norm,
            })
            kept_per_class[action] += 1

        audit_status = manual_audit.get(img["file_name"], {}).get("status")
        if audit_required and audit_status != "complete":
            unverified_reasons.add(f"manual_audit:{audit_status or 'pending'}")

        source_group = next(
            (
                f"{dataset}:{field}:{img[field]}"
                for field in ("group_id", "video_id", "sequence_id", "scene_id", "session_id")
                if img.get(field) is not None
            ),
            f"{dataset}:{img['id']}",
        )
        images_out.append({
            "id": new_id,
            "file_name": img["file_name"],
            "width": w,
            "height": h,
            "source": dataset,
            "source_image_id": img["id"],
            "group_id": source_group,
            "rescaled_from": [img["width"], img["height"]] if rescaled else None,
            "has_unverified_objects": bool(unverified_reasons),
            "unverified_reasons": sorted(unverified_reasons),
            "manual_audit_status": audit_status if audit_required else None,
        })
        anns_out.extend(kept_here)

    for i, a in enumerate(anns_out, start=1):
        a["id"] = i

    coco = {
        "info": {
            "dataset": dataset,
            "source_json": str(source_json),
            "source_json_sha256": sha256_file(source_json),
            "mapping_file": str(mapping_path),
            "mapping_sha256": sha256_file(mapping_path),
            "manual_audit_file": str(manual_audit_path) if manual_audit_path else None,
            "manual_audit_sha256": sha256_file(manual_audit_path) if manual_audit_path else None,
            "taxonomy_version": 1,
            "image_roots": {dataset: str(image_root)},
        },
        "categories": [{"id": i, "name": n} for i, n in taxonomy.items()],
        "images": images_out,
        "annotations": anns_out,
    }
    report = {
        "dataset": dataset,
        "source_images": len(src["images"]),
        "kept_images": len(images_out),
        "kept_annotations": len(anns_out),
        "rejected_images": dict(rejected_images),
        "rejected_annotations": dict(rejected_anns),
        "rescaled_images": n_rescaled,
        "bbox_mismatch_recomputed": n_bbox_mismatch,
        "images_with_unverified_objects": sum(i["has_unverified_objects"] for i in images_out),
        "manual_audit_statuses": dict(Counter(
            image["manual_audit_status"] or "pending" for image in images_out
        )) if audit_required else {},
        "unverified_image_reasons": dict(Counter(
            reason for image in images_out for reason in image["unverified_reasons"]
        )),
        "kept_instances_per_class": {n: kept_per_class[n] for n in taxonomy.values()},
        "source_label_actions": label_stats,
        "mapping_entries_not_in_source": unused_mapping,
    }
    return coco, report


def _validate_source_structure(coco: dict, path: Path) -> None:
    """Reject malformed COCO structure before category or image lookups."""
    if not isinstance(coco, dict):
        raise ValueError(f"{path}: COCO document must be a JSON object")
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            raise ValueError(f"{path}: COCO '{key}' must be a list")
    image_ids = set()
    file_names = set()
    for image in coco["images"]:
        if not isinstance(image, dict) or not {"id", "file_name", "width", "height"} <= image.keys():
            raise ValueError(f"{path}: each image needs id, file_name, width and height")
        if not isinstance(image["id"], int) or isinstance(image["id"], bool) or image["id"] < 0:
            raise ValueError(f"{path}: image id must be a non-negative integer")
        if image["id"] in image_ids:
            raise ValueError(f"{path}: duplicate image id {image['id']!r}")
        image_ids.add(image["id"])
        if not isinstance(image["file_name"], str) or not image["file_name"]:
            raise ValueError(f"{path}: image {image['id']} has an invalid file_name")
        relative = Path(image["file_name"])
        if relative.is_absolute() or ".." in relative.parts or PureWindowsPath(image["file_name"]).is_absolute():
            raise ValueError(f"{path}: image {image['id']} has a non-relative file_name")
        normalized_name = relative.as_posix().casefold()
        if normalized_name in file_names:
            raise ValueError(f"{path}: duplicate image file_name {image['file_name']!r}")
        file_names.add(normalized_name)
        if not isinstance(image["width"], int) or isinstance(image["width"], bool) or not isinstance(
            image["height"], int
        ) or isinstance(image["height"], bool) or min(
            image["width"], image["height"]
        ) <= 0:
            raise ValueError(f"{path}: image {image['id']} has invalid dimensions")
    category_ids = set()
    category_names = set()
    for category in coco["categories"]:
        if not isinstance(category, dict) or not {"id", "name"} <= category.keys():
            raise ValueError(f"{path}: each category needs id and name")
        if not isinstance(category["id"], int) or isinstance(category["id"], bool) or category["id"] < 0:
            raise ValueError(f"{path}: category id must be a non-negative integer")
        if category["id"] in category_ids:
            raise ValueError(f"{path}: duplicate category id {category['id']!r}")
        if not isinstance(category["name"], str) or not category["name"]:
            raise ValueError(f"{path}: category {category['id']} has an invalid name")
        if category["name"] in category_names:
            raise ValueError(f"{path}: duplicate category name {category['name']!r}")
        category_ids.add(category["id"])
        category_names.add(category["name"])
    annotation_ids = set()
    for annotation in coco["annotations"]:
        if not isinstance(annotation, dict) or not {
            "id", "image_id", "category_id", "segmentation"
        } <= annotation.keys():
            raise ValueError(f"{path}: each annotation needs id, image_id, category_id and segmentation")
        if not isinstance(annotation["id"], int) or isinstance(annotation["id"], bool) or annotation["id"] < 0:
            raise ValueError(f"{path}: annotation id must be a non-negative integer")
        if not isinstance(annotation["image_id"], int) or isinstance(annotation["image_id"], bool):
            raise ValueError(f"{path}: annotation {annotation['id']} has a non-integer image_id")
        if not isinstance(annotation["category_id"], int) or isinstance(annotation["category_id"], bool):
            raise ValueError(f"{path}: annotation {annotation['id']} has a non-integer category_id")
        if annotation["id"] in annotation_ids:
            raise ValueError(f"{path}: duplicate annotation id {annotation['id']!r}")
        annotation_ids.add(annotation["id"])
        if annotation["image_id"] not in image_ids:
            raise ValueError(f"{path}: annotation {annotation['id']} references an unknown image")
        if annotation["category_id"] not in category_ids:
            raise ValueError(f"{path}: annotation {annotation['id']} references an unknown category")
