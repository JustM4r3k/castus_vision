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

from castus_vision.annotations import AnnotationError, normalize_annotation
from castus_vision.coco_io import load_coco, sha256_file, upright_size
from castus_vision.taxonomy import IGNORE, REVIEW, load_mapping, load_taxonomy, DEFAULT_TAXONOMY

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
    src = load_coco(source_json)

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
        path = Path(image_root) / img["file_name"]
        w, h = img["width"], img["height"]
        sx = sy = 1.0
        rescaled = False
        if check_images:
            if not path.is_file():
                rejected_images["missing_file"] += 1
                continue
            try:
                aw, ah = upright_size(path)
            except Exception:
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
        if dataset.lower() == "bepli" and audit_status != "complete":
            unverified_reasons.add(f"manual_audit:{audit_status or 'pending'}")

        images_out.append({
            "id": new_id,
            "file_name": img["file_name"],
            "width": w,
            "height": h,
            "source": dataset,
            "source_image_id": img["id"],
            "group_id": f"{dataset}:{img['id']}",  # placeholder until dedup/grouping assigns real groups
            "rescaled_from": [img["width"], img["height"]] if rescaled else None,
            "has_unverified_objects": bool(unverified_reasons),
            "unverified_reasons": sorted(unverified_reasons),
            "manual_audit_status": audit_status if dataset.lower() == "bepli" else None,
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
        )) if dataset.lower() == "bepli" else {},
        "unverified_image_reasons": dict(Counter(
            reason for image in images_out for reason in image["unverified_reasons"]
        )),
        "kept_instances_per_class": {n: kept_per_class[n] for n in taxonomy.values()},
        "source_label_actions": label_stats,
        "mapping_entries_not_in_source": unused_mapping,
    }
    return coco, report
