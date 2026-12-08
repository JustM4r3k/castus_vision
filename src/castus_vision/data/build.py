"""Reproducible source-dataset import, merging, splitting and YOLO export."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml

from castus_vision.coco_io import save_json
from castus_vision.configuration import resolved_path
from castus_vision.data.dedup import cluster_images, compute_hashes
from castus_vision.data.export_yolo import export_yolo
from castus_vision.data.import_coco import import_coco
from castus_vision.data.merge import merge_cocos
from castus_vision.data.report import composition_report
from castus_vision.data.split import assign_splits, check_leakage
from castus_vision.taxonomy import load_taxonomy
from castus_vision.data.split import SPLITS


def build_dataset(config: dict, dry_run: bool = False, link: bool = False) -> dict:
    """Build the dataset named by ``config`` without modifying its source datasets."""
    root = Path(config["_root"])
    taxonomy_path = resolved_path(config, config["taxonomy"])
    taxonomy = load_taxonomy(taxonomy_path)
    sources = []
    for name in config["datasets"]:
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError(f"Invalid dataset name: {name!r}")
        source = root / "datasets" / name
        annotations = source / "annotations.json"
        images = source / "images"
        mapping = source / "mapping.yaml"
        for required in (annotations, images, mapping):
            if not required.exists():
                raise FileNotFoundError(f"Dataset '{name}' is incomplete; missing {required}")
        sources.append((name, annotations, images, mapping))

    split = {key: float(config["split"][key]) for key in ("train", "val", "test")}
    seed = int(config["split"].get("seed", 42))
    with tempfile.TemporaryDirectory(prefix="castus-build-") as temp:
        internal_paths = []
        import_reports = {}
        for index, (name, annotations, images, mapping) in enumerate(sources):
            audit_path = annotations.parent / "audit.csv"
            imported, report = import_coco(
                name,
                annotations,
                images,
                mapping,
                taxonomy_path=taxonomy_path,
                manual_audit_path=audit_path if audit_path.is_file() else None,
            )
            path = Path(temp) / f"{index}.json"
            save_json(imported, path)
            internal_paths.append(path)
            import_reports[name] = report
        coco = merge_cocos(internal_paths)
        hashes = compute_hashes(coco)
        duplicate_groups, dedup_report = cluster_images(hashes)
        groups = _combine_groups(coco, duplicate_groups)
        existing = None
        frozen_manifest = config["split"].get("manifest")
        if frozen_manifest:
            frozen_path = Path(frozen_manifest)
            if not frozen_path.is_absolute():
                frozen_path = root / frozen_path
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            raw_assignments = frozen.get("assignments", frozen.get("images", {}))
            if not isinstance(raw_assignments, dict):
                raise ValueError(f"{frozen_path}: split manifest assignments must be a mapping")
            existing = {
                key: value["split"] if isinstance(value, dict) else value
                for key, value in raw_assignments.items()
            }
            invalid = {key: value for key, value in existing.items() if value not in SPLITS}
            if invalid:
                raise ValueError(f"{frozen_path}: invalid split assignments: {invalid}")
        assignment, excluded, conflicts = assign_splits(
            coco, groups, split, seed=seed, existing=existing
        )
        leakage = check_leakage(assignment, groups, hashes)
        if any(leakage.values()):
            raise ValueError(f"Duplicate leakage detected: {leakage}")

        source_provenance = []
        for name, annotations, _, mapping in sources:
            conversion_report = annotations.parent / "conversion_report.json"
            audit_path = annotations.parent / "audit.csv"
            source_provenance.append({
                "name": name,
                "annotations_sha256": _sha256(annotations),
                "mapping_sha256": _sha256(mapping),
                "conversion_report_sha256": _sha256(conversion_report)
                if conversion_report.is_file() else None,
                "audit_sha256": _sha256(audit_path) if audit_path.is_file() else None,
            })
        manifest_content = {
            "sources": source_provenance,
            "taxonomy": {"name": _taxonomy_name(taxonomy_path), "classes": list(taxonomy.values())},
            "split": split,
            "seed": seed,
            "image_sha256": {key: value["sha256"] for key, value in sorted(hashes.items())},
            "group_ids": groups,
            "assignments": assignment,
            "split_conflicts": conflicts,
            "excluded": excluded,
        }
        build_id = hashlib.sha256(
            json.dumps(manifest_content, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        report = composition_report(coco, assignment, excluded)
        report.update({
            "build_id": build_id,
            "source_imports": import_reports,
            "deduplication": dedup_report,
            "split_conflicts": conflicts,
            "leakage_check": leakage,
            "validation_warnings": [
                f"{name}: {count} source image(s) were invalid or unavailable"
                for name, item in import_reports.items()
                if (count := item["source_images"] - item["kept_images"]) > 0
            ],
            "source_images": sum(item["source_images"] for item in import_reports.values()),
            "accepted_source_images": len(assignment),
            "quarantined_or_invalid_source_images": sum(
                item["source_images"] for item in import_reports.values()
            ) - len(assignment),
        })
        totals = {
            name: sum(report["splits"][split_name]["classes"][name] for split_name in ("train", "val", "test"))
            for name in taxonomy.values()
        }
        nonzero = [count for count in totals.values() if count]
        report["class_imbalance"] = {
            "instances_per_class": totals,
            "max_to_min_nonzero_ratio": max(nonzero) / min(nonzero) if nonzero else None,
            "classes_with_zero_instances": [name for name, count in totals.items() if not count],
        }
        result = {
            "build_id": build_id,
            "manifest": manifest_content,
            "summary": report,
            "dry_run": dry_run,
        }
        if dry_run:
            return result
        if not assignment:
            raise ValueError("No images are eligible for dataset export; review the dataset summary")

        build_root = root / "final_dataset"
        output = build_root / build_id
        if output.exists():
            saved = output / "dataset_manifest.json"
            if saved.is_file() and json.loads(saved.read_text(encoding="utf-8")) == manifest_content:
                verify_dataset_build(output, manifest_content)
                result["output"] = str(output)
                result["already_built"] = True
                return result
            raise FileExistsError(f"Refusing to overwrite existing dataset directory: {output}")
        build_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{build_id}-", dir=build_root) as stage_name:
            stage = Path(stage_name)
            export_yolo(coco, assignment, stage, link=link, dataset_root=output)
            save_json(manifest_content, stage / "dataset_manifest.json")
            save_json(report, stage / "dataset_summary.json")
            taxonomy_copy = {
                "name": _taxonomy_name(taxonomy_path),
                "classes": list(taxonomy.values()),
            }
            (stage / "taxonomy.yaml").write_text(
                yaml.safe_dump(taxonomy_copy, sort_keys=False), encoding="utf-8"
            )
            save_json(_file_inventory(stage), stage / "files_sha256.json")
            try:
                os.rename(stage, output)
            except FileExistsError:
                raise FileExistsError(f"Refusing to overwrite existing dataset directory: {output}")
        result["output"] = str(output)
        result["already_built"] = False
        return result


def verify_dataset_build(output: Path, expected_manifest: dict | None = None) -> None:
    """Verify a prepared build has not been edited or partially deleted."""
    manifest_path = output / "dataset_manifest.json"
    checksum_path = output / "files_sha256.json"
    if not manifest_path.is_file() or not checksum_path.is_file():
        raise ValueError(f"Dataset build is missing integrity metadata: {output}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected_manifest is not None and manifest != expected_manifest:
        raise ValueError(f"Prepared dataset manifest does not match the selected experiment: {output}")
    recorded = json.loads(checksum_path.read_text(encoding="utf-8"))
    actual = _file_inventory(output)
    if actual != recorded:
        raise ValueError(f"Prepared dataset files differ from their build record: {output}")


def _file_inventory(root: Path) -> dict[str, str]:
    excluded = {"dataset_manifest.json", "files_sha256.json"}
    inventory = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in excluded:
            inventory[relative] = _sha256(path)
    return inventory


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _taxonomy_name(path: Path) -> str:
    with path.open(encoding="utf-8") as file:
        return str(yaml.safe_load(file).get("name", path.stem))


def _combine_groups(coco: dict, duplicate_groups: dict[str, str]) -> dict[str, str]:
    """Keep duplicates and related frames/scenes in one split."""
    parent = {key: key for key in duplicate_groups}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(first: str, second: str) -> None:
        a, b = find(first), find(second)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first_by_group = {}
    for image in coco["images"]:
        key = image["key"]
        union(key, duplicate_groups[key])
        group_id = image.get("group_id")
        if group_id is not None:
            first = first_by_group.setdefault(str(group_id), key)
            union(key, first)
    roots = {}
    for key in parent:
        roots.setdefault(find(key), []).append(key)
    return {key: min(members) for members in roots.values() for key in members}
