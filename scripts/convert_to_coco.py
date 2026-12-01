"""Convert LabelMe polygon annotations or validate/import an existing COCO dataset."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from castus_vision.annotations import AnnotationError, normalize_annotation
from castus_vision.coco_io import upright_size
from castus_vision.data.import_coco import _validate_source_structure


def convert_labelme(input_dir: Path, name: str, output_root: Path) -> Path:
    _validate_dataset_name(name)
    json_files = sorted(input_dir.rglob("*.json"))
    if not json_files:
        raise ValueError(f"No LabelMe JSON files found under {input_dir}")
    output = output_root / name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    labels = set()
    images, annotations = [], []
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".castus-labelme-", dir=output_root) as temp:
        staged = Path(temp) / name
        image_dir = staged / "images"
        image_dir.mkdir(parents=True)
        seen_images = set()
        for json_path in json_files:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(data.get("shapes"), list):
                raise ValueError(f"{json_path}: expected LabelMe 'shapes' list")
            image_ref = data.get("imagePath")
            if not image_ref:
                raise ValueError(f"{json_path}: missing imagePath (embedded imageData is not supported)")
            image_path = (json_path.parent / image_ref).resolve()
            try:
                relative = image_path.relative_to(input_dir.resolve())
            except ValueError as exc:
                raise ValueError(f"{json_path}: imagePath resolves outside {input_dir}") from exc
            if not image_path.is_file():
                raise FileNotFoundError(f"{json_path}: image not found: {image_path}")
            with Image.open(image_path) as image:
                width, height = image.size
            if data.get("imageWidth", width) != width or data.get("imageHeight", height) != height:
                raise ValueError(f"{json_path}: image dimensions do not match LabelMe metadata")
            output_name = relative.as_posix()
            if output_name.casefold() in seen_images:
                raise ValueError(f"Multiple LabelMe files reference the same image: {output_name}")
            seen_images.add(output_name.casefold())
            destination = image_dir / Path(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, destination)
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": output_name, "width": width, "height": height})
            instances = {}
            group_labels = {}
            for shape_index, shape in enumerate(data["shapes"]):
                if shape.get("shape_type", "polygon") != "polygon":
                    raise ValueError(
                        f"{json_path}: unsupported shape_type {shape.get('shape_type')!r}; "
                        "only true polygons are converted (rectangles are not turned into masks)"
                    )
                label = shape.get("label")
                points = shape.get("points")
                if not isinstance(label, str) or not label or not isinstance(points, list) or len(points) < 3:
                    raise ValueError(f"{json_path}: polygon shapes need a label and at least three points")
                flattened = []
                xy = []
                for point in points:
                    if not isinstance(point, list) or len(point) != 2:
                        raise ValueError(f"{json_path}: malformed polygon point {point!r}")
                    x, y = float(point[0]), float(point[1])
                    if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x <= width and 0 <= y <= height):
                        raise ValueError(f"{json_path}: polygon point is non-finite or outside the image")
                    flattened.extend([x, y])
                    xy.append((x, y))
                area = abs(sum(
                    xy[i][0] * xy[(i + 1) % len(xy)][1] - xy[(i + 1) % len(xy)][0] * xy[i][1]
                    for i in range(len(xy))
                )) / 2
                if area <= 0:
                    raise ValueError(f"{json_path}: polygon has zero area")
                group_id = shape.get("group_id")
                if group_id is not None:
                    if not isinstance(group_id, (int, str)) or isinstance(group_id, bool):
                        raise ValueError(f"{json_path}: group_id must be an integer or string")
                    prior_label = group_labels.setdefault(group_id, label)
                    if prior_label != label:
                        raise ValueError(f"{json_path}: group_id {group_id!r} has inconsistent labels")
                instance_key = (
                    ("group", group_id) if group_id is not None else ("shape", shape_index)
                )
                instances.setdefault(instance_key, {"label": label, "polygons": []})["polygons"].append(flattened)
            for instance in instances.values():
                try:
                    normalized = normalize_annotation(
                        instance["polygons"], None, width, height
                    )
                except AnnotationError as error:
                    raise ValueError(f"{json_path}: invalid LabelMe polygon: {error.reason}") from error
                label = instance["label"]
                labels.add(label)
                annotations.append({
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": label,
                    "segmentation": normalized["segmentation"],
                    "area": normalized["area"],
                    "bbox": normalized["bbox"],
                    "iscrowd": 0,
                })
        label_ids = {label: index + 1 for index, label in enumerate(sorted(labels))}
        for annotation in annotations:
            annotation["category_id"] = label_ids[annotation["category_id"]]
        coco = {
            "info": {"description": f"Converted from LabelMe: {name}", "source_format": "LabelMe"},
            "images": images,
            "annotations": annotations,
            "categories": [{"id": label_ids[label], "name": label} for label in sorted(labels)],
        }
        (staged / "annotations.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
        (staged / "conversion_report.json").write_text(json.dumps({
            "source_format": "LabelMe",
            "source_directory": str(input_dir),
            "source_annotation_files": len(json_files),
            "converted_images": len(images),
            "converted_instances": len(annotations),
            "category_names": sorted(labels),
            "source_annotations_sha256": {
                str(path.relative_to(input_dir)): _sha256(path) for path in json_files
            },
            "source_images_sha256": {
                record["file_name"]: _sha256(image_dir / Path(record["file_name"]))
                for record in images
            },
        }, indent=2), encoding="utf-8")
        (staged / "mapping.yaml").write_text(yaml.safe_dump({
            "labels": {label: "review" for label in sorted(labels)}
        }, sort_keys=False), encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, output)
    return output


def import_coco(annotations: Path, images: Path, name: str, output_root: Path) -> Path:
    _validate_dataset_name(name)
    coco = json.loads(annotations.read_text(encoding="utf-8"))
    _validate_source_structure(coco, annotations)
    for image in coco["images"]:
        relative = Path(image["file_name"])
        image_path = (images / relative).resolve()
        try:
            image_path.relative_to(images.resolve())
        except ValueError as error:
            raise ValueError(f"COCO image path escapes image root: {image['file_name']}") from error
        if not image_path.is_file():
            raise FileNotFoundError(f"COCO image file not found: {image_path}")
        actual_size = upright_size(image_path)
        if actual_size != (image["width"], image["height"]):
            raise ValueError(
                f"{image_path}: image dimensions {actual_size} do not match COCO "
                f"{(image['width'], image['height'])}"
            )
    image_by_id = {image["id"]: image for image in coco["images"]}
    for annotation in coco["annotations"]:
        image = image_by_id[annotation["image_id"]]
        try:
            normalize_annotation(
                annotation["segmentation"], annotation.get("bbox"),
                image["width"], image["height"],
            )
        except AnnotationError as error:
            raise ValueError(
                f"COCO annotation {annotation['id']} cannot be validated: {error.reason}"
            ) from error
    output = output_root / name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".castus-coco-", dir=output_root) as temp:
        staged = Path(temp) / name
        target_images = staged / "images"
        target_images.mkdir(parents=True)
        for record in coco["images"]:
            relative = Path(record["file_name"])
            source = (images / relative).resolve()
            try:
                source.relative_to(images.resolve())
            except ValueError as exc:
                raise ValueError(f"COCO image path escapes image root: {record['file_name']}") from exc
            if not source.is_file():
                raise FileNotFoundError(f"COCO image file not found: {source}")
            destination = target_images / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        shutil.copy2(annotations, staged / "annotations.json")
        (staged / "conversion_report.json").write_text(json.dumps({
            "source_format": "COCO",
            "source_annotations": str(annotations),
            "source_images": str(images),
            "annotation_file_sha256": _sha256(annotations),
            "validated_images": len(coco["images"]),
            "validated_instances": len(coco["annotations"]),
            "category_names": [category["name"] for category in coco["categories"]],
            "source_image_sha256": {
                record["file_name"]: _sha256((images / record["file_name"]).resolve())
                for record in coco["images"]
            },
        }, indent=2), encoding="utf-8")
        (staged / "mapping.yaml").write_text(yaml.safe_dump({
            "labels": {category["name"]: "review" for category in coco["categories"]}
        }, sort_keys=False), encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("labelme", "coco"), required=True)
    parser.add_argument("--input-dir", type=Path, help="LabelMe JSON and image root")
    parser.add_argument("--annotations", type=Path, help="COCO JSON file")
    parser.add_argument("--images", type=Path, help="COCO source image root")
    parser.add_argument("--name", required=True, help="new dataset name")
    parser.add_argument("--output-root", type=Path, default=ROOT / "datasets")
    args = parser.parse_args()
    if args.format == "labelme":
        if not args.input_dir:
            parser.error("--input-dir is required for LabelMe")
        result = convert_labelme(args.input_dir.resolve(), args.name, args.output_root.resolve())
    else:
        if not args.annotations or not args.images:
            parser.error("--annotations and --images are required for COCO")
        result = import_coco(
            args.annotations.resolve(), args.images.resolve(), args.name, args.output_root.resolve()
        )
    print(f"Created source dataset structure: {result}")


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_dataset_name(name: str) -> None:
    if (
        not name or name in {".", ".."} or Path(name).name != name
        or any(char in name for char in '<>:"/\\|?*')
    ):
        raise ValueError(f"Dataset name must be a simple directory name: {name!r}")


if __name__ == "__main__":
    main()
