"""Render source COCO annotations for a quick visual and statistical inspection."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from castus_vision.coco_io import load_coco
from castus_vision.data.mask_export import decode_segmentation
from castus_vision.data.import_coco import _validate_source_structure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--image", help="inspect one image by COCO file_name")
    parser.add_argument("--class-name", help="only include images containing this category")
    parser.add_argument("--output", type=Path, default=ROOT / "inspection")
    args = parser.parse_args()
    if args.dataset in {".", ".."} or Path(args.dataset).name != args.dataset:
        parser.error("--dataset must be a dataset directory name")
    source = ROOT / "datasets" / args.dataset
    annotations_path = source / "annotations.json"
    coco = load_coco(annotations_path)
    _validate_source_structure(coco, annotations_path)
    categories = {item["id"]: item["name"] for item in coco["categories"]}
    annotations = defaultdict(list)
    counts = Counter()
    for ann in coco["annotations"]:
        annotations[ann["image_id"]].append(ann)
        counts[categories[ann["category_id"]]] += 1
    selected = []
    for image in coco["images"]:
        if args.image and image["file_name"] != args.image:
            continue
        anns = annotations[image["id"]]
        if args.class_name and not any(
            categories[ann["category_id"]] == args.class_name for ann in anns
        ):
            continue
        selected.append((image, anns))
    selected = selected[:1] if args.image else selected[:max(args.count, 0)]
    if not selected:
        raise ValueError("No matching images found")
    output = args.output.resolve() / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    colors = [(255, 60, 60), (60, 220, 90), (50, 130, 255), (240, 200, 30)]
    for image, anns in selected:
        path = source / "images" / image["file_name"]
        with Image.open(path) as opened:
            canvas = opened.convert("RGBA")
        for index, ann in enumerate(anns):
            mask = decode_segmentation(ann["segmentation"], image["width"], image["height"])
            color = colors[index % len(colors)]
            overlay = Image.new("RGBA", canvas.size, color + (85,))
            mask_image = Image.fromarray(mask * 255, mode="L")
            canvas = Image.composite(overlay, canvas, mask_image)
            draw = ImageDraw.Draw(canvas, "RGBA")
            draw.text((ann.get("bbox", [0, 0])[0], ann.get("bbox", [0, 0])[1]),
                      categories[ann["category_id"]], fill=color + (255,))
        destination = output / (Path(image["file_name"]).stem + "_inspection.png")
        canvas.convert("RGB").save(destination)
        print(destination)
    print(f"Images: {len(coco['images'])}; annotations: {len(coco['annotations'])}")
    print(f"Instances per class: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
