"""Render one COCO-vs-YOLO mask comparison or a deterministic sample gallery.

    python scripts/visualize_masks.py --merged datasets/mapping_v2/merged/merged.coco.json --image-key taco/000001.jpg --output outputs/masks/one.png
    python scripts/visualize_masks.py --merged datasets/mapping_v2/merged/merged.coco.json --gallery-count 12 --output outputs/masks/gallery
"""
from __future__ import annotations

import argparse
from pathlib import Path

from castus_vision.coco_io import load_coco
from castus_vision.data.mask_viz import render_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged", type=Path, default=Path("datasets/mapping_v2/merged/merged.coco.json"))
    parser.add_argument("--image-key")
    parser.add_argument("--gallery-count", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.image_key) == (args.gallery_count is not None):
        parser.error("choose exactly one of --image-key or --gallery-count")
    if args.gallery_count is not None and args.gallery_count < 1:
        parser.error("--gallery-count must be positive")

    coco = load_coco(args.merged)
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    if args.image_key:
        images = [image for image in coco["images"] if image["key"] == args.image_key]
        if not images:
            parser.error(f"image key not found: {args.image_key}")
        targets = images
    else:
        targets = sorted(coco["images"], key=lambda image: image["key"])[:args.gallery_count]
    for index, image in enumerate(targets):
        output = args.output if args.image_key else args.output / f"{index:03d}_{image['key'].replace('/', '_')}.png"
        render_comparison(coco, image, anns_by_image.get(image["id"], []), output)
    print(f"Rendered {len(targets)} comparison(s) to {args.output}")


if __name__ == "__main__":
    main()
