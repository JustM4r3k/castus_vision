"""Render original COCO masks beside the polygons eligible for YOLO export."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from castus_vision.coco_io import image_path
from castus_vision.data.export_yolo import annotation_to_polygon
from castus_vision.data.mask_export import decode_segmentation

PALETTE = [(255, 64, 64), (64, 200, 255), (255, 200, 32), (100, 230, 120),
           (210, 100, 255), (255, 130, 40), (70, 220, 200)]


def _overlay(image: Image.Image, anns: list[dict], converted: bool) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = base.size
    for ann in anns:
        color = PALETTE[int(ann["category_id"]) % len(PALETTE)]
        if converted:
            poly, _ = annotation_to_polygon(ann, width, height)
            if poly is not None:
                points = list(zip(poly[0::2], poly[1::2]))
                points = [(x * width, y * height) for x, y in points]
                draw.polygon(points, fill=(*color, 75), outline=(*color, 255))
        else:
            mask = decode_segmentation(ann["segmentation"], width, height).astype(bool)
            alpha = Image.new("RGBA", base.size, (*color, 0))
            alpha.putalpha(Image.fromarray(mask.astype(np.uint8) * 90))
            overlay.alpha_composite(alpha)
            draw = ImageDraw.Draw(overlay)
    return Image.alpha_composite(base, overlay).convert("RGB")


def render_comparison(coco: dict, image: dict, annotations: list[dict], output: Path | str) -> Path:
    """Write side-by-side original annotation and supported YOLO polygon overlays."""
    path = image_path(coco, image)
    with Image.open(path) as opened:
        source = ImageOps.exif_transpose(opened).convert("RGB")
    original = _overlay(source, annotations, converted=False)
    converted = _overlay(source, annotations, converted=True)
    canvas = Image.new("RGB", (source.width * 2, source.height + 28), "white")
    canvas.paste(original, (0, 28))
    canvas.paste(converted, (source.width, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"COCO original | {image['key']}", fill="black")
    draw.text((source.width + 8, 8), "YOLO-exportable polygons", fill="black")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output
