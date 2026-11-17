from pathlib import Path

from PIL import Image

from castus_vision.data.mask_viz import render_comparison
from castus_vision.data.report import composition_report, report_markdown
from scripts.audit_masks import audit_masks


def test_exclusion_report_includes_dataset_fraction_and_mask_audit(tmp_path):
    coco = {
        "categories": [{"id": 0, "name": "can"}],
        "images": [
            {"id": 1, "key": "bepli/a.png", "source": "bepli", "width": 20, "height": 20},
            {"id": 2, "key": "bepli/b.png", "source": "bepli", "width": 20, "height": 20},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "area": 100,
             "segmentation": [[2, 2, 12, 2, 12, 12, 2, 12]]},
            {"id": 2, "image_id": 2, "category_id": 0, "area": 100,
             "segmentation": [[2, 2, 12, 2, 12, 12, 2, 12]]},
        ],
    }
    report = composition_report(coco, {"bepli/a.png": "train"}, {"bepli/b.png": "no_annotations"})
    assert report["excluded_by_source"]["bepli"]["fraction_of_source_images"] == 0.5
    assert "50.0%" in report_markdown(report)
    audit, rows = audit_masks(coco)
    assert len(rows) == 2
    assert rows[0]["polygon_iou"] == 1.0
    assert audit["by_dataset_class_size"]["bepli|can|>=96px"]["instances"] == 2

    image_path = tmp_path / "source.png"
    Image.new("RGB", (20, 20)).save(image_path)
    render_coco = {
        **coco,
        "info": {"image_roots": {"bepli": str(tmp_path)}},
    }
    image = render_coco["images"][0]
    image["file_name"] = "source.png"
    output = render_comparison(render_coco, image, render_coco["annotations"][:1], tmp_path / "compare.png")
    assert Path(output).is_file()
    assert Image.open(output).size == (40, 48)
