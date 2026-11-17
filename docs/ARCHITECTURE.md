# Architecture

## Data path

1. `configs/taxonomy.yaml` fixes the seven class IDs. `configs/mappings/{taco,bepli}.yaml` maps each source category to a class, `review`, or `ignore`.
2. `scripts/import_dataset.py` calls `castus_vision.data.import_coco.import_coco`. It validates source labels and masks, records image-level unverified reasons, and writes internal COCO plus an import report.
3. `scripts/build_splits.py` merges internal COCO inputs, hashes/images for duplicate grouping, and uses `data.split.assign_splits`. Existing manifest assignments remain pinned for retained images. Unverified, zero-label, and polygon-unrepresentable images are excluded before split assignment.
4. `data.export_yolo` exports only assigned safe images. It refuses to export flagged images, empty images, or unsupported masks rather than silently dropping an annotation. `scripts/make_yolo_lists.py` creates the source-specific lists consumed by the trainer.
5. `data.mask_export` is the shared polygon representability check. One-polygon YOLO labels cannot encode holes or disconnected instances; it measures the rasterized polygon IoU and quarantines affected images.
6. `scripts/audit_masks.py` records instance IoU, retained area, connected components, holes, and dataset/class/size group summaries. `scripts/visualize_masks.py` renders original COCO masks next to supported converted polygons.
7. `train.runner` and `train.trainer` wrap Ultralytics training/evaluation. `inference.predict_image` is the local CPU-capable one-image path and writes original-coordinate boxes plus mask PNGs.

## Output boundaries

`datasets/mapping_v2/` is new and versioned. `configs/splits/splits.json` is treated as the historical frozen source and is read only; the updated split manifest is written under `datasets/mapping_v2/merged/`. A–D run artifacts remain untouched. Existing train configs retain their paths for historical reproducibility; a new mapping-v2 run must explicitly set a new run name and dataset root.

## Local versus GPU work

Mapping validation, import/validation, splitting, export, audits, visualization, and single-image prediction can run on CPU. Full training is a GPU-VM activity. The data/import modules depend on NumPy, Pillow, PyYAML, and pycocotools; model prediction/training additionally uses PyTorch and Ultralytics.
