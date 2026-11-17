# Quickstart

Run commands from the `castus_vision/` directory. The checked-in scripts work on Windows PowerShell; replace `\` with `/` on Linux.

Newly added entry points are `validate_mappings.py`, `create_manual_audit_template.py`, `audit_masks.py`, `visualize_masks.py`, `predict_image.py`, and `tiny_overfit.py`. Existing import, validation, split, export, and training scripts remain available; dataset preparation now defaults to a separate versioned output.

## Install and test locally

Python 3.10+ is required. CPU is sufficient for mapping checks, data preparation, validation, visualization, and prediction. Install PyTorch for the target device using the official PyTorch selector; then install this project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

The source checkout includes the main folders `TACO/` and `BePLi_dataset_v2/` one level above this project. Check the current mapping keys against the actual COCO categories:

```powershell
python scripts/validate_mappings.py
```

Expected output reports 60 TACO categories/mapping entries and 13 BePLi categories/mapping entries. Missing, extra, duplicate, or invalid targets make the command fail.

## Build a new, versioned dataset

```powershell
python scripts/prepare_dataset.py --raw-root .. --skip-download --frozen-splits configs\splits\splits.json --output-root datasets\mapping_v2
```

`--skip-download` is deliberate: this command reads the source data already present and does not fetch large archives. Outputs are under `datasets/mapping_v2/internal/`, `datasets/mapping_v2/merged/`, and `datasets/mapping_v2/yolo/`. It carries retained image assignments forward from the historical frozen manifest and writes a new dataset version/manifest; A–D input files and runs are not updated. Changed frozen assignments stop the build. Missing frozen IDs are reported; inspect `merged/composition_report.md` and `merged/splits.json` for exclusion reasons and source-specific counts/fractions. With no human audit CSV, **all BePLi images are excluded**.

The importer also writes per-source `*.import_report.json` reports. Review missing/unreadable files and rejected annotations. The BePLi COCO file includes plastic annotations only, so a separate person must inspect images for visible nonplastic CASTUS objects before treating them as fully annotated.

Create a row for every BePLi image, inspect each image and its annotations, and mark `complete` only when every visible litter object relevant to the seven-class task has a correct annotation or has been corrected in the source COCO. Record reviewer, date, and notes for every approval. Mark unresolved images `incomplete` or leave them `pending`. Preserve this CSV with the exact source/mapping version. The importer hashes it into internal COCO metadata and only complete rows pass the completeness gate:

```powershell
python scripts/create_manual_audit_template.py --source-json ..\BePLi_dataset_v2\plastic_coco\annotation\all_plastic_coco.json --output datasets\bepli_manual_audit.csv
# After a person has inspected and completed the CSV:
python scripts/prepare_dataset.py --raw-root .. --skip-download --bepli-manual-audit datasets\bepli_manual_audit.csv --output-root datasets\mapping_v2
```

The `others` label remains `review` even after image completeness approval; do not use those images until the category mapping has itself been reviewed and updated. Review/ignore annotations, invalid/crowd annotations, and bad masks remain excluded after manual completeness approval.

## Inspect labels and mask fidelity

Validate internal COCO (file/image/mask geometry):

```powershell
python scripts/validate_dataset.py datasets\mapping_v2\internal\taco.coco.json
```

Generate per-instance polygon IoU, retained area, connected-component/hole counts, grouped by source/class/object size, and deterministic side-by-side galleries:

```powershell
python scripts/audit_masks.py --merged datasets\mapping_v2\merged\merged.coco.json --output outputs\mask_audit
```

For a selected image, render original COCO masks beside the polygons eligible for YOLO:

```powershell
python scripts/visualize_masks.py --merged datasets\mapping_v2\merged\merged.coco.json --image-key "taco/batch_1/000006.jpg" --output outputs\masks\example.png
```

The image key is `<dataset>/<file_name>`; use the exact key from `merged/merged.coco.json`. A repeatable 12-image gallery is:

```powershell
python scripts/visualize_masks.py --merged datasets\mapping_v2\merged\merged.coco.json --gallery-count 12 --output outputs\masks\gallery
```

YOLO polygon labels cannot represent holes or multipart instances as one exact object mask. Images containing a multipart mask, a hole, a mask under 4 pixels, or a polygon round-trip IoU below 0.95 are excluded as a whole; no individual visible instance is silently dropped. The audit quantifies these exclusions. This conservative policy may discard many tiny BePLi fragments; inspect the per-class/size report before revisiting it. The model must not be trained on these images as if the omitted pixels were background.

## Predict on one image

The new `predict_image.py` entry point accepts `--weights`, `--image`, and `--output`. It runs on CPU by default and writes an annotated image, `predictions.json`, and one binary PNG mask per detection. JSON boxes and masks use original-image pixel coordinates:

```powershell
python scripts/predict_image.py --weights runs\A_taco_only\weights\best.pt --image ..\TACO\data\batch_1\000006.jpg --output outputs\prediction --device cpu
```

Use `--device 0` for GPU if available and `--confidence 0.25` to set the score threshold. A bounding box is the rectangle around an object; the segmentation mask is the predicted pixel region. Confidence is the model score, not a probability guaranteed to be calibrated. Low-confidence outputs may be filtered by the threshold.

## Inspect common failures

Start with import rejection/unverified reasons, then internal geometry errors and split/mask reports:

```powershell
Get-Content datasets\mapping_v2\internal\taco.import_report.json
python scripts/validate_dataset.py datasets\mapping_v2\internal\taco.coco.json
Get-Content datasets\mapping_v2\merged\composition_report.md
Get-Content outputs\mask_audit\mask_audit.json
```

- Wrong class: compare source label → action in `configs/mappings/*.yaml` and verify the category ID in `configs/taxonomy.yaml`.
- Empty label file: inspect the split manifest and source image; this build excludes zero-label images.
- Unreadable image or size mismatch: inspect `rejected_images` in the import report and compare the source COCO dimensions with the image.
- Unexportable mask: search `splits.json` for a `mask_export:` reason and inspect the original/converted overlay. The image is excluded as a whole.
- Missing weights: point `--weights` at an existing `.pt`; prediction stops with an explicit file error.
- Low-confidence prediction: check that the correct weights and image were selected, then adjust `--confidence` consciously.

## Optional 24-image overfit sanity check

This is a pipeline diagnostic, not generalization evidence: train and validation use the same deterministic 24 images. It does not modify the source dataset or previous runs.

```powershell
python scripts/tiny_overfit.py --dataset-root datasets\mapping_v2\yolo --list datasets\mapping_v2\yolo\train_taco.txt --weights yolo26s-seg.pt --output runs\tiny_overfit_v2 --count 24 --seed 42 --epochs 40 --imgsz 640 --device 0
```

Use `--device cpu` if no GPU is available (training will be much slower). The output path must not already exist. The script refuses empty labels and missing files, creates a separate diagnostic dataset, and uses the same-image split explicitly.

## Metrics and training location

Training configs and A–D run history are kept. Real training belongs on the GPU VM; do not launch a full run before reviewing mapping, exclusion, mask-audit, and BePLi completeness results. To run a new mapping-v2 experiment, set `data.root=datasets/mapping_v2/yolo` and use a new `run_name`; do not overwrite A–D outputs.

- **mAP50** averages precision over classes at a single 0.50 IoU match threshold.
- **mAP50–95** averages over IoU thresholds 0.50 through 0.95 and is stricter.
- **Recall** is the fraction of ground-truth objects found under the metric's matching/confidence protocol.
- These are dataset-level metrics, not the percentage of real-world detections that succeed. In particular, mAP is **not** a detection success rate.

BePLi use is subject to its non-profit, non-commercial research terms. Do not compare mapping-v2 metrics to A–D as a controlled experiment: the category decisions, excluded images, and dataset version differ.
