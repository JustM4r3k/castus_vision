# CASTUS Vision

CASTUS Vision is a small, configurable framework for litter instance-segmentation experiments. It uses COCO instance annotations as the source format and Ultralytics YOLO segmentation for training, prediction and evaluation. It does not implement depth estimation, robot control, custom losses or source-weighted sampling.

## 1. Install

```powershell
git clone https://github.com/JustM4r3k/castus_vision.git
cd castus_vision
python3.10 -m venv venv && source venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch for the machine **before** the project requirements. For CPU-only use:

```powershell
python -m pip install torch torchvision
```

For an NVIDIA GPU, choose a PyTorch wheel that matches the host driver using the official PyTorch installation selector; do not copy a CUDA wheel command from another machine. Then install and check the project:

```powershell
python -m pip install -e ".[training,test]"
python scripts/setup.py
python -m pytest -q
```

The setup check reports missing packages and CUDA status; it does not install a CUDA build, download data or start training.

## 2. Add a dataset

Each source dataset lives at `datasets/<name>/`:

```text
datasets/taco/
├── images/                 # May contain nested directories
├── annotations.json       # COCO instance segmentation
└── mapping.yaml
```

COCO `file_name` values are relative to `images/`. COCO polygon and RLE masks are accepted. To convert a COCO folder placed under `datasets/_incoming/`:

```powershell
python scripts/convert_to_coco.py --format coco --annotations datasets/_incoming/taco/annotations.json --images datasets/_incoming/taco/images --name taco
```

For LabelMe, only polygon shapes can be faithfully converted. Rectangles, points, lines and embedded-only image data fail clearly rather than becoming invented masks:

```powershell
python scripts/convert_to_coco.py --format labelme --input-dir datasets/_incoming/labelme_taco --name taco
```

The converter generates a mapping with every new category set to `review`. Edit `datasets/<name>/mapping.yaml` before building. For example:

```yaml
labels:
  "Clear plastic bottle": plastic_bottle
  "Drink can": can
  "Unlabeled litter": review
  "Road sign": ignore
```

Every source category must be listed. Targets must be active taxonomy class names, `ignore`, or `review`. Both `review` and `ignore` conservatively quarantine an image by default; this prevents incomplete images from being treated as complete background. Ignored categories are not silently reassigned.

For a partially labeled source, opt into a complete manual audit in its mapping:

```yaml
require_complete_audit: true
labels:
  "Plastic bottle": plastic_bottle
```

Create a pending audit template with `python scripts/create_manual_audit_template.py --source-json datasets/<name>/annotations.json --output datasets/<name>/audit.csv`, then fill each row with a `complete`, `incomplete` or `pending` status and reviewer details. Only audited-complete images can enter training when this policy is enabled.

Source datasets are treated as read-only. Invalid or unrepresentable annotations, unresolved classes, images with no kept instances, and images containing review/ignore categories do not enter the ordinary supervised split. These checks cannot guarantee that every visible object has been annotated.

## 3. Choose a taxonomy and experiment

The class order in `config/taxonomy.yaml` defines zero-based YOLO class IDs:

```yaml
name: castus_3classes
classes:
  - plastic_bottle
  - can
  - other_trash
```

Example one- and two-class taxonomies are in `config/taxonomies/`. Point an experiment's `taxonomy:` setting at the desired file and update each source mapping to use only those target names. The example training configuration is `config/trainconf.yaml`; saved examples live in `config/experiments/`.

## 4. Build a dataset

Choose dataset names, split ratios, a seed, and optional pretrained checkpoint in the selected experiment YAML. Then validate and preview the build:

```powershell
python scripts/make_dataset.py --config config/trainconf.yaml --dry-run
```

Build the dataset (add `--link` to try hard links for unchanged images):

```powershell
python scripts/make_dataset.py --config config/trainconf.yaml
```

The printed deterministic build ID identifies the folder under `final_dataset/`. It contains split-organized YOLO images/labels, `data.yaml`, `dataset_manifest.json`, a frozen taxonomy and `dataset_summary.json`. Existing build folders are never overwritten. The summary includes source/accepted/quarantined image counts, class and source counts, split counts, object sizes, class imbalance, mask-export issues and duplicate-leakage checks.

For a dry run, files are not exported. COCO segmentation masks that cannot be represented faithfully by a single YOLO polygon (such as disconnected components, holes, degenerate/tiny masks or excessive round-trip changes) cause the containing image to be excluded rather than silently altered.

### Reuse a benchmark split

Keep the manifest from the first build. To add training data without reshuffling the original images, set the second experiment's split section to include:

```yaml
manifest: final_dataset/<original_build_id>/dataset_manifest.json
```

The source image keys pinned in that manifest retain their split. Evaluate all models being compared against the same original benchmark ID. Different taxonomies or benchmark IDs are not directly comparable.

## 5. Inspect source annotations

```powershell
python scripts/inspect_dataset.py --dataset taco --count 20
python scripts/inspect_dataset.py --dataset taco --image nested/photo.jpg
python scripts/inspect_dataset.py --dataset taco --class-name can --count 10
```

Rendered images are saved under `inspection/<dataset>/`; the command also prints annotation counts.

## 6. Train

After building the configured dataset:

```powershell
python scripts/train.py --config config/trainconf.yaml
```

Training uses the standard Ultralytics API. It verifies the current config against the deterministic dataset manifest, evaluates validation data during training, and writes under `models/<experiment.name>/`. The model folder includes best/last checkpoints, resolved configuration, frozen taxonomy and dataset manifest, metrics, environment information and a notes template. Existing model folders are not overwritten. Resume an interrupted run with:

```powershell
python scripts/train.py --config config/trainconf.yaml --resume
```

No full training run is part of the test suite.

## 7. Predict on your own images

Put JPG, PNG, BMP, TIFF or WebP images in `predictinput/` and run:

```powershell
python scripts/predict.py --model taco_3classes_001
```

CPU inference is the default. Override with `--device 0` for a CUDA device; optional thresholds are `--conf 0.25 --iou 0.7`. Outputs go to `predictoutput/<model>/`, one folder per input image, with the original, colored mask image, overlay, labeled prediction, JSON and individual binary instance masks.

## 8. Evaluate

Evaluate the saved checkpoint on the named frozen build's **test** split:

```powershell
python scripts/evaluate.py --model taco_3classes_001 --dataset <dataset_build_id>
```

Optional settings: `--conf`, `--iou`, and `--imgsz`. Results include mask and box mAP50/mAP50–95, per-class precision/recall/AP, settings, benchmark identity and Ultralytics validation plots. A model and benchmark must have the same ordered class taxonomy. Re-evaluating to an already-used output location fails instead of overwriting results.

## 9. Compare

First evaluate each model against the **same** benchmark ID, then run:

```powershell
python scripts/compare.py --models taco_3classes_001 taco_bepli_3classes_001
```

The command writes `comparison/comparison.md` and `.csv`, including overall and per-class mask/box metrics, architecture, resolution and training data/duration. It marks results as not directly comparable when the taxonomy or test benchmark differs.

## Project layout

- `config/`: default taxonomy, example taxonomies and experiment YAML.
- `datasets/`: user-managed, ignored source datasets; `_incoming/` is for conversion inputs.
- `src/castus_vision/`: reusable taxonomy/configuration, COCO validation, import, mask export, duplicate grouping, split, training, inference and report logic.
- `scripts/`: the user-facing convert, inspect, build, train, predict, evaluate, compare and setup commands.
- `final_dataset/`: immutable-by-ID generated dataset builds.
- `models/`: checkpoints and provenance for each experiment.
- `tests/`: synthetic tests; they need no GPU or real data.
- `runs/` and the existing checkpoint remain historical artifacts and are not rewritten by these workflows.

See `docs/ARCHITECTURE.md` for the data flow and `docs/MAPPING_POLICY.md` for mapping and quarantine behavior. Check dataset licenses and attribution terms before redistribution.
