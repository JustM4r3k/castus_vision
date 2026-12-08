# CASTUS Vision

CASTUS Vision is a small framework for reproducible litter instance-segmentation
experiments. It converts source annotations into a versioned Ultralytics YOLO
segmentation dataset, trains a model, and keeps the model's configuration and
dataset provenance with its results.

The normal data flow is:

```text
source images + annotations
        |
        v
datasets/<dataset-name>/ + mapping.yaml
        |
        v
config/taxonomy.yaml + config/experiments/<experiment>.yaml
        |
        v
scripts/make_dataset.py
        |
        v
final_dataset/<build-id>/
        |
        v
scripts/train.py
        |
        v
models/<experiment-name>/
        |
        +--> predict.py
        +--> evaluate.py
        +--> compare.py
```

This project uses COCO instance annotations as its import format and Ultralytics
for segmentation training, inference, and evaluation. It does not implement
depth estimation, robot control, custom losses, or source-weighted sampling.

## Repository map

```text
castus_vision/
|-- config/                 Taxonomies and experiment YAML files
|-- datasets/               User-managed source datasets (ignored by Git)
|   |-- _incoming/          Temporary place for unconverted source data
|   `-- <dataset-name>/     Converted COCO source dataset and mapping
|-- docs/                   Architecture, mapping policy, and short quickstart
|-- final_dataset/          Generated, immutable-by-ID YOLO dataset builds
|-- models/                 Trained model checkpoints and provenance
|-- predictinput/           Images to run through a trained model
|-- predictoutput/          Generated predictions (created when needed)
|-- inspection/             Rendered source-annotation previews
|-- comparison/             Model-comparison reports
|-- runs/                   Historical experiment artifacts, not new outputs
|-- scripts/                User-facing command-line tools
|-- src/castus_vision/      Reusable Python package
|-- src/castus_vision.egg-info/ Package-install metadata (generated)
|-- tests/                  Synthetic automated tests
|-- yolo26s-seg.pt          Example pretrained segmentation checkpoint
|-- runs.zip                Archive of historical run artifacts
|-- pyproject.toml          Package metadata and optional dependencies
`-- requirements.txt        Flat dependency list for this project
```

Generated datasets, trained models, prediction output, source datasets, and
historical `runs/` data are ignored by Git. Keep your original images and
annotations backed up elsewhere; generated build folders are not a replacement
for source data.

### Important directories

| Path | What belongs there |
|---|---|
| `config/` | The default taxonomy, alternative taxonomies, and experiment settings. |
| `config/taxonomies/` | Optional taxonomies. A file here has no effect until an experiment points to it. |
| `config/experiments/` | Named experiment configurations; use one file per experiment. |
| `datasets/_incoming/` | Unconverted input files. This folder is ignored by Git. |
| `datasets/<name>/` | Converted source images, COCO annotations, and the source-to-taxonomy mapping. |
| `final_dataset/<build-id>/` | Exported YOLO images/labels and build metadata. Treat a completed build as read-only. |
| `models/<experiment-name>/` | Checkpoints, frozen taxonomy/configuration, training metrics, and evaluation results. |
| `predictinput/` | Images to predict on; supported formats are JPG, PNG, BMP, TIFF, and WebP. |
| `predictoutput/` | Per-image prediction files created by `scripts/predict.py`. |
| `inspection/` | Visual previews made by `scripts/inspect_dataset.py`. |
| `comparison/` | Markdown and CSV reports made by `scripts/compare.py`. |
| `runs/` | Historical Ultralytics outputs. The current workflow writes new experiments to `models/`. |
| `src/castus_vision/` | Python implementation used by the command-line scripts. |
| `tests/` | Synthetic tests; they do not require a real dataset or a GPU. |

The source package is divided by responsibility:

- `configuration.py` loads and validates experiment YAML.
- `taxonomy.py` loads ordered class names and per-source mappings.
- `annotations.py` validates and normalizes segmentation geometry.
- `coco_io.py` reads COCO data, resolves image paths, and computes file hashes.
- `data/` contains source import, merging, duplicate grouping, split assignment,
  mask export, reporting, and validation.
- `experiments.py` runs training, test evaluation, and comparison and writes
  their provenance.
- `inference.py` writes prediction images, binary masks, and JSON results.

## 1. Install

Use Python 3.10 or newer. Install PyTorch before the project dependencies so you
can select the right CPU or CUDA build for your machine.

PowerShell example:

```powershell
git clone https://github.com/JustM4r3k/castus_vision.git
Set-Location castus_vision
python3.10 -m venv venv && source venv/bin/activate
python -m pip install --upgrade pip
```

For CPU-only training, install CPU-compatible PyTorch:

```powershell
python -m pip install torch torchvision
```

For an NVIDIA GPU, use the official PyTorch installation selector and choose a
wheel that matches the host driver. Do not copy a CUDA command from a different
machine. Then install the package, training support, and test support:

```powershell
python -m pip install -e ".[training,test]"
python scripts\setup.py
python -m pytest -q
```

`scripts/setup.py` reports missing modules, Python/PyTorch versions, and CUDA
availability. It does not install dependencies, download a checkpoint, or start
training. `pyproject.toml` defines the package and optional `training` and
`test` extras; `requirements.txt` is an alternative flat dependency list.

## 2. Add and convert a dataset

### Expected converted source layout

Each source dataset is placed directly under `datasets/`:

```text
datasets/taco/
|-- images/
|   `-- photo-001.jpg
|-- annotations.json
`-- mapping.yaml
```

`annotations.json` is COCO instance-segmentation data. Each COCO image
`file_name` is relative to the `images/` directory. COCO polygon and RLE masks
are accepted at import time. The mapping is specific to this source dataset.

The `datasets/_incoming/README.md` file describes the intended staging area for
unconverted inputs. Converted datasets belong at `datasets/<name>/`. The
converter copies the images into the converted source folder and refuses to
overwrite an existing dataset with the same name.

### Convert COCO

```powershell
python scripts\convert_to_coco.py --format coco `
  --annotations datasets\_incoming\taco\annotations.json `
  --images datasets\_incoming\taco\images `
  --name taco
```

### Convert LabelMe polygons

```powershell
python scripts\convert_to_coco.py --format labelme `
  --input-dir datasets\_incoming\labelme_taco `
  --name taco
```

LabelMe conversion supports true polygon shapes. Rectangles, points, lines,
embedded-only images, invalid points, and images whose dimensions disagree with
the JSON metadata fail rather than being turned into invented masks.

The converter writes `annotations.json`, `images/`, a conversion report, and a
starter `mapping.yaml`. The starter mapping sends every discovered category to
`review`, so edit it before building a training dataset.

## 3. Taxonomies and source mappings

### Taxonomy: the model's target classes

A taxonomy defines the target class names and their order. The order assigns
zero-based YOLO class IDs. For example, the active default file
`config/taxonomy.yaml` is:

```yaml
name: castus_3classes
classes:
  - plastic_bottle  # class ID 0
  - can              # class ID 1
  - other_trash      # class ID 2
```

The `name` is a human-readable identifier. `classes` may be a list (recommended)
or an explicit ID-to-name mapping. IDs must be unique and contiguous from zero;
class names must be non-empty and unique. Reordering the list changes class IDs
and therefore changes the meaning of labels and predictions.

Alternative examples are in `config/taxonomies/`:

- `castus_1class.yaml`: one class, `litter`.
- `castus_2classes.yaml`: `plastic` and `non_plastic`.

These are examples, not automatic settings. A taxonomy is used only when the
selected experiment's `taxonomy:` field points to it. The model checkpoint
provides pretrained weights; the experiment taxonomy and dataset mappings define
the classes for the new training run.

### Mapping: translate one source's labels

Each `datasets/<name>/mapping.yaml` translates source category **names** to
taxonomy class names. Source category IDs are not reused as model IDs.

```yaml
labels:
  "Clear plastic bottle": plastic_bottle
  "Drink can": can
  "Unlabeled litter": review
  "Road sign": ignore
```

Every source category in `annotations.json` must have a mapping entry. A target
must be one of the selected taxonomy's class names, `review`, or `ignore`.
Unrecognized targets and missing source categories are errors.

- A taxonomy class target keeps the annotation and assigns it to that class.
- `review` means the category has not yet been safely mapped.
- `ignore` explicitly marks the category out of scope.
- Both `review` and `ignore` quarantine the entire image containing that
  annotation. This conservative rule avoids treating a dropped object as
  background.

Changing the taxonomy requires checking and updating every selected source
mapping. Do not map categories based only on similar-sounding names; their
annotation meaning must match.

### Partially labeled datasets and completeness audits

If images may contain visible objects that are not annotated, a complete source
label mapping is not enough. Enable a manual completeness audit in that source's
mapping:

```yaml
require_complete_audit: true
labels:
  "Plastic bottle": plastic_bottle
```

Create a CSV template:

```powershell
python scripts\create_manual_audit_template.py `
  --source-json datasets\taco\annotations.json `
  --output datasets\taco\audit.csv
```

Fill in `status` as `complete`, `incomplete`, or `pending`, plus reviewer
details. A `complete` row requires `reviewer`, `reviewed_at`, and `notes`.
Only images marked complete can be used when the audit is required. An audit
does not make an image eligible if it still contains `review`/`ignore` labels or
invalid annotations.

## 4. Experiment configuration

`config/trainconf.yaml` is the default example. Named experiment files live in
`config/experiments/`, such as `taco_bepli_3classes.yaml`. A configuration
selects the taxonomy, data sources, split, checkpoint, and Ultralytics training
options in one place.

```yaml
experiment:
  name: taco_3classes_001
  purpose: Baseline instance-segmentation experiment.

taxonomy: config/taxonomy.yaml
datasets:
  - taco

split:
  train: 0.70
  val: 0.15
  test: 0.15
  seed: 42

model:
  pretrained: yolo26s-seg.pt

train:
  epochs: 100
  batch: 16
  imgsz: 640
  patience: 20
  device: auto
  workers: 4
  seed: 42
```

### What each section means

| Key | Meaning |
|---|---|
| `experiment.name` | Safe directory name for output under `models/`. Do not reuse a completed run's name unless resuming it. |
| `experiment.purpose` | Optional human-readable reason for the experiment. It is copied into the generated `notes.md`. |
| `taxonomy` | Path to the ordered taxonomy file, relative to the repository root or absolute. |
| `datasets` | One or more source dataset directory names under `datasets/`. |
| `split.train`, `split.val`, `split.test` | Non-negative proportions that must sum to 1.0. |
| `split.seed` | Integer seed used for deterministic assignment of unpinned data. |
| `split.manifest` | Optional path to an earlier `dataset_manifest.json`. Existing image assignments in it are kept when a benchmark is reused. |
| `model.pretrained` | Ultralytics segmentation checkpoint name or path used to initialize training. The repository includes `yolo26s-seg.pt`. |
| `train.*` | Ultralytics training options, such as epochs, batch size, image size, patience, device, worker count, and seed. |

The training options shown in the example mean:

| Option | Meaning |
|---|---|
| `epochs` | Maximum number of full passes over the training split. |
| `batch` | Number of images processed per batch. Larger batches need more memory. |
| `imgsz` | Training/inference image size used by Ultralytics. |
| `patience` | Early-stopping patience: stop after this many epochs without improvement. |
| `device` | `auto`, `cpu`, or a device index such as `0`. |
| `workers` | Number of data-loader worker processes. On Windows, try `0` if worker startup hangs. |
| `seed` | Seed passed to Ultralytics for repeatable training behavior. |

The configuration loader rejects dataset names that are not simple directory
names, invalid taxonomies, split ratios that do not sum to one, and empty
checkpoint names. Validation must remain enabled. Do not put
`data`, `model`, `project`, `name`, `resume`, `task`, or `mode` under `train`;
the runner manages those values itself. Other `train` values are forwarded to
Ultralytics.

`device: auto` lets Ultralytics select a device. Common explicit choices are
`cpu` or a CUDA device index such as `0`. Reduce `batch` if the GPU runs out of
memory. Windows users can set `workers: 0` if multiprocessing causes startup
problems.

The checked-in default experiment names the `taco` dataset, but user datasets
are not included in this repository. Add/convert that dataset first, or create
your own experiment YAML with your own dataset name.

## 5. Build the training dataset

First preview the import, mapping, mask checks, and split without writing a
YOLO dataset:

```powershell
python scripts\make_dataset.py --config config\trainconf.yaml --dry-run
```

Review the printed summary for class counts, excluded images, split sizes,
mask-export problems, and duplicate leakage. If it looks right, build it:

```powershell
python scripts\make_dataset.py --config config\trainconf.yaml
```

Add `--link` to request hard links for unchanged images where possible:

```powershell
python scripts\make_dataset.py --config config\trainconf.yaml --link
```

The build is written to `final_dataset/<build-id>/`. The build ID is
deterministic for the same source annotations, mappings, images, taxonomy, and
split configuration. The directory includes:

- `images/` and `labels/`: split-organized files in YOLO segmentation format.
- `data.yaml`: Ultralytics dataset configuration and class names.
- `dataset_manifest.json`: input hashes, class order, image assignments, groups,
  exclusions, and split settings.
- `taxonomy.yaml`: frozen copy of the exact class order used by the build.
- `dataset_summary.json`: counts, class balance, object-size information, and
  validation/export reports.
- `files_sha256.json`: checksums used to detect edits or incomplete output.

Existing build folders are not overwritten. The builder does not modify source
datasets. Duplicate or related images are grouped so they cannot leak across
splits. If an existing manifest pins images to splits, those assignments are
retained; new images are assigned using the current ratios and seed.

The exporter only includes images that can be used as verified supervised
examples. Images with no kept instances, unresolved/review labels, invalid
geometry, or unsupported masks are excluded and reported. COCO supports RLE and
more complex masks, while YOLO segmentation uses polygons. Masks with holes,
disconnected components, degenerate/tiny regions, or excessive round-trip
changes may therefore be excluded rather than silently distorted.

### Reuse a benchmark split

To add training data without reshuffling the original benchmark images, add the
original build manifest to the new experiment:

```yaml
split:
  train: 0.70
  val: 0.15
  test: 0.15
  seed: 42
  manifest: final_dataset/<original-build-id>/dataset_manifest.json
```

The original image keys keep their recorded assignments. New images are assigned
around them. Use the same frozen test build when comparing models; results from
different test builds or different ordered taxonomies are not directly
comparable.

## 6. Train

Train after building the dataset:

```powershell
python scripts\train.py --config config\trainconf.yaml
```

Before training, the script recomputes the expected build from the current
configuration, checks that the corresponding build exists, and verifies its
manifest and file checksums. This catches accidental edits or a mismatch between
the config and the prepared dataset.

Training output is saved under `models/<experiment.name>/`, including:

- `best.pt` and `last.pt` checkpoints.
- `weights/`: Ultralytics' own checkpoint files.
- `config.yaml`: resolved experiment settings and dataset build ID.
- `taxonomy.yaml` and `dataset_manifest.json`: frozen class order and data
  provenance.
- `dataset_summary.json`: source/build counts.
- `metrics.json`, `metrics.csv`, and `results.csv`: training metrics and
  per-epoch results.
- `environment.json`: Python, PyTorch, Ultralytics, platform, CUDA, and model
  details.
- `notes.md`: an editable experiment-notes template.

Existing model directories are not overwritten. Resume an interrupted run with
the same configuration and dataset:

```powershell
python scripts\train.py --config config\trainconf.yaml --resume
```

Resume requires the saved `weights/last.pt`, the original configuration, and the
original dataset manifest to match. A full training run is not part of the test
suite.

## 7. Scripts reference

Run scripts from the repository root. Most paths can be absolute or relative to
the current directory. Use `--help` for the argument parser's usage text.

| Script | Purpose and main options |
|---|---|
| `scripts/setup.py` | Check required Python modules and report Python, PyTorch, CUDA, and GPU information. Takes no options and does not install anything. |
| `scripts/convert_to_coco.py` | Convert LabelMe polygons or import/validate COCO into `datasets/<name>/`. COCO options: `--format coco --annotations <json> --images <dir> --name <name>`. LabelMe options: `--format labelme --input-dir <dir> --name <name>`. `--output-root` changes the default output root (`datasets/`). Refuses to overwrite a dataset. |
| `scripts/create_manual_audit_template.py` | Create a pending completeness-audit CSV. Requires `--source-json <annotations.json>` and `--output <audit.csv>`. Does not overwrite an existing CSV. |
| `scripts/inspect_dataset.py` | Render source COCO annotations and print counts. Requires `--dataset <name>`; optional `--count` (default 20), `--image <file_name>`, `--class-name <name>`, and `--output <dir>` (default `inspection/`). |
| `scripts/validate_dataset.py` | Validate an internal COCO file and optionally its images. Usage: `python scripts/validate_dataset.py <internal-coco.json>`. `--no-check-images` skips image-file checks. Exit code is 1 if validation fails. This expects the framework's internal COCO form, not a LabelMe JSON file. |
| `scripts/make_dataset.py` | Build or preview a configured dataset. Options: `--config <yaml>` (default `config/trainconf.yaml`), `--dry-run`, and `--link`. |
| `scripts/train.py` | Train the selected experiment. Options: `--config <yaml>` (default `config/trainconf.yaml`) and `--resume`. |
| `scripts/predict.py` | Predict on supported images under `predictinput/`, recursively. Requires `--model <model-directory-name>`. Optional: `--input`, `--output`, `--device` (default `cpu`), `--conf` (default `0.25`), and `--iou` (default `0.7`). |
| `scripts/evaluate.py` | Evaluate a saved model on a frozen build's test split. Requires `--model <name>` and `--dataset <build-id>`. Optional: `--conf` (default `0.001`), `--iou` (default `0.6`), and `--imgsz` (default `640`). |
| `scripts/compare.py` | Compare saved model evaluations. Requires `--models <name> [<name> ...]`; optional `--output` (default `comparison/`). Each model must already have a saved test evaluation. |
| `scripts/audit_masks.py` | Advanced diagnostic: measure how well COCO masks survive YOLO polygon export and optionally save a gallery. Requires `--output`; optional `--merged`, `--imgsz` (default `640`), and `--gallery-count` (default `12`). |
| `scripts/visualize_masks.py` | Advanced diagnostic: render a COCO-vs-YOLO mask comparison. Requires `--output` and exactly one of `--image-key` or `--gallery-count`; optional `--merged`. |
| `scripts/ZEDtrimmer_30fps.py` | Empty placeholder in the current checkout; it does not currently trim video or participate in the dataset/training workflow. |

The mask audit and visualization tools operate on an internal **merged COCO**
file with image-root and image-key metadata. They are diagnostics, not required
steps in the normal convert/build/train flow; the builder's temporary merged
file is not automatically saved for later use.

## 8. Predict

Put images in `predictinput/`, then run:

```powershell
python scripts\predict.py --model taco_3classes_001
```

The model name is the directory under `models/`, not the checkpoint filename.
Use `--input` and `--output` to override the defaults; use `--device 0` for a
CUDA GPU. `--conf` is the confidence threshold and `--iou` is the
non-maximum-suppression IoU threshold.

For each input image, output is placed under
`predictoutput/<model>/<relative-image-path>/<image-stem>/` and includes the
original image, `labeled.png`, `overlay.png`, `masks.png`, `predictions.json`,
and individual binary instance masks under `masks/`. The JSON uses pixel
coordinates in the original image size and includes class ID/name, confidence,
bounding box, and mask filename.

The script refuses to overwrite an existing output folder. Use a new output
location or remove/rename the old prediction output before rerunning.

## 9. Evaluate

Evaluate the saved checkpoint on the test split of a frozen dataset build:

```powershell
python scripts\evaluate.py --model taco_3classes_001 --dataset <dataset-build-id>
```

The model taxonomy and build taxonomy must have the same ordered class names.
Evaluation results and Ultralytics plots are written under
`models/<model>/evaluations/<dataset-build-id>/`. The report includes box and
mask mAP50/mAP50-95, per-class precision/recall/AP, settings, evaluated counts,
speed, and benchmark identity. Evaluation refuses to overwrite an existing
result for the same model/build.

## 10. Compare experiments

Evaluate each model against the same test build, then compare:

```powershell
python scripts\compare.py --models taco_3classes_001 taco_bepli_3classes_001
```

The command writes `comparison/comparison.md` and `comparison/comparison.csv`.
It reports overall/per-class metrics and training context. Scores are ranked
only when the selected evaluations share both the same test benchmark and the
same ordered taxonomy; otherwise the report marks them as not directly
comparable.

## 11. Tests and limitations

Run the automated tests with:

```powershell
python -m pytest -q
```

The tests use synthetic data and do not require a GPU or a full training run.
They cover import/mapping validation, split and duplicate handling, audit
reports, inference output, and framework behavior.

Automated validation cannot guarantee that annotators labeled every visible
object. Review source annotations visually and use completeness audits when
needed. Mask conversion also has to fit the target YOLO polygon representation;
unsupported masks are excluded and reported rather than silently changed.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the data flow,
[docs/MAPPING_POLICY.md](docs/MAPPING_POLICY.md) for mapping and quarantine
rules, and [docs/QUICKSTART.md](docs/QUICKSTART.md) for a compact command
sequence. Check dataset licenses and attribution terms before redistribution.
