# CASTUS Vision

CASTUS Vision trains and evaluates a seven-class YOLO instance-segmentation model for beach litter. It covers RGB data and masks only; robot control and depth processing are outside this repository.

## Happy path

From this directory, with the TACO and BePLi source folders one level above:

```powershell
python -m pytest -q
python scripts/validate_mappings.py
python scripts/prepare_dataset.py --raw-root .. --skip-download --output-root datasets/mapping_v2
python scripts/predict_image.py --weights runs/A_taco_only/weights/best.pt --image ..\TACO\data\batch_1\000006.jpg --output outputs\prediction
```

The preparation command writes a new dataset under `datasets/mapping_v2/`; it does not overwrite the historical `datasets/yolo` inputs or A–D run artifacts. Review the exclusion and mask-fidelity reports before training. See [QUICKSTART](docs/QUICKSTART.md) for verified examples, command outputs, visualization, and diagnostics.

## Data flow

Raw TACO/BePLi COCO annotations → dataset-specific mappings → internal COCO annotations → duplicate-safe frozen splits → YOLO segmentation labels → training/evaluation → image prediction.

Unverified/invalid annotations and masks that cannot be represented faithfully by one YOLO polygon exclude the **entire image** from the ordinary supervised split. This prevents a visible object from being turned into unlabeled background. By default, every BePLi image is also quarantined until a human completeness audit approves it; its plastic-only annotation file cannot establish that nonplastic objects are absent.

## Main folders and entry points

- `src/castus_vision/`: import/validation, splitting/export, training, and inference implementation.
- `scripts/prepare_dataset.py`: end-to-end local data build; `--skip-download` uses existing source files.
- `scripts/validate_mappings.py`: mapping/source-category coverage check.
- `scripts/train_yolo.py`: config-driven YOLO training and evaluation; real training should run on the GPU VM.
- `configs/`: fixed taxonomy, mapping policies, frozen historical split IDs, and A–D training configs.
- `tests/`: synthetic regression and smoke tests.
- `datasets/`, `runs/`, `outputs/`: generated data, experiment outputs, and local diagnostics; keep historical artifacts.

The seven class IDs are fixed: `0 can`, `1 plastic_bottle`, `2 glass`, `3 metal_other`, `4 paper_cardboard`, `5 plastic_other`, `6 other_trash`. See [MAPPING_POLICY](docs/MAPPING_POLICY.md) and [ARCHITECTURE](docs/ARCHITECTURE.md).
