# Quickstart

Follow the complete setup and experiment walkthrough in the repository [README](../README.md). The short workflow is:

```powershell
python scripts/setup.py
python scripts/make_dataset.py --config config/trainconf.yaml --dry-run
python scripts/make_dataset.py --config config/trainconf.yaml
python scripts/train.py --config config/trainconf.yaml
python scripts/predict.py --model <experiment-name>
python scripts/evaluate.py --model <experiment-name> --dataset <dataset-build-id>
python scripts/compare.py --models <experiment-name> <other-experiment>
```

Add source images, COCO annotations and a per-source mapping under `datasets/<dataset-name>/` before building. Never edit generated dataset builds or original source labels in place.
