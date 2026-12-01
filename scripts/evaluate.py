"""Evaluate a saved model on a frozen dataset build's held-out test split."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castus_vision.experiments import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, help="frozen dataset build ID")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.model in {".", ".."} or Path(args.model).name != args.model:
        parser.error("--model must be a model directory name")
    model_dir = ROOT / "models" / args.model
    dataset_dir = ROOT / "final_dataset" / args.dataset
    if not model_dir.is_dir() or not dataset_dir.is_dir():
        raise FileNotFoundError("Model or frozen benchmark directory does not exist")
    print(evaluate_model(model_dir, dataset_dir, args.conf, args.iou, args.imgsz))


if __name__ == "__main__":
    main()
