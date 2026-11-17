"""Predict on one local image (CPU by default).

    python scripts/predict_image.py --weights runs/A_taco_only/weights/best.pt --image photo.jpg --output outputs/photo
"""
from __future__ import annotations

import argparse
from pathlib import Path

from castus_vision.inference import predict_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory for annotated.png, predictions.json, and masks/")
    parser.add_argument("--device", default="cpu", help="cpu or an Ultralytics device such as 0")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    annotated, records = predict_image(args.weights, args.image, args.output, args.device, args.confidence)
    print(f"Annotated image: {annotated}")
    print(f"Prediction record: {records}")


if __name__ == "__main__":
    main()
