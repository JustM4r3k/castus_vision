"""Train the configured Ultralytics instance-segmentation experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castus_vision.configuration import load_experiment_config
from castus_vision.data.build import build_dataset, verify_dataset_build
from castus_vision.experiments import train_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "trainconf.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    expected = build_dataset(config, dry_run=True)
    dataset_dir = ROOT / "final_dataset" / expected["build_id"]
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Prepared dataset {expected['build_id']} not found; run scripts/make_dataset.py first"
        )
    if json.loads(manifest_path.read_text(encoding="utf-8")) != expected["manifest"]:
        raise ValueError("Prepared dataset manifest does not match the selected experiment configuration")
    verify_dataset_build(dataset_dir, expected["manifest"])
    result = train_experiment(
        config, {"build_id": expected["build_id"], "output": str(dataset_dir)}, resume=args.resume
    )
    print(f"Model saved to {result}")


if __name__ == "__main__":
    main()
