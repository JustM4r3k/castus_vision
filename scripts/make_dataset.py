"""Build a versioned Ultralytics dataset from the configured source datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castus_vision.configuration import load_experiment_config
from castus_vision.data.build import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "trainconf.yaml")
    parser.add_argument("--dry-run", action="store_true", help="validate and report without exporting")
    parser.add_argument("--link", action="store_true", help="hard-link unchanged source images when possible")
    args = parser.parse_args()
    result = build_dataset(load_experiment_config(args.config), args.dry_run, args.link)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
