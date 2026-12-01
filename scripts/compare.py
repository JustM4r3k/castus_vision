"""Compare saved model evaluations, marking incompatible tasks explicitly."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from castus_vision.experiments import compare_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "comparison")
    args = parser.parse_args()
    if any(name in {".", ".."} or Path(name).name != name for name in args.models):
        parser.error("Model names must be directory names")
    paths = [ROOT / "models" / name for name in args.models]
    markdown, csv = compare_models(paths, args.output.resolve())
    print(f"Markdown report: {markdown}\nCSV summary: {csv}")


if __name__ == "__main__":
    main()
