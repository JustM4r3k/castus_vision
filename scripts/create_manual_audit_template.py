"""Create a pending-image CSV for a documented human completeness audit."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, required=True, help="COCO annotations to audit")
    parser.add_argument("--output", type=Path, required=True, help="new CSV path; existing files are not overwritten")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing audit file: {args.output}")
    source = json.loads(args.source_json.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["file_name", "status", "reviewer", "reviewed_at", "notes"])
        writer.writeheader()
        for image in source["images"]:
            writer.writerow({
                "file_name": image["file_name"], "status": "pending",
                "reviewer": "", "reviewed_at": "", "notes": "",
            })
    print(f"Created {len(source['images'])} pending rows at {args.output}")


if __name__ == "__main__":
    main()
