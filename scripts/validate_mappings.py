"""Check mapping keys against the source COCO category names.

    python scripts/validate_mappings.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from castus_vision.taxonomy import MAPPINGS_DIR, DEFAULT_TAXONOMY, load_mapping, load_taxonomy

WORKSPACE = Path(__file__).resolve().parents[2]


def _category_names(path: Path) -> list[str]:
    coco = json.loads(path.read_text(encoding="utf-8"))
    ids = [category["id"] for category in coco["categories"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate source category IDs")
    names = [str(category["name"]) for category in coco["categories"]]
    duplicates = sorted(name for name in set(names) if names.count(name) > 1)
    if duplicates:
        raise ValueError(f"{path}: duplicate source category names: {duplicates}")
    return names


def validate_dataset_mapping(
    dataset: str, source_json: Path, mapping_path: Path, expected_count: int,
    taxonomy_path: Path = DEFAULT_TAXONOMY,
) -> dict:
    names = _category_names(source_json)
    mapping = load_mapping(mapping_path, load_taxonomy(taxonomy_path))
    missing = sorted(set(names) - set(mapping))
    unused = sorted(set(mapping) - set(names))
    if len(mapping) != expected_count or missing or unused:
        raise ValueError(
            f"{dataset}: mapping entries={len(mapping)} (expected {expected_count}), "
            f"missing={missing}, not_in_source={unused}"
        )
    return {"dataset": dataset, "source_categories": len(names), "mapping_entries": len(mapping)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--taco-json", type=Path, default=WORKSPACE / "TACO/data/annotations.json")
    parser.add_argument("--bepli-json", type=Path,
                        default=WORKSPACE / "BePLi_dataset_v2/plastic_coco/annotation/all_plastic_coco.json")
    parser.add_argument("--taco-mapping", type=Path, default=MAPPINGS_DIR / "taco.yaml")
    parser.add_argument("--bepli-mapping", type=Path, default=MAPPINGS_DIR / "bepli.yaml")
    args = parser.parse_args()
    results = [
        validate_dataset_mapping("taco", args.taco_json, args.taco_mapping, 60),
        validate_dataset_mapping("bepli", args.bepli_json, args.bepli_mapping, 13),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
