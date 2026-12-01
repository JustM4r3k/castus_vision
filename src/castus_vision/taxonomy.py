"""Fixed class taxonomy and dataset-specific label mappings."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TAXONOMY = REPO_ROOT / "config" / "taxonomy.yaml"

IGNORE = "ignore"
REVIEW = "review"


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader: _UniqueKeyLoader, node, deep: bool = False) -> dict:
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _load_yaml(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.load(file, Loader=_UniqueKeyLoader)


def load_taxonomy(path: Path | str = DEFAULT_TAXONOMY) -> dict[int, str]:
    """Return {class_id: class_name}. IDs must be contiguous from 0."""
    data = _load_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: taxonomy must be a YAML mapping")
    raw_classes = data.get("classes")
    if isinstance(raw_classes, list):
        names = [str(name) for name in raw_classes]
        classes = dict(enumerate(names))
    elif isinstance(raw_classes, dict):
        classes = {int(key): str(value) for key, value in raw_classes.items()}
    else:
        raise ValueError(f"{path}: taxonomy 'classes' must be a list or ID-to-name mapping")
    if not classes:
        raise ValueError(f"{path}: taxonomy must contain at least one class")
    if sorted(classes) != list(range(len(classes))):
        raise ValueError(f"Class IDs must be contiguous from 0, got {sorted(classes)}")
    if any(not name.strip() for name in classes.values()):
        raise ValueError("Taxonomy class names must not be empty")
    if len(set(classes.values())) != len(classes):
        raise ValueError("Duplicate class names in taxonomy")
    return classes


def load_mapping(path: Path | str, taxonomy: dict[int, str]) -> dict[str, str]:
    """Return {source_label: castus_class_name | 'ignore' | 'review'}."""
    data = _load_yaml(path)
    if not isinstance(data, dict) or not isinstance(data.get("labels"), dict):
        raise ValueError(f"{path}: mapping must contain a 'labels' mapping")
    valid = set(taxonomy.values()) | {IGNORE, REVIEW}
    mapping = {str(k): str(v) for k, v in data["labels"].items()}
    bad = {k: v for k, v in mapping.items() if v not in valid}
    if bad:
        raise ValueError(f"Mapping {path} has invalid targets: {bad}")
    return mapping


def mapping_requires_complete_audit(path: Path | str) -> bool:
    value = _load_yaml(path).get("require_complete_audit", False)
    if not isinstance(value, bool):
        raise ValueError(f"{path}: require_complete_audit must be true or false")
    return value
