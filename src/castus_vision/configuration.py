"""Loading and validation for the user-facing experiment configuration."""
from __future__ import annotations

from pathlib import Path

import yaml

from castus_vision.taxonomy import load_taxonomy


def load_experiment_config(path: Path | str) -> dict:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: configuration must be a YAML mapping")
    for section in ("experiment", "split", "model", "train"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{path}: '{section}' must be a YAML mapping")
    config["_config_path"] = str(path)
    config["_root"] = str(next(
        (parent for parent in path.parents if (parent / "pyproject.toml").is_file()),
        path.parent.parent,
    ))
    validate_experiment_config(config)
    return config


def validate_experiment_config(config: dict) -> None:
    for key in ("experiment", "taxonomy", "datasets", "split", "model", "train"):
        if key not in config:
            raise ValueError(f"Configuration is missing '{key}'")
    name = config["experiment"].get("name")
    if (
        not isinstance(name, str) or not name.strip() or name in {".", ".."}
        or Path(name).name != name or any(char in name for char in '<>:"/\\|?*')
    ):
        raise ValueError("experiment.name must be a non-empty directory name")
    if not isinstance(config["datasets"], list) or not config["datasets"]:
        raise ValueError("datasets must be a non-empty list of dataset names")
    if any(
        not isinstance(name, str) or not name or name in {".", ".."}
        or Path(name).name != name or any(char in name for char in '<>:"/\\|?*')
        for name in config["datasets"]
    ):
        raise ValueError("dataset names must be simple directory names")
    if len(set(config["datasets"])) != len(config["datasets"]):
        raise ValueError("datasets contains duplicate names")
    split = config["split"]
    ratios = [split.get(key) for key in ("train", "val", "test")]
    if any(not isinstance(value, (int, float)) or value < 0 for value in ratios):
        raise ValueError("split ratios must be non-negative numbers")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("split train/val/test ratios must sum to 1")
    taxonomy_path = Path(config["taxonomy"])
    if not taxonomy_path.is_absolute():
        taxonomy_path = Path(config.get("_root", Path.cwd())) / taxonomy_path
    load_taxonomy(taxonomy_path)
    if not isinstance(config["model"].get("pretrained"), str) or not config["model"]["pretrained"]:
        raise ValueError("model.pretrained must name an Ultralytics segmentation checkpoint")
    if not isinstance(config["train"], dict):
        raise ValueError("train must be a mapping of Ultralytics training options")
    if config["train"].get("val", True) is False:
        raise ValueError("Validation must remain enabled during training")
    forbidden = {"data", "model", "project", "name", "resume", "task", "mode"}
    overlap = forbidden.intersection(config["train"])
    if overlap:
        raise ValueError(f"Do not set runner-managed train options: {sorted(overlap)}")


def resolved_path(config: dict, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(config["_root"]) / path
