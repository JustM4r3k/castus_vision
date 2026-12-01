import pytest

from castus_vision.taxonomy import load_mapping, load_taxonomy


def test_list_taxonomy_assigns_class_ids_by_order(tmp_path):
    taxonomy_path = tmp_path / "taxonomy.yaml"
    taxonomy_path.write_text("name: two\nclasses:\n  - plastic\n  - non_plastic\n", encoding="utf-8")
    assert load_taxonomy(taxonomy_path) == {0: "plastic", 1: "non_plastic"}


def test_mapping_rejects_missing_taxonomy_classes(tmp_path):
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text("labels:\n  Can: unknown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid targets"):
        load_mapping(mapping, load_taxonomy())


def test_duplicate_yaml_mapping_keys_are_rejected(tmp_path):
    mapping = tmp_path / "duplicate.yaml"
    mapping.write_text("labels:\n  Can: can\n  Can: other_trash\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_mapping(mapping, load_taxonomy())
