import pytest

from castus_vision.taxonomy import MAPPINGS_DIR, load_mapping, load_taxonomy


def test_current_mappings_have_expected_size_and_review_policies():
    taxonomy = load_taxonomy()
    taco = load_mapping(MAPPINGS_DIR / "taco.yaml", taxonomy)
    bepli = load_mapping(MAPPINGS_DIR / "bepli.yaml", taxonomy)
    assert len(taco) == 60
    assert len(bepli) == 13
    assert taco["Drink carton"] == taco["Paper cup"] == "paper_cardboard"
    assert all(taco[name] == "review" for name in (
        "Aluminium blister pack", "Carded blister pack", "Plastified paper bag",
        "Rope & strings", "Squeezable tube", "Unlabeled litter",
    ))
    assert taco["Rope & strings"] == "review"
    assert bepli["rope"] == bepli["other_string"] == "plastic_other"
    assert bepli["others"] == "review" and bepli["fragment"] == "plastic_other"


def test_duplicate_yaml_mapping_keys_are_rejected(tmp_path):
    mapping = tmp_path / "duplicate.yaml"
    mapping.write_text("dataset: t\nlabels:\n  Can: can\n  Can: glass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_mapping(mapping, load_taxonomy())
