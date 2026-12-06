import pytest
import yaml

from eval_entity_registry.lib.seed_io import apply_namespace_casing, hf_namespace_casing, safe_load_yaml


def test_safe_load_yaml_keeps_safe_loader_semantics():
    assert safe_load_yaml("items:\n  - id: example\n") == {
        "items": [{"id": "example"}]
    }
    with pytest.raises(yaml.constructor.ConstructorError):
        safe_load_yaml("!!python/object/apply:builtins.str [unsafe]")


def test_namespace_casing_needs_one_attested_casing():
    casing = hf_namespace_casing(["mPLUG/DocOwl2", "mPLUG/GUI-Owl-32B", "Acme/a", "acme/b", "bare-id"])
    assert casing == {"mplug": "mPLUG"}


def test_apply_namespace_casing_changes_only_casings_of_the_id():
    casing = {"mplug": "mPLUG", "kaggle": "Kaggle"}
    row = {"id": "mplug", "display_name": "mplug", "hf_org": "mplug"}
    assert apply_namespace_casing(row, casing)
    assert row == {"id": "mplug", "display_name": "mPLUG", "hf_org": "mPLUG"}
    curated = {"id": "kaggle", "display_name": "Kaggle Inc.", "hf_org": None}
    assert not apply_namespace_casing(curated, casing)
    assert curated["display_name"] == "Kaggle Inc."
    unattested = {"id": "zzz", "display_name": "zzz", "hf_org": "zzz"}
    assert not apply_namespace_casing(unattested, casing)
