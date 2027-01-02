"""What the HF generator does with the ids `scripts/refresh_eee_model_ids.py`
records. `generate_hf_oracle_seed.py --append` is run end to end in a
temporary registry: seeded, appended, seeded again."""
from __future__ import annotations

import json

import pytest
import yaml

from conftest import load_script_module
from eval_entity_registry.lib import eee_intake
from eval_entity_registry.lib.seed_io import EEE_INTAKE_FILE
from test_tier3_retirement import _resolver, _seed

ORGS = [
    {"id": "acme", "display_name": "Acme"},
    {"id": "SomeLab", "display_name": "SomeLab", "hf_org": "SomeLab", "kind": "community"},
]
CORE = {
    "skip_source_ids": ["HeldLab/Held-9B"],
    "entries": [{
        "id": "unknown/core-held", "display_name": "core-held", "org_id": None,
        "resolution_source": "inferred", "aliases": [],
    }],
}
HF_ORACLE = [{
    "id": "SomeLab/Existing-1B", "display_name": "Existing-1B", "org_id": "SomeLab",
    "resolution_source": "hf", "review_status": "reviewed",
    "metadata": json.dumps({"hf_id": "SomeLab/Existing-1B"}),
}]
ALIASES = [{"id": "SomeLab/Existing-1B", "aliases": ["NewName/Existing-1B", "served/existing-1b"]}]
RECORDED = {
    "newlab/fresh-7b": "NewLab/Fresh-7B",           # a repo the seed lacks
    "Tongyi-MAI/Z-Image": "Tongyi-MAI/Z-Image",     # two recorded repos
    "ZZ-Mirror/z-image": "ZZ-Mirror/z-image",       # of one name, cased apart
    "PRIME/Core-Held": "PRIME/Core-Held",           # an entry has taken its name since the record
    "NewName/Existing-1B": "NewName/Existing-1B",   # resolves since the record, by a curated alias
    "served/existing-1b": "Served/Existing-1B-HF",  # so does this one, whose repo id nothing carries
    "somelab/Second-2B": "somelab/Second-2B",       # an org the seed spells `SomeLab`
    "heldlab/held-9b": "heldlab/held-9b",           # core.yaml has dropped it since, in the Hub's casing
    "oldlab/existing-1b": "SomeLab/Existing-1B",    # the Hub sends it to another developer's repo, which has an entry
}


@pytest.fixture(scope="module")
def appended(tmp_path_factory):
    root = tmp_path_factory.mktemp("registry")
    models = root / "seed/models"
    (models / "sources").mkdir(parents=True)
    (models / "enrichments").mkdir()
    (root / "curation").mkdir()
    (root / "seed/orgs.yaml").write_text(yaml.safe_dump(ORGS))
    (models / "core.yaml").write_text(yaml.safe_dump(CORE))
    (models / "sources/hf_oracle.generated.yaml").write_text(yaml.safe_dump(HF_ORACLE))
    (models / "sources/models_dev.generated.yaml").write_text(yaml.safe_dump([]))
    (models / "sources/hub_stats.generated.yaml").write_text(yaml.safe_dump([]))
    (models / "enrichments/aliases.yaml").write_text(yaml.safe_dump(ALIASES))
    (root / "curation/oracle.json").write_text(json.dumps({"resolutions": {}}))
    eee_intake.append_records(root / "curation" / EEE_INTAKE_FILE, {
        raw: eee_intake.intake_record(raw, hf_id, ["a-collection"])
        for raw, hf_id in RECORDED.items()
    })

    before = root / "fixtures"
    first = _seed(root, before)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]

    g = load_script_module("generate_hf_oracle_seed", "hf_oracle_append_e2e")
    g.REGISTRY_ROOT, g.SEED, g.FIXTURES = root, root / "seed", before
    g.MODELS_DIR, g.SOURCES_DIR, g.CORE_YAML = models, models / "sources", models / "core.yaml"
    g.HF_ORACLE_YAML = models / "sources/hf_oracle.generated.yaml"
    g.MODELS_DEV_YAML = models / "sources/models_dev.generated.yaml"
    g.HUB_STATS_YAML = models / "sources/hub_stats.generated.yaml"
    g.ORGS_YAML = root / "seed/orgs.yaml"
    g.ORGS_GENERATED_YAML = root / "seed/orgs.generated.yaml"
    g.ORACLE = root / "curation/oracle.json"
    added = g.append_recorded()

    after = root / "fixtures_after"
    second = _seed(root, after)
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
    entries = yaml.safe_load(g.HF_ORACLE_YAML.read_text())
    return {
        "g": g, "added": added, "ids": [e["id"] for e in entries], "by_id": {e["id"]: e for e in entries},
        "resolver": _resolver(after), "fixtures": before, "after": after,
    }


def _where(appended, raw):
    return appended["resolver"].resolve(raw, "model").canonical_id


def test_append_mints_each_recorded_repo_the_seed_lacks(appended):
    assert appended["added"] == 5
    entry = appended["by_id"]["NewLab/Fresh-7B"]
    assert entry["resolution_source"] == "hf" and entry["display_name"] == "Fresh-7B"
    assert json.loads(entry["metadata"]) == {"hf_id": "NewLab/Fresh-7B"}
    for raw in ("newlab/fresh-7b", "NewLab/Fresh-7B", "Fresh-7B"):
        assert _where(appended, raw) == "NewLab/Fresh-7B"


def test_append_leaves_every_committed_entry_as_it_was(appended):
    assert appended["by_id"]["SomeLab/Existing-1B"] == HF_ORACLE[0]


def test_append_does_not_mint_a_repo_that_has_an_entry(appended):
    """A recorded id that does not resolve can still name a repo the seed
    carries: a redirect to another developer's repo is left unaliased."""
    assert appended["ids"].count("SomeLab/Existing-1B") == 1
    assert len(appended["ids"]) == len(set(appended["ids"])) == len(HF_ORACLE) + appended["added"]
    assert _where(appended, "oldlab/existing-1b") is None


def test_append_does_not_mint_the_repo_of_an_id_that_already_resolves(appended):
    """A curator who aliases a recorded id onto an existing model has
    decided what it is: its Hub repo is not minted beside that model."""
    assert not {"NewName/Existing-1B", "Served/Existing-1B-HF"} & set(appended["ids"])
    assert _where(appended, "NewName/Existing-1B") == "SomeLab/Existing-1B"
    assert _where(appended, "served/existing-1b") == "SomeLab/Existing-1B"


def test_append_uses_the_org_spelling_the_seed_already_has(appended):
    assert appended["by_id"]["somelab/Second-2B"]["org_id"] == "SomeLab"


def test_append_does_not_mint_a_repo_core_yaml_drops(appended):
    assert not {i for i in appended["by_id"] if i.lower() == "heldlab/held-9b"}
    assert _where(appended, "heldlab/held-9b") is None


def test_second_recorded_repo_of_a_name_does_not_take_the_bare_name(appended):
    first, second = appended["by_id"]["Tongyi-MAI/Z-Image"], appended["by_id"]["ZZ-Mirror/z-image"]
    assert first["display_name"] == "Z-Image"
    assert second["display_name"] == "ZZ-Mirror/z-image"
    assert _where(appended, "Tongyi-MAI/Z-Image") == "Tongyi-MAI/Z-Image"
    assert _where(appended, "ZZ-Mirror/z-image") == "ZZ-Mirror/z-image"


def _moved(appended):
    import pandas as pd

    names = eee_intake.seeded_alias_pairs(pd.read_parquet(appended["fixtures"] / "aliases.parquet"))
    now = appended["resolver"]
    return eee_intake.moved_ids(
        now,
        eee_intake.resolve_ids(_resolver(appended["fixtures"]), names),
        eee_intake.resolve_ids(now, names),
    )


def test_name_an_entry_took_after_the_record_is_reported_by_the_check(appended):
    """The intake records a repo only while nothing answers for its bare
    name. When a draft takes that name before the repo is minted, the repo is
    added beside it under its org-qualified name, the seed hands the draft's
    name to the confirmed repo, and the intake's check refuses the run."""
    entry = appended["by_id"]["PRIME/Core-Held"]
    assert entry["display_name"] == "PRIME/Core-Held"
    assert "unknown/core-held" not in (entry.get("aliases") or [])
    assert _where(appended, "unknown/core-held") == "unknown/core-held"
    assert _moved(appended) == [("core-held", None, "unknown/core-held", "PRIME/Core-Held")]


def test_append_with_nothing_pending_rewrites_nothing(appended):
    """Run against tables seeded from its own output, the append has nothing
    to add and leaves the file byte for byte."""
    g = appended["g"]
    before = g.HF_ORACLE_YAML.read_bytes()
    g.FIXTURES = appended["after"]
    try:
        assert g.append_recorded() == 0
    finally:
        g.FIXTURES = appended["fixtures"]
    assert g.HF_ORACLE_YAML.read_bytes() == before

