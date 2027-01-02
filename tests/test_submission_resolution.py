"""Real EEE submissions land on the registry rows they mean.

The cases live in `fixtures/submission_resolution.yaml`: benchmarks, the
composites they are shown in, and model + harness pairs, each mapped to an
existing row or to the draft row an unknown name creates. They run against the
seeded registry, so both a seed edit and a resolver change can fail them; the
strategy chain itself is covered on small in-memory stores in
`packages/eval-entity-resolver/tests`. Skips without fixtures.

The tier a match came from (exact / normalized / fuzzy) is not asserted: adding
an alias moves a case up a tier without changing its answer, and the daily
model refresh adds aliases.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from eval_entity_registry.services.resolution_service import ResolutionService
from eval_entity_registry.store import queries
from eval_entity_registry.store.hf_store import TABLE_NAMES, RegistryStore
from eval_entity_resolver import Resolver

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_CASES = yaml.safe_load(
    (Path(__file__).parent / "fixtures" / "submission_resolution.yaml").read_text(encoding="utf-8")
)

_BENCHMARK_KEYS = {
    "folder", "name", "dataset", "description", "row", "new_row", "subset", "via", "known_gap",
}
_KEYS = {
    "benchmarks": _BENCHMARK_KEYS,
    "composites": _BENCHMARK_KEYS | {"organization", "composite", "composite_family"},
    "submissions": {
        "folder", "model", "harness", "model_row", "model_new_row", "harness_row",
        "harness_new_row", "model_group", "effort", "platform", "known_gap",
    },
}

needs_fixtures = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)


def _case_id(case):
    parts = (case["folder"], case.get("organization"), case.get("name") or case.get("model"), case.get("dataset"))
    return " | ".join(part for part in parts if part)


def _params(section):
    params = []
    for case in _CASES[section]:
        marks = []
        if "known_gap" in case:
            # The full suite gates the publish after a model refresh, so a
            # model gap that upstream data closes must not fail it.
            strict = "model_row" not in case
            marks.append(pytest.mark.xfail(strict=strict, reason=case["known_gap"]))
        params.append(pytest.param(case, id=_case_id(case), marks=marks))
    return params


@pytest.fixture(scope="module")
def resolver():
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.fixture(scope="module")
def composites():
    return pd.read_parquet(_FIXTURES / "canonical_composites.parquet")


@pytest.fixture(scope="module")
def seeded_tables():
    store = RegistryStore()
    store._load_from_fixtures(_FIXTURES, TABLE_NAMES)
    return store._tables


@pytest.fixture
def service(seeded_tables):
    """A writable service over a private copy of the seeded tables."""
    store = RegistryStore()
    store._tables = {name: df.copy() for name, df in seeded_tables.items()}
    store._loaded = True
    return ResolutionService(store)


def _place_benchmark(resolver, case):
    """(canonical_id, via, subset) for one result row, in the order the evalcard
    backend asks: the row's own dataset unless the name spells out a subset,
    then the segments of a dotted name, then the plain alias chain."""
    folder = case["folder"]
    structured = resolver.resolve_structured_benchmark(case["name"], folder)
    raw = (
        structured.benchmark_raw if structured
        else resolver.fallback_benchmark_raw(case["name"], folder)
    )
    if structured is None or structured.subset is None:
        in_dataset = resolver.match_benchmark_in_dataset(
            raw, case["dataset"], folder, case.get("description")
        )
        if in_dataset is not None:
            return in_dataset.canonical_id, "dataset", None
    if structured is not None:
        return structured.canonical_id, "structured", structured.subset
    canonical_id = resolver.resolve(raw, "benchmark", folder).canonical_id
    return canonical_id, "alias" if canonical_id else None, None


def _composite_claiming(composites, folder, org_id):
    """Id of the composite that lists `folder`, or None. A member written as
    `{config, org}` claims the folder for that evaluator only."""
    claiming = [
        composite_id
        for composite_id, members in zip(composites["id"], composites["source_configs"])
        for member in json.loads(members)
        if member == folder
        or (isinstance(member, dict) and (member["config"], member["org"]) == (folder, org_id))
    ]
    assert len(claiming) <= 1, f"{folder} is claimed by {claiming}"
    return claiming[0] if claiming else None


# --- the case file itself -------------------------------------------------

@pytest.mark.parametrize("section", _KEYS)
def test_cases_are_well_formed(section):
    """A misspelt key would otherwise drop its check silently."""
    cases = _CASES[section]
    for case in cases:
        assert not case.keys() - _KEYS[section], _case_id(case)
        if section != "submissions":
            assert ("row" in case) != ("new_row" in case), _case_id(case)
            assert ("row" in case) == ("via" in case), _case_id(case)
    ids = [_case_id(case) for case in cases]
    assert len(ids) == len(set(ids))


@needs_fixtures
def test_expected_rows_exist(seeded_tables):
    """Known gaps included: the answer they wait for has to be a real row."""
    def ids(table):
        return set(seeded_tables[table]["id"])

    expected = {
        "canonical_benchmarks": {
            c["row"] for c in _CASES["benchmarks"] + _CASES["composites"] if "row" in c
        },
        "canonical_models": {
            c[k] for c in _CASES["submissions"] for k in ("model_row", "model_group") if k in c
        },
        "eval_harnesses": {
            c["harness_row"] for c in _CASES["submissions"] if "harness_row" in c
        },
    }
    assert {table: rows - ids(table) for table, rows in expected.items() if rows - ids(table)} == {}


# --- existing rows --------------------------------------------------------

@needs_fixtures
@pytest.mark.parametrize("case", _params("benchmarks"))
def test_benchmark(resolver, case):
    assert _place_benchmark(resolver, case) == (
        case.get("row"), case.get("via"), case.get("subset"),
    )


@needs_fixtures
@pytest.mark.parametrize("case", _params("composites"))
def test_composite(resolver, composites, case):
    assert _place_benchmark(resolver, case) == (
        case["row"], case["via"], case.get("subset"),
    )
    org_id = None
    if "organization" in case:
        organization = case["organization"]
        org_id = resolver.resolve(organization, "org").canonical_id or organization
    composite_id = _composite_claiming(composites, case["folder"], org_id)
    assert composite_id == case["composite"]
    if composite_id is not None:
        family = composites.set_index("id").loc[composite_id, "family_id"]
        assert (None if pd.isna(family) else family) == case.get("composite_family")


@needs_fixtures
@pytest.mark.parametrize("case", _params("submissions"))
def test_submission(resolver, case):
    model = resolver.resolve(case["model"], "model", case["folder"])
    if "model_row" in case or "model_new_row" in case:
        assert model.canonical_id == case.get("model_row")
    if "model_group" in case:
        assert model.model_group_id == case["model_group"]
    assert model.reasoning_effort == case.get("effort")
    assert model.inference_platform == case.get("platform")
    if "harness" in case:
        harness = resolver.resolve(case["harness"], "harness", case["folder"])
        assert harness.canonical_id == case.get("harness_row")


# --- new rows -------------------------------------------------------------

def _new_rows():
    """Unique (entity_type, table, raw, folder, id) for every draft expected."""
    rows = [
        ("benchmark", "canonical_benchmarks", c["name"], c["folder"], c["new_row"])
        for c in _CASES["benchmarks"] if "new_row" in c
    ]
    for case in _CASES["submissions"]:
        for entity_type, table in (("model", "canonical_models"), ("harness", "eval_harnesses")):
            if f"{entity_type}_new_row" in case:
                rows.append((
                    entity_type, table, case[entity_type], case["folder"],
                    case[f"{entity_type}_new_row"],
                ))
    return list(dict.fromkeys(rows))


@needs_fixtures
@pytest.mark.parametrize("entity_type,table,raw,folder,new_id", _new_rows())
def test_unknown_name_creates_one_draft(service, entity_type, table, raw, folder, new_id):
    if entity_type == "benchmark":
        raw = service._get_resolver().fallback_benchmark_raw(raw, folder)
    first = service.resolve(raw, entity_type, folder, source_field=None)
    assert (first["canonical_id"], first["created_new"]) == (new_id, True)

    # The next sync finds the row instead of adding a second one.
    queries.flush_pending(service.store)
    again = ResolutionService(service.store).resolve(raw, entity_type, folder, source_field=None)
    assert (again["canonical_id"], again["created_new"]) == (new_id, False)
    assert queries.get_entity(service.store, table, new_id)["review_status"] == "draft"
