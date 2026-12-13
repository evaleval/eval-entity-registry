"""Resolve the names used in the public Workgrade Wave 1 report and EEE logs."""
from pathlib import Path

import pytest
from eval_entity_resolver import Resolver

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)


@pytest.fixture(scope="module")
def resolver():
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.mark.parametrize(
    "kind, raw, expected",
    [
        ("benchmark", "workgrade", "workgrade"),
        ("benchmark", "Workgrade Wave 1", "workgrade"),
        ("benchmark", "Workgrade Benchmarks", "workgrade"),
        ("harness", "workgrade-harness", "workgrade-harness"),
        ("metric", "workgrade-score", "workgrade-score"),
        ("metric", "Mean of four Workgrade suite scores", "workgrade-score"),
    ],
)
def test_workgrade_names(resolver, kind, raw, expected):
    assert resolver.resolve(raw, kind, check_hf=False).canonical_id == expected
