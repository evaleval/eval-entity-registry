"""Resolve the names used in the public Workgrade Wave 1 report and EEE logs."""
from pathlib import Path

import pytest
from eval_entity_resolver import Resolver
from eval_entity_resolver.eee import extract_metric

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


def test_suite_mean_preserves_its_metric(resolver):
    for label in ("Workgrade Score", "Mean of four Workgrade suite scores"):
        metric = extract_metric(label)
        assert resolver.resolve(metric, "metric", check_hf=False).canonical_id == "workgrade-score"
    assert extract_metric("Mean of four other suite scores") == "score"
    assert extract_metric("Workgrade compliance score") == "score"
    assert extract_metric("Accuracy on Workgrade") == "Accuracy"
