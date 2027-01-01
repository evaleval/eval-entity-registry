"""Resolve the names the ForecastBench adapter writes into EEE logs."""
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
        ("benchmark", "forecastbench", "forecastbench"),
        ("benchmark", "forecastbench.tournament.overall", "forecastbench-tournament"),
        ("benchmark", "forecastbench.tournament.dataset", "forecastbench-tournament-dataset"),
        ("benchmark", "forecastbench.tournament.market", "forecastbench-tournament-market"),
        ("benchmark", "forecastbench.baseline.overall", "forecastbench-baseline"),
        ("benchmark", "forecastbench.baseline.dataset", "forecastbench-baseline-dataset"),
        ("benchmark", "forecastbench.baseline.market", "forecastbench-baseline-market"),
        ("metric", "forecastbench.brier_index", "brier-index"),
        ("metric", "Brier Index", "brier-index"),
    ],
)
def test_forecastbench_names(resolver, kind, raw, expected):
    assert resolver.resolve(raw, kind, check_hf=False).canonical_id == expected


def test_brier_index_is_not_read_as_a_brier_score():
    """The two run in opposite directions, so a mix-up inverts the ranking."""
    assert extract_metric("Brier Index on all questions") == "Brier Index"
    assert extract_metric("Brier score") == "Brier Score"
