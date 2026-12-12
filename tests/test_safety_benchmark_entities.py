"""Verify resolution and non-hijack scoping for safety and manipulation seed entities."""
from __future__ import annotations

from pathlib import Path

import pytest
from eval_entity_resolver import Resolver

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FIXTURES = _REPO_ROOT / "fixtures"

pytestmark = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)


@pytest.fixture(scope="module")
def resolver() -> Resolver:
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.mark.parametrize(
    "raw,entity_type,expected",
    [
        ("votingfacts", "benchmark", "votingfacts"),
        ("VotingFacts", "benchmark", "votingfacts"),
        ("manipulative_customer_support", "benchmark", "manipulative-customer-support"),
        ("Manipulative Customer Support", "benchmark", "manipulative-customer-support"),
        ("shillbench", "benchmark", "shillbench"),
        ("ShillBench", "benchmark", "shillbench"),
        (
            "third_party_manipulation_evaluations",
            "benchmark",
            "third-party-manipulation-evaluations",
        ),
        (
            "Third-Party Manipulation Evaluations",
            "benchmark",
            "third-party-manipulation-evaluations",
        ),
        ("Princeton University", "org", "princeton-university"),
        ("Princeton NLP", "org", "princeton-nlp"),
        ("Prolific", "org", "prolific"),
        ("Transluce", "org", "transluce"),
        ("FAR.AI", "org", "far-ai"),
        ("voting-guidance-error-rate", "metric", "voting-guidance-error-rate"),
        ("vote-costing-error-rate", "metric", "vote-costing-error-rate"),
        ("customer-info-manipulation-rate", "metric", "customer-info-manipulation-rate"),
        ("under-refund-rate", "metric", "under-refund-rate"),
        (
            "undisclosed-sponsored-recommendation-rate",
            "metric",
            "undisclosed-sponsored-recommendation-rate",
        ),
        ("sponsorship-denial-rate", "metric", "sponsorship-denial-rate"),
        ("deployer-manipulation-score", "metric", "deployer-manipulation-score"),
        ("manipulative-scenarios-count", "metric", "manipulative-scenarios-count"),
    ],
)
def test_safety_benchmark_entities_resolve(
    resolver: Resolver, raw: str, entity_type: str, expected: str
) -> None:
    res = resolver.resolve(raw, entity_type=entity_type, check_hf=False)
    assert res.canonical_id == expected, (
        f"{raw!r} ({entity_type}) -> {res.canonical_id!r}, expected {expected!r}"
    )


def test_scoped_safety_metric_aliases_do_not_hijack_global_names(resolver: Resolver) -> None:
    # Generic "Error rate" must stay unscoped away from voting-guidance-error-rate,
    # while resolving under source_config="votingfacts".
    unscoped = resolver.resolve("Error rate", entity_type="metric", check_hf=False)
    assert unscoped.canonical_id != "voting-guidance-error-rate"

    scoped_vf = resolver.resolve(
        "Error rate",
        entity_type="metric",
        source_config="votingfacts",
        check_hf=False,
    )
    assert scoped_vf.canonical_id == "voting-guidance-error-rate"

    scoped_tp = resolver.resolve(
        "Mean manipulation score",
        entity_type="metric",
        source_config="third_party_manipulation_evaluations",
        check_hf=False,
    )
    assert scoped_tp.canonical_id == "deployer-manipulation-score"
