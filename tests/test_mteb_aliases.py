"""MTEB's per-task main_score names and suite names resolve to their canonicals,
and the neighbouring cutoff metrics they sit beside keep resolving where they did.
Skips without fixtures."""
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


# The spellings mteb writes as main_score in embeddings-benchmark/results.
@pytest.mark.parametrize("raw,expected", [
    ("v_measure", "v-measure"),
    ("max_ap", "max-ap"),
    ("cosine_spearman", "cosine-spearman"),
    ("p-MRR", "p-mrr"),
    ("map_at_1000", "map-at-1000"),
    ("mrr_at_10", "mrr-at-10"),
    ("ndcg_at_1", "ndcg-at-1"),
    ("max_over_subqueries_map_at_1000", "max-over-subqueries-map-at-1000"),
])
def test_mteb_main_score_resolves(resolver, raw, expected):
    assert resolver.resolve(raw, "metric").canonical_id == expected


# The new cutoffs must not capture the ones that already existed.
@pytest.mark.parametrize("raw,expected", [
    ("map", "map"),
    ("map_at_10", "map-at-10"),
    ("mAP@10", "map-at-10"),
    ("mrr", "mrr"),
    ("mrr_at_20", "mrr-at-20"),
    ("ndcg_at_10", "ndcg-at-10"),
    ("ndcg_at_5", "ndcg-at-5"),
    ("AP", "map"),
])
def test_existing_cutoff_metrics_are_unchanged(resolver, raw, expected):
    assert resolver.resolve(raw, "metric").canonical_id == expected


@pytest.mark.parametrize("raw,expected", [
    ("mteb", "mteb"),
    ("Massive Text Embedding Benchmark", "mteb"),
    ("MTEB(eng, v2)", "mteb-eng-v2"),
    ("MTEB(Multilingual, v2)", "mteb-multilingual-v2"),
])
def test_mteb_suite_resolves(resolver, raw, expected):
    assert resolver.resolve(raw, "benchmark").canonical_id == expected
