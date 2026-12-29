"""Check the MemoryAgentBench names emitted by the Table 3 adapter."""

from pathlib import Path

import pandas as pd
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


@pytest.mark.parametrize("raw", ["memoryagentbench", "MemoryAgentBench", "ai-hyz/MemoryAgentBench"])
def test_parent(resolver, raw):
    assert resolver.resolve(raw, entity_type="benchmark").canonical_id == "memoryagentbench"


@pytest.mark.parametrize("suffix", ["SH", "MH"])
def test_factconsolidation_slices(resolver, suffix):
    canonical = f"memoryagentbench-factcon-{suffix.lower()}"
    for raw in (canonical, f"FactConsolidation-{suffix}"):
        assert resolver.resolve(raw, entity_type="benchmark").canonical_id == canonical

    benchmarks = pd.read_parquet(_FIXTURES / "canonical_benchmarks.parquet")
    row = benchmarks.set_index("id").loc[canonical]
    assert row["parent_benchmark_id"] == "memoryagentbench"
    assert row["dataset_repo"] == "ai-hyz/MemoryAgentBench"
    assert row["preferred_metric_id"] == "accuracy"


@pytest.mark.parametrize("prefix", ["FC", "FactCon"])
@pytest.mark.parametrize("suffix", ["SH", "MH"])
def test_abbreviations_are_source_specific(resolver, prefix, suffix):
    raw = f"{prefix}-{suffix}"
    scoped = resolver.resolve(raw, entity_type="benchmark", source_config="memoryagentbench")
    assert scoped.canonical_id == f"memoryagentbench-factcon-{suffix.lower()}"
    assert resolver.resolve(raw, entity_type="benchmark").canonical_id is None
    assert (
        resolver.resolve(raw, entity_type="benchmark", source_config="other").canonical_id is None
    )


@pytest.mark.parametrize(
    "raw",
    [
        "memoryagentbench",
        "MemoryAgentBench",
        "HUST-AI-HYZ/MemoryAgentBench",
        "memoryagentbench unknown",
    ],
)
def test_harness(resolver, raw):
    assert resolver.resolve(raw, entity_type="harness").canonical_id == "memoryagentbench"
