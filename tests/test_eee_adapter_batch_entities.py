"""Verify resolution, parent edges, and non-hijack guarantees for the
AutoRLBench, ClawBench, SkillsBench, MLE-bench, and MathArena entities
introduced for every_eval_ever#398-#402. Skips without fixtures.
"""
from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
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
        # Benchmarks & emitted evaluation_name forms
        ("autorlbench", "benchmark", "autorlbench"),
        ("autorlbench.overall", "benchmark", "autorlbench"),
        ("autorlbench-issue", "benchmark", "autorlbench-issue"),
        ("autorlbench.issue", "benchmark", "autorlbench-issue"),
        ("autorlbench-solution", "benchmark", "autorlbench-solution"),
        ("autorlbench.solution", "benchmark", "autorlbench-solution"),
        ("clawbench", "benchmark", "clawbench"),
        ("clawbench-v1", "benchmark", "clawbench-v1"),
        ("clawbench-v1.pass_rate", "benchmark", "clawbench-v1"),
        ("clawbench-v2", "benchmark", "clawbench-v2"),
        ("clawbench-v2.interception_rate", "benchmark", "clawbench-v2"),
        ("clawbench-v2.reward", "benchmark", "clawbench-v2"),
        ("clawbench-v2.reward_strict", "benchmark", "clawbench-v2"),
        ("skillsbench-1-1", "benchmark", "skillsbench-1-1"),
        ("skillsbench-1.1", "benchmark", "skillsbench-1-1"),
        ("skillsbench-1-1-with-skills", "benchmark", "skillsbench-1-1-with-skills"),
        ("skillsbench-1.1.with_skills", "benchmark", "skillsbench-1-1-with-skills"),
        ("skillsbench-1-1-no-skills", "benchmark", "skillsbench-1-1-no-skills"),
        ("skillsbench-1.1.no_skills", "benchmark", "skillsbench-1-1-no-skills"),
        ("mle-bench", "benchmark", "mle-bench"),
        ("mle-bench.all", "benchmark", "mle-bench"),
        ("mle-bench-lite", "benchmark", "mle-bench-lite"),
        ("mle-bench.low", "benchmark", "mle-bench-lite"),
        ("mle-bench-medium", "benchmark", "mle-bench-medium"),
        ("mle-bench.medium", "benchmark", "mle-bench-medium"),
        ("mle-bench-high", "benchmark", "mle-bench-high"),
        ("mle-bench.high", "benchmark", "mle-bench-high"),
        # Metrics
        ("autorlbench-issue-strict-pass-rate", "metric", "autorlbench-issue-strict-pass-rate"),
        ("autorlbench.issue_strict_pass_rate", "metric", "autorlbench-issue-strict-pass-rate"),
        ("autorlbench-solution-pass-rate", "metric", "autorlbench-solution-pass-rate"),
        ("autorlbench.solution_pass_rate", "metric", "autorlbench-solution-pass-rate"),
        ("autorlbench-overall-pass-rate", "metric", "autorlbench-overall-pass-rate"),
        ("autorlbench.overall_pass_rate", "metric", "autorlbench-overall-pass-rate"),
        ("autorlbench.overall_tier_mean", "metric", "autorlbench-overall-tier-mean"),
        ("autorlbench-overall-tier-mean", "metric", "autorlbench-overall-tier-mean"),
        ("clawbench-v1-pass-rate", "metric", "clawbench-v1-pass-rate"),
        ("clawbench-v1.pass_rate", "metric", "clawbench-v1-pass-rate"),
        ("clawbench-v2-interception-rate", "metric", "clawbench-v2-interception-rate"),
        ("clawbench-v2.interception_rate", "metric", "clawbench-v2-interception-rate"),
        ("clawbench-v2-reward", "metric", "clawbench-v2-reward"),
        ("clawbench-v2.reward", "metric", "clawbench-v2-reward"),
        ("clawbench-v2-reward-strict", "metric", "clawbench-v2-reward-strict"),
        ("clawbench-v2.reward_strict", "metric", "clawbench-v2-reward-strict"),
        ("skillsbench-mean-task-reward", "metric", "skillsbench-mean-task-reward"),
        ("skillsbench.mean_task_reward", "metric", "skillsbench-mean-task-reward"),
        ("mle-bench-any-medal-percentage", "metric", "mle-bench-any-medal-percentage"),
        ("mle-bench.any_medal_percentage", "metric", "mle-bench-any-medal-percentage"),
        ("matharena-proof-score", "metric", "matharena-proof-score"),
        ("matharena.proof_score", "metric", "matharena-proof-score"),
        # Harnesses
        ("autorlbench", "harness", "autorlbench"),
        ("clawbench", "harness", "clawbench"),
        ("benchflow", "harness", "benchflow"),
        ("mle-bench", "harness", "mle-bench"),
        ("matharena", "harness", "matharena"),
    ],
)
def test_eee_adapter_batch_entities_resolve(
    resolver: Resolver, raw: str, entity_type: str, expected: str
) -> None:
    res = resolver.resolve(raw, entity_type=entity_type, check_hf=False)
    assert res.canonical_id == expected, (
        f"{raw!r} ({entity_type}) -> {res.canonical_id!r}, expected {expected!r}"
    )


def test_benchmark_parent_hierarchy() -> None:
    table = pq.read_table(
        _FIXTURES / "canonical_benchmarks.parquet",
        columns=["id", "parent_benchmark_id"],
    )
    parents = dict(
        zip(table["id"].to_pylist(), table["parent_benchmark_id"].to_pylist())
    )
    assert parents["autorlbench"] is None
    assert parents["autorlbench-issue"] == "autorlbench"
    assert parents["autorlbench-solution"] == "autorlbench"
    assert parents["clawbench"] is None
    assert parents["clawbench-v1"] == "clawbench"
    assert parents["clawbench-v2"] == "clawbench"
    assert parents["skillsbench"] is None
    assert parents["skillsbench-1-1"] == "skillsbench"
    assert parents["skillsbench-1-1-with-skills"] == "skillsbench-1-1"
    assert parents["skillsbench-1-1-no-skills"] == "skillsbench-1-1"
    assert parents["mle-bench"] is None
    assert parents["mle-bench-lite"] == "mle-bench"
    assert parents["mle-bench-medium"] == "mle-bench"
    assert parents["mle-bench-high"] == "mle-bench"


@pytest.mark.parametrize(
    "raw,entity_type,expected",
    [
        ("skillsbench", "benchmark", "skillsbench"),
        ("mle-bench-lite", "benchmark", "mle-bench-lite"),
        ("mm-clawbench", "benchmark", "mm-clawbench"),
        ("zclawbench", "benchmark", "zclawbench"),
        ("matharena", "benchmark", "matharena"),
        ("accuracy", "metric", "accuracy"),
        ("pass_rate", "metric", "success-rate"),
        ("Pass Rate", "metric", "success-rate"),
        ("mean-reward", "metric", "mean-reward"),
        ("reward", "metric", None),
        ("Reward", "metric", None),
        ("Rubric Score", "metric", None),
    ],
)
def test_lookalikes_and_generics_unchanged(
    resolver: Resolver, raw: str, entity_type: str, expected: str | None
) -> None:
    res = resolver.resolve(raw, entity_type=entity_type, check_hf=False)
    assert res.canonical_id == expected, (
        f"{raw!r} ({entity_type}) -> {res.canonical_id!r}, expected {expected!r}"
    )
