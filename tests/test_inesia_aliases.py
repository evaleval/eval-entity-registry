"""INESIA's datastore submission (HLE, GPQA-Diamond and IFEval, run with
Inspect AI through OpenRouter) names these entities; each must reach its
canonical id. Before the `inesia` org record, the evaluator name and the
institute's official French and English names were all `no_match`; every
other string here already resolved and is pinned so it keeps doing so.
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


@pytest.mark.parametrize(
    "raw",
    [
        "INESIA",
        "Institut national pour l'évaluation et la sécurité de l'intelligence artificielle",
        "National Institute for the Evaluation and Security of Artificial Intelligence",
        "French National Institute for the Evaluation and Security of Artificial Intelligence",
    ],
)
def test_evaluator_resolves(resolver, raw):
    result = resolver.resolve(raw, "org", None)
    assert result.canonical_id == "inesia"
    assert result.strategy == "exact"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("anthropic/claude-opus-4.6", "anthropic/claude-opus-4.6"),
        ("moonshotai/kimi-k3", "moonshotai/Kimi-K3"),
        ("openai/gpt-5.4", "openai/gpt-5.4"),
        # HLE judges
        ("z-ai/glm-5.3-flash", "zai-org/GLM-5.3-Flash"),
        ("google/gemini-3.7-flash", "google/gemini-3.7-flash"),
    ],
)
def test_model_resolves(resolver, raw, expected):
    assert resolver.resolve(raw, "model", None).canonical_id == expected


@pytest.mark.parametrize(
    "raw,config,expected",
    [
        ("hle", "hle", "hle"),
        ("gpqa_diamond", "gpqa_diamond", "gpqa-diamond"),
        ("ifeval", "IFEval", "ifeval"),
    ],
)
def test_benchmark_resolves(resolver, raw, config, expected):
    assert resolver.resolve(raw, "benchmark", config).canonical_id == expected


@pytest.mark.parametrize(
    "metric_id,config,expected",
    [
        ("inspect_ai.inspect_evals/accuracy", "hle", "accuracy"),
        ("inspect_ai.prompt_strict_acc", "IFEval", "prompt-level-strict-accuracy"),
        ("inspect_ai.prompt_loose_acc", "IFEval", "prompt-level-loose-accuracy"),
        ("inspect_ai.inst_strict_acc", "IFEval", "inst-level-strict-accuracy"),
        ("inspect_ai.inst_loose_acc", "IFEval", "inst-level-loose-accuracy"),
        ("inspect_ai.final_acc", "IFEval", "final-acc"),
    ],
)
def test_namespaced_metric_id_resolves(resolver, metric_id, config, expected):
    assert resolver.resolve_structured_metric_id(metric_id, config) == expected


def test_gpqa_accuracy_resolves(resolver):
    # GPQA's metric_id is the bare `accuracy`, which the namespaced pre-step
    # declines; it resolves by name.
    assert resolver.resolve("accuracy", "metric", "gpqa_diamond").canonical_id == "accuracy"


@pytest.mark.parametrize(
    "resolve",
    [
        lambda r: r.resolve_structured_metric_id("inspect_ai.inspect_evals/cerr", "hle"),
        lambda r: r.resolve("cerr", "metric", "hle").canonical_id,
    ],
    ids=["metric_id", "segment"],
)
def test_hle_cerr_resolves_to_its_own_metric(resolver, resolve):
    # Was no_match: the pipeline guessed `score` and a hotfix re-keyed it to
    # the leaderboard's calibration-error, which bins differently.
    assert resolve(resolver) == "all-bins-calibration-error"


def test_hle_leaderboard_calibration_error_unchanged(resolver):
    assert resolver.resolve_structured_metric_id("hle.calibration_error", "hle") == "calibration-error"


@pytest.mark.parametrize("config", [None, "IFEval", "gpqa_diamond"])
def test_cerr_stays_in_hle(resolver, config):
    assert resolver.resolve("cerr", "metric", config).canonical_id is None
