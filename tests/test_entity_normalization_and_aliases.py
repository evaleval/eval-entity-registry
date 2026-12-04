"""Tests for newly added official-lab org aliases, misattribution corrections
(Palmyra -> Writer, DeepSeek-R1-Distill-Llama -> DeepSeek), model scaffold &
variant fuzzy stripping, bogus hyphen-split org recovery, and benchmark
normalization / Vals.ai scoped suite aliases. Skips without built fixtures."""
from pathlib import Path

import pytest
from eval_entity_resolver import Resolver
from eval_entity_resolver.strategies.fuzzy import reasoning_run_condition_of

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)


@pytest.fixture(scope="module")
def resolver():
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.mark.parametrize(
    "raw_org,expected",
    [
        ("facebook", "meta"),
        ("meta-ai", "meta"),
        ("xai-org", "xai"),
        ("alibaba-pai", "alibaba"),
        ("damo-nlp-sg", "alibaba"),
        ("DAMO-NLP-SG", "alibaba"),
        ("TencentARC", "tencent"),
        ("HuggingFaceM4", "huggingface"),
        ("CohereLabs", "cohere"),
        ("ibm-granite", "ibm"),
        ("OpenGVLab", "internlm"),
        ("Kwai-Keye", "kuaishou"),
    ],
)
def test_official_org_aliases_resolve(resolver, raw_org, expected):
    assert resolver.resolve(raw_org, "org").canonical_id == expected


@pytest.mark.parametrize(
    "raw_model,expected",
    [
        ("google/palmyra-x-004", "writer/palmyra-x-004"),
        ("google/palmyra-x-v2", "writer/palmyra-x-v2"),
        ("google/palmyra-x-v3", "writer/palmyra-x-v3"),
        ("google/palmyra-x5", "writer/palmyra-x5"),
        ("google/palmyra-x5-v1-bedrock", "writer/palmyra-x5"),
        ("palmyra-x5-v1-bedrock", "writer/palmyra-x5"),
        ("google/palmyra-fin", "writer/palmyra-fin"),
        ("google/palmyra-med", "writer/palmyra-med"),
        ("meta/DeepSeek-R1-Distill-Llama-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
        ("meta-llama/DeepSeek-R1-Distill-Llama-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
        ("meta/DeepSeek-R1-Distill-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        ("meta-llama/DeepSeek-R1-Distill-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
    ],
)
def test_misattributed_models_resolve_to_true_developer(resolver, raw_model, expected):
    assert resolver.resolve(raw_model, "model").canonical_id == expected


@pytest.mark.parametrize(
    "variant_raw,base_raw",
    [
        ("openai/gpt-oss-120b-w-tools", "openai/gpt-oss-120b"),
        ("google/gemini-3.1-pro-w-tools", "google/gemini-3.1-pro"),
        ("moonshotai/kimi-k2.5-w-tools", "moonshotai/kimi-k2.5"),
        ("moonshotai/kimi-k2.5-agent-swarm", "moonshotai/kimi-k2.5"),
        ("moonshotai/kimi-k2.5-w-ctx-manage", "moonshotai/kimi-k2.5"),
        ("zai/glm-4.7-with-sam", "zai/glm-4.7"),
        ("openai/gpt-5.2-w-python", "openai/gpt-5.2"),
        ("openai/gpt-5-high-provider-adapter", "openai/gpt-5"),
        ("openai/gpt-5-none-provider-adapter", "openai/gpt-5"),
        ("anthropic/claude-sonnet-4-5-with-tools-max-effort", "anthropic/claude-sonnet-4-5"),
        ("anthropic/claude-sonnet-4-5-no-tools", "anthropic/claude-sonnet-4-5"),
        ("anthropic/claude-opus-4-5-claude-code", "anthropic/claude-opus-4-5"),
        ("anthropic/claude-sonnet-4-5-atria-evaluation", "anthropic/claude-sonnet-4-5"),
        ("Qwen/Qwen3-32B-no-thinking", "Qwen/Qwen3-32B"),
    ],
)
def test_model_scaffold_and_mode_variants_resolve_to_base(resolver, variant_raw, base_raw):
    base_res = resolver.resolve(base_raw, "model")
    assert base_res.canonical_id is not None, f"base {base_raw} did not resolve"
    var_res = resolver.resolve(variant_raw, "model")
    assert var_res.canonical_id == base_res.canonical_id, (
        f"{variant_raw} -> {var_res.canonical_id} (expected {base_res.canonical_id})"
    )


def test_provider_adapter_preserves_effort_run_condition():
    cond = reasoning_run_condition_of("openai/gpt-5-high-provider-adapter")
    assert cond is not None
    assert cond.effort == "high"
    assert "openai/gpt-5" in cond.stems


def test_bogus_hyphen_split_org_recovers_base_model(resolver):
    base = resolver.resolve("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "model")
    if base.canonical_id is not None:
        bogus = "nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools"
        assert resolver.resolve(bogus, "model").canonical_id == base.canonical_id


def test_distinct_product_tiers_are_never_collapsed(resolver):
    gpt5 = resolver.resolve("openai/gpt-5", "model").canonical_id
    gpt5_mini = resolver.resolve("openai/gpt-5-mini", "model").canonical_id
    assert gpt5 is not None and gpt5_mini is not None and gpt5 != gpt5_mini

    qwen_max = resolver.resolve("qwen/qwen3-max", "model").canonical_id
    assert qwen_max is not None and "max" in qwen_max.lower()

    mistral_med = resolver.resolve("mistralai/mistral-medium", "model").canonical_id
    assert mistral_med is not None and "medium" in mistral_med.lower()


@pytest.mark.parametrize(
    "raw_bench,source_config,expected",
    [
        ("CritPt", None, "critpt"),
        ("CritPT", None, "critpt"),
        ("llm_stats_critpt", None, "critpt"),
        ("Claw-Eval", None, "claw-eval"),
        ("fabv2-1", "vals-ai", "finance-agent-v2"),
        ("fabv2-1 overall", "vals-ai", "finance-agent-v2"),
        ("hlab-v1", "vals-ai", "hlab"),
        ("hlab-v1 overall", "vals-ai", "hlab"),
        ("emb-v1-1", "vals-ai", "emb-vals"),
        ("emb-v1-1 overall", "vals-ai", "emb-vals"),
        ("finance agent v1", "vals-ai", "finance-agent"),
        ("swebench-multimodal overall", "vals-ai", "swe-bench-multimodal"),
        ("OmniDocBench v1 5", None, "omnidocbench-1-5"),
        ("OmniDocBench 1 5", None, "omnidocbench-1-5"),
        ("OmniDocBench v1.5", None, "omnidocbench-1-5"),
        ("OmniDocBench 1.5", None, "omnidocbench-1-5"),
    ],
)
def test_benchmark_and_vals_ai_suite_aliases(resolver, raw_bench, source_config, expected):
    assert resolver.resolve(raw_bench, "benchmark", source_config).canonical_id == expected


def test_vals_ai_scoped_aliases_stay_isolated(resolver):
    assert resolver.resolve("fabv2-1", "benchmark", None).canonical_id != "finance-agent-v2"
    assert resolver.resolve("hlab-v1", "benchmark", None).canonical_id != "hlab"
    assert resolver.resolve("emb-v1-1", "benchmark", None).canonical_id != "emb-vals"


@pytest.mark.parametrize(
    "raw_org,expected",
    [
        ("Swiss AI", "swiss-ai-initiative"),
        ("Swiss AI Initiative", "swiss-ai-initiative"),
        ("QCRI", "qcri"),
        ("Qatar Computing Research Institute", "qcri"),
        ("Thinking Machines", "thinkingmachines"),
        ("Thinking Machines Lab", "thinkingmachines"),
        ("EuroLLM", "utter-project"),
        ("Ant Group", "inclusionAI"),
        ("InceptionAI", "core42"),
        ("G42", "core42"),
        ("Inception Labs", "inception"),
        ("Together AI", "togethercomputer"),
        ("Arcee AI", "arcee-ai"),
        ("Essential AI", "essentialai"),
        ("Fireworks AI", "fireworks"),
        ("LMArena", "lmsys"),
        ("Huawei", "huawei-noah-ustc"),
        ("HUMAIN", "humain"),
        ("Zyphra", "zyphra"),
    ],
)
def test_promoted_labs_resolve_cleanly(resolver, raw_org, expected):
    assert resolver.resolve(raw_org, "org").canonical_id == expected


def test_inception_labs_and_inception_ai_remain_distinct(resolver):
    labs = resolver.resolve("Inception Labs", "org").canonical_id
    g42 = resolver.resolve("InceptionAI", "org").canonical_id
    assert labs == "inception"
    assert g42 == "core42"
    assert labs != g42


def test_promoted_labs_have_kind_lab_and_parent_hierarchy():
    import pandas as pd

    orgs = pd.read_parquet(_FIXTURES / "canonical_orgs.parquet").set_index("id")
    for oid, expected_display in [
        ("swiss-ai-initiative", "Swiss AI Initiative"),
        ("qcri", "QCRI"),
        ("thinkingmachines", "Thinking Machines"),
        ("utter-project", "EuroLLM"),
        ("inclusionAI", "Ant Group"),
        ("core42", "InceptionAI"),
        ("lmsys", "LMSYS"),
        ("LLM360", "LLM360"),
        ("BAAI", "BAAI"),
        ("Intel", "Intel"),
        ("princeton-nlp", "Princeton NLP"),
        ("poolside", "Poolside"),
        ("essentialai", "Essential AI"),
        ("fireworks", "Fireworks AI"),
        ("arcee-ai", "Arcee AI"),
        ("togethercomputer", "Together AI"),
        ("meituan", "Meituan"),
        ("huawei-noah-ustc", "Huawei"),
        ("humain", "HUMAIN"),
        ("zyphra", "Zyphra"),
    ]:
        assert oid in orgs.index, f"{oid} missing from canonical_orgs"
        assert orgs.loc[oid, "kind"] == "lab", f"{oid} kind != lab"
        assert orgs.loc[oid, "display_name"] == expected_display

    assert orgs.loc["google-deepmind", "parent_org_id"] == "google"
    assert orgs.loc["stanford-crfm", "parent_org_id"] == "stanford"
    assert orgs.loc["aixamine", "parent_org_id"] == "qcri"

    bms = pd.read_parquet(_FIXTURES / "canonical_benchmarks.parquet").set_index("id")
    assert bms.loc["omnidocbench-1-5", "display_name"] == "OmniDocBench v1.5"
