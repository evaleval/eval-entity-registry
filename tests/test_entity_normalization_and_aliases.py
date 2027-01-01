"""Tests for newly added official-lab org aliases, misattribution corrections
(Palmyra -> Writer, DeepSeek-R1-Distill-Llama -> DeepSeek), model scaffold &
variant fuzzy stripping, bogus hyphen-split org recovery, and benchmark
normalization / Vals.ai scoped suite aliases. Skips without built fixtures."""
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
        ("meta-llama/DeepSeek-R1-Distill-Llama-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
        ("meta/DeepSeek-R1-Distill-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        ("meta-llama/DeepSeek-R1-Distill-Llama-8B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
    ],
)
def test_misattributed_models_resolve_to_true_developer(resolver, raw_model, expected):
    assert resolver.resolve(raw_model, "model").canonical_id == expected


@pytest.mark.parametrize(
    "raw_model,expected",
    [
        ("google/palmyra-x-004", "writer/palmyra-x-004"),
        ("google/palmyra-x-v2", "writer/palmyra-x-v2"),
        ("google/palmyra-x-v3", "writer/palmyra-x-v3"),
        ("google-deepmind/gemini-1.5-flash-001", "google/gemini-1.5-flash-001"),
        ("google-deepmind/gemini-1.5-pro-002", "google/gemini-1.5-pro-002"),
        ("openai/gpt4_0314", "openai/gpt-4-0314"),
        ("openai/gpt4_0613", "openai/gpt-4-0613"),
        ("zhipu-ai/glm-4.5-air-fp8", "zai-org/GLM-4.5-Air-FP8"),
        ("amazon/nova-2-0-lite-reasoning", "aws/nova-2-0-lite-reasoning"),
        ("deep-cogito/cogito-v2-1-reasoning", "deepcogito/cogito-v2-1-reasoning"),
        ("togethercomputer/redpajama-incite-base-7b", "togethercomputer/RedPajama-INCITE-Base-7B-v0.1"),
        ("togethercomputer/redpajama-incite-instruct-7b", "togethercomputer/RedPajama-INCITE-Instruct-7B-v0.1"),
        ("google-deepmind/gemini-3-flash-preview", "google/gemini-3-flash-preview"),
        ("google-deepmind/gemini-2.0-flash-001", "google/gemini-2-0-flash-001"),
        ("google-deepmind/gemini-exp-1206", "google/gemini-exp-1206"),
        ("bytedance/seed1.6-thinking", "bytedance/doubao-seed-1.6-thinking"),
    ],
)
def test_raws_reach_their_most_specific_leaf(resolver, raw_model, expected):
    # A dated version, mode or first-party quantized build resolves to its own
    # leaf, never to the base, whatever rewrite found it.
    assert resolver.resolve(raw_model, "model").canonical_id == expected


@pytest.mark.parametrize("raw_model", ["google/palmyra-x5-v1-bedrock", "palmyra-x5-v1-bedrock"])
def test_bedrock_run_reports_its_platform(resolver, raw_model):
    res = resolver.resolve(raw_model, "model")
    assert (res.canonical_id, res.inference_platform) == ("writer/palmyra-x5", "amazon-bedrock")


def test_mode_leaf_sits_in_its_base_group(resolver):
    res = resolver.resolve("zai/glm-4-7-flash-non-reasoning", "model")
    assert (res.canonical_id, res.model_group_id) == (
        "zai/glm-4-7-flash-non-reasoning",
        "zai-org/GLM-4.7-Flash",
    )


def test_grounded_run_stays_unresolved(resolver):
    # Search grounding has no entity and no result field.
    assert resolver.resolve("google/gemini-2_5-pro-grounding", "model").canonical_id is None


@pytest.mark.parametrize(
    "variant_raw,base_raw",
    [
        ("moonshotai/kimi-k2.5-agent-swarm", "moonshotai/kimi-k2.5"),
        ("moonshotai/kimi-k2.5-w-ctx-manage", "moonshotai/kimi-k2.5"),
        ("zai/glm-4.7-with-sam", "zai/glm-4.7"),
        ("openai/gpt-5.2-w-python", "openai/gpt-5.2"),
        ("openai/gpt-5-high-provider-adapter", "openai/gpt-5"),
        ("openai/gpt-5-none-provider-adapter", "openai/gpt-5"),
        ("anthropic/claude-opus-4-5-claude-code", "anthropic/claude-opus-4-5"),
        ("anthropic/claude-sonnet-4-5-atria-evaluation", "anthropic/claude-sonnet-4-5"),
        ("deepseek-v3.2-w/deepseek-v3.2-w-context-management", "deepseek-ai/DeepSeek-V3.2"),
        ("glm-5.1-w/glm-5.1-w-context-manage", "zai-org/GLM-5.1"),
        ("anthropic/claude-sonnet-4-5-search", "anthropic/claude-sonnet-4.5"),
        ("openai/gpt-5_1-search", "openai/gpt-5.1"),
        ("openai/gpt-5-search", "openai/gpt-5"),
        ("anthropic/claude-opus-4-7-default", "anthropic/claude-opus-4.7"),
        ("deepseek-ai/DeepSeek-R1-0528-hide-reasoning", "deepseek-ai/DeepSeek-R1-0528"),
        ("openai/gpt-4o:online", "openai/gpt-4o"),
        ("Storm-7B-best-of-64", "Storm-7B"),
    ],
)
def test_run_condition_variants_do_not_fold_into_base(resolver, variant_raw, base_raw):
    # Scaffolds, provider adapters, search, prompting and sampling are run
    # conditions the result has no field for, so a string strip would pool
    # them with the base model's runs.
    base_res = resolver.resolve(base_raw, "model")
    assert base_res.canonical_id is not None, f"base {base_raw} did not resolve"
    var_res = resolver.resolve(variant_raw, "model")
    assert var_res.canonical_id != base_res.canonical_id, (
        f"{variant_raw} folded into {base_res.canonical_id}"
    )


@pytest.mark.parametrize(
    "raw,source_config,canonical_id,effort,setup",
    [
        ("openai/gpt-oss-120b-w-tools", None, "openai/gpt-oss-120b", None, {"tools": "yes"}),
        ("google/gemini-3.1-pro-w-tools", None, "google/gemini-3.1-pro", None, {"tools": "yes"}),
        ("moonshotai/kimi-k2.5-w-tools", None, "moonshotai/Kimi-K2.5", None, {"tools": "yes"}),
        (
            "anthropic/claude-sonnet-4-5-with-tools-max-effort", None,
            "anthropic/claude-sonnet-4.5", "max", {"tools": "yes"},
        ),
        ("anthropic/claude-sonnet-4-5-no-tools", None, "anthropic/claude-sonnet-4.5", None, {"tools": "no"}),
        ("anthropic/claude-fable-5.2-with-tools", "paperswithcode", "anthropic/claude-fable-5.2", None, {"tools": "yes"}),
        ("anthropic/claude-fable-5.2-no-tools", "paperswithcode", "anthropic/claude-fable-5.2", None, {"tools": "no"}),
        (
            "anthropic/claude-fable-5.2-with-tools-max-effort", "paperswithcode",
            "anthropic/claude-fable-5.2", "max", {"tools": "yes"},
        ),
        (
            "anthropic/claude-fable-5.2-max-effort-with-fallbacks", "paperswithcode",
            "anthropic/claude-fable-5.2", "max", {"fallback": "yes"},
        ),
        (
            "anthropic/claude-fable-5.2-max-default-fallback", "paperswithcode",
            "anthropic/claude-fable-5.2", "max", {"fallback": "default"},
        ),
        (
            "anthropic/claude-fable-5-2-fallback", "epoch-ai-benchmarking",
            "anthropic/claude-fable-5.2", None, {"fallback": "yes"},
        ),
        ("anthropic/claude-opus-5-adaptive-reasoning-max-effort", "paperswithcode",
         "anthropic/claude-opus-5", "max", {"thinking": "adaptive"}),
        ("anthropic/claude-fable-5-adaptive-reasoning-max-effort-opus-4.8-fallback", "paperswithcode",
         "anthropic/claude-fable-5", "max", {"thinking": "adaptive", "fallback": "Opus 4.8"}),
        ("anthropic/claude-fable-5-max-opus-4.8-fallback", "paperswithcode",
         "anthropic/claude-fable-5", "max", {"fallback": "Opus 4.8"}),
        ("anthropic/claude-opus-5.5-max-effort-opus-5-refusal-fallback", "paperswithcode",
         "anthropic/claude-opus-5.5", "max", {"fallback": "Opus 5 on refusal"}),
        ("anthropic/claude-opus-5-fallback", "paperswithcode",
         "anthropic/claude-opus-5", None, {"fallback": "yes"}),
        # A developer rewrite and a host token strip nothing.
        ("qwen/qwen3.5-plus-no-tools", "paperswithcode", "alibaba/qwen3.5-plus", None, {"tools": "no"}),
        ("together/anthropic/claude-fable-5.2-with-tools", None, "anthropic/claude-fable-5.2", None, {"tools": "yes"}),
        ("anthropic/claude-fable-5.2-with-tools-bedrock", None, "anthropic/claude-fable-5.2", None, {"tools": "yes"}),
        # The bogus hyphen-split org is undone before the setup is read.
        (
            "claude-fable-5.2-w/claude-fable-5.2-w-tools", "paperswithcode",
            "anthropic/claude-fable-5.2", None, {"tools": "yes"},
        ),
        (
            "kimi-k3.1-pro-max-w/kimi-k3.1-pro-max-w-tools", "paperswithcode",
            "moonshotai/Kimi-K3.1-Pro", "max", {"tools": "yes"},
        ),
        # `-max` is part of the product name: only the setup is a condition.
        ("qwen/qwen3.8-max-no-tools", "paperswithcode", "qwen/qwen3.8-max", None, {"tools": "no"}),
    ],
)
def test_evaluation_setup_is_reported_on_the_base_model(
    resolver, raw, source_config, canonical_id, effort, setup
):
    # Tools and a fallback model are the evaluation setup, reported in
    # `run_setup` beside the effort tier.
    res = resolver.resolve(raw, "model", source_config)
    assert (res.canonical_id, res.reasoning_effort, res.run_setup) == (
        canonical_id, effort, setup
    )


def test_thinking_budget_and_setup_are_both_reported(resolver):
    res = resolver.resolve("anthropic/claude-fable-5.2-thinking-16k-with-tools", "model")
    assert (res.canonical_id, res.reasoning_tokens, res.run_setup) == (
        "anthropic/claude-fable-5.2", 16000, {"tools": "yes"}
    )


def test_tier_on_a_mode_word_with_a_setup_reaches_the_mode_leaf(resolver):
    res = resolver.resolve("Qwen/Qwen3-32B-thinking-high-with-tools", "model")
    assert (res.canonical_id, res.reasoning_effort, res.run_setup) == (
        "alibaba/qwen3-32b-thinking", "high", {"tools": "yes"}
    )


def test_host_token_beside_a_setup_is_reported_as_the_platform(resolver):
    res = resolver.resolve("together/anthropic/claude-fable-5.2-with-tools", "model")
    assert (res.inference_platform, res.run_setup) == ("togetherai", {"tools": "yes"})


@pytest.mark.parametrize(
    "raw,source_config",
    [
        # An unspecified fallback target cannot be attributed to a model.
        ("anthropic/claude-fable-5-max-experimental-router-fallback", "paperswithcode"),
        ("videotir-w/videotir-w-tool-tagpo", "paperswithcode"),
        # A provider adapter and the `none` tier are no conditions the result
        # reports.
        ("anthropic/claude-fable-5-2-high-provider-adapter", "arc-agi"),
        ("inception/mercury-3-preview-high-provider-adapter", "arc-agi"),
        ("openai/gpt-6-astra-none", "arc-agi"),
        ("openai/gpt-6-astra-none-provider-adapter", "arc-agi"),
        # A setup word is read only at the end, and the rest of the id must
        # name the model with nothing else dropped (`-bf16`, `-fp8`, `-hf`).
        ("anthropic/claude-fable-5.2-with-tools-fp8", None),
        ("anthropic/claude-fable-5.2-with-tools-hf", None),
        ("anthropic/claude-fable-5.2-with-tools-fc", None),
        ("anthropic/claude-fable-5.2-with-tools-prompt", None),
        ("anthropic/claude-fable-5.2-with-tools-non-reasoning", None),
        ("anthropic/claude-fable-5.2-with-tools-thinking-16k", None),
        ("anthropic/claude-fable-5.2-fp8-with-tools", None),
        ("together/anthropic/claude-fable-5.2-fp8-with-tools", None),
        (
            "nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools",
            "paperswithcode",
        ),
        # Repeated or conflicting conditions.
        ("anthropic/claude-fable-5.2-with-tools-no-tools", None),
        ("anthropic/claude-fable-5.2-with-tools-with-tools", None),
        ("anthropic/claude-fable-5.2-high-with-tools-low", None),
        # A tier on a mode word reaches only a registered mode leaf.
        ("anthropic/claude-fable-5.2-thinking-high-with-tools", None),
        ("anthropic/claude-fable-5.2-reasoning-low-with-tools", None),
    ],
)
def test_a_setup_that_cannot_be_reported_whole_stays_unresolved(resolver, raw, source_config):
    assert resolver.resolve(raw, "model", source_config).canonical_id is None


@pytest.mark.parametrize(
    "raw,canonical_id,effort",
    [
        # A tier on a mode word with no mode leaf registered stays unresolved,
        # as the mode word alone does: the tier does not say the run thought.
        ("google/gemini-3.1-flash-live-preview-thinking-high", None, None),
        ("google/gemini-3-flash_thinking-minimal", None, None),
        ("anthropic/claude-opus-4-7-thinking-max", None, None),
        ("anthropic/claude-opus-4-7-thinking", None, None),
        # The registered effort leaf, whichever org spelling names it.
        ("amazon/nova-2-0-pro-reasoning-low", "aws/nova-2-0-pro-reasoning-low", "low"),
        ("aws/nova-2-0-pro-reasoning-low", "aws/nova-2-0-pro-reasoning-low", "low"),
        ("amazon/nova-2-0-omni-reasoning-medium", "aws/nova-2-0-omni-reasoning-medium", "medium"),
        # Thinking off reaches the mode leaf.
        ("Qwen/Qwen3.6-35B-A3B_no_thinking", "alibaba/qwen3.6-35b-a3b-non-thinking", None),
        ("alibaba/qwen3-6-35b-a3b-non-reasoning", "alibaba/qwen3.6-35b-a3b-non-thinking", None),
        ("alibaba/qwen3-235b-a22b-no-thinking", "alibaba/qwen3-235b-a22b-non-thinking", None),
        (
            "google/gemini-2_5-flash-lite-preview-09-2025-no-thinking",
            "google/gemini-2.5-flash-lite-preview-09-2025-non-thinking",
            None,
        ),
        ("xiaomi/mimo-v2-flash_non-thinking", "xiaomi/mimo-v2-flash-non-thinking", None),
        # With no mode leaf registered, thinking off stays unresolved.
        ("Qwen/Qwen3-32B-no-thinking", None, None),
    ],
)
def test_reasoning_conditions_resolve_only_where_reported(resolver, raw, canonical_id, effort):
    res = resolver.resolve(raw, "model")
    assert (res.canonical_id, res.reasoning_effort) == (canonical_id, effort)


def test_fast_product_is_not_its_base(resolver):
    assert resolver.resolve("google/veo-3-fast", "model", "arena").canonical_id == (
        "google/veo-3-0-fast-generate-001"
    )


def test_bogus_hyphen_split_org_keeps_tools_condition(resolver):
    base = resolver.resolve("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "model")
    assert base.canonical_id is not None
    bogus = "nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools"
    assert resolver.resolve(bogus, "model").canonical_id != base.canonical_id


def test_registered_mode_leaf_reached_through_org_alias_beats_suffix_strip(resolver):
    # `qwen/` reaches the registered `alibaba/` non-thinking leaf through the
    # org alias.
    res = resolver.resolve("qwen/qwen3-235b-a22b-non-thinking", "model", "paperswithcode")
    assert res.canonical_id == "alibaba/qwen3-235b-a22b-non-thinking"
    res = resolver.resolve("Qwen/Qwen3-32B-thinking-high", "model")
    assert res.canonical_id == "alibaba/qwen3-32b-thinking"
    assert res.reasoning_effort == "high"


@pytest.mark.parametrize("raw_model", ["openai/gpt-image-2_medium", "openai/gpt-image-2-medium"])
def test_tier_strip_on_non_text_model_does_not_match(resolver, raw_model):
    # The resolver reads no effort on a model that produces no text, so the
    # stripped `medium` tier could not be reported: the match would pool it.
    assert resolver.resolve("openai/gpt-image-2", "model").canonical_id is not None
    assert resolver.resolve(raw_model, "model", "arena").canonical_id is None


def test_effort_tier_stays_a_condition_on_the_base_model(resolver):
    # DeepSeek V4 is registered as base + effort; the `deepseek/...-max` ids are
    # tier-3 drafts minted from another source's spelling. Rewriting the org
    # must not move a stated effort into the model id.
    for raw, base in [
        ("deepseek-ai/deepseek-v4-pro-max", "deepseek-ai/DeepSeek-V4-Pro"),
        ("deepseek-ai/deepseek-v4-flash-max", "deepseek-ai/DeepSeek-V4-Flash"),
    ]:
        res = resolver.resolve(raw, "model", "paperswithcode")
        assert (res.canonical_id, res.reasoning_effort) == (base, "max")


def test_placeholder_org_does_not_outrank_known_developer(resolver):
    # Dropping `unknown/` reaches the real developer's model; keeping the
    # placeholder must not win the tie (it would land on an inferred twin).
    res = resolver.resolve("unknown/seed-2.0-lite", "model")
    assert res.canonical_id == "bytedance-seed/seed-2.0-lite"
    # A real developer prefix still wins its tie.
    assert resolver.resolve("ai2/molmo-2-8b", "model").canonical_id == "ai2/molmo2-8b"


@pytest.mark.parametrize(
    "raw_model,expected,effort,tokens",
    [
        ("meta/muse_spark_1_3_max", "meta/muse-spark-1.3", "max", None),
        ("openai/gpt-5_thinking_16k", "openai/gpt-5", None, 16000),
    ],
)
def test_underscore_condition_is_reported(resolver, raw_model, expected, effort, tokens):
    # `_strip_suffix` accepts `_` separators, so the condition reader must too.
    res = resolver.resolve(raw_model, "model")
    assert res.canonical_id == expected
    assert res.reasoning_effort == effort
    assert res.reasoning_tokens == tokens


def test_distinct_product_tiers_are_never_collapsed(resolver):
    gpt5 = resolver.resolve("openai/gpt-5", "model").canonical_id
    gpt5_mini = resolver.resolve("openai/gpt-5-mini", "model").canonical_id
    assert gpt5 is not None and gpt5_mini is not None and gpt5 != gpt5_mini

    qwen_max = resolver.resolve("qwen/qwen3-max", "model").canonical_id
    assert qwen_max is not None and "max" in qwen_max.lower()

    mistral_med = resolver.resolve("mistralai/mistral-medium", "model").canonical_id
    assert mistral_med is not None and "medium" in mistral_med.lower()

    # Through the fuzzy path: an effort strip keeps the `-mini` tier, and a
    # scaffold tail that ends in a tier word does not land on the larger model.
    res = resolver.resolve("openai/gpt-5-mini-high", "model")
    assert res.strategy == "fuzzy"
    assert res.canonical_id == gpt5_mini and res.reasoning_effort == "high"
    assert resolver.resolve("openai/gpt-5-mini-swe-agent", "model").canonical_id != gpt5


@pytest.mark.parametrize(
    "raw_bench,source_config,expected",
    [
        ("CritPt", None, "critpt"),
        ("CritPT", None, "critpt"),
        ("llm_stats_critpt", None, "critpt"),
        ("Claw-Eval", None, "claw-eval"),
        ("swebench-multimodal overall", "vals-ai", "swe-bench-multimodal"),
        ("OmniDocBench v1 5", None, "omnidocbench-1-5"),
        ("OmniDocBench 1 5", None, "omnidocbench-1-5"),
        ("OmniDocBench v1.5", None, "omnidocbench-1-5"),
        ("OmniDocBench 1.5", None, "omnidocbench-1-5"),
    ],
)
def test_benchmark_and_vals_ai_suite_aliases(resolver, raw_bench, source_config, expected):
    assert resolver.resolve(raw_bench, "benchmark", source_config).canonical_id == expected


@pytest.mark.parametrize("source_config", [None, "vals-ai"])
def test_vals_ai_versions_do_not_fold_onto_prior_version(resolver, source_config):
    # Vals states these versions are not comparable with the prior version.
    assert resolver.resolve("fabv2-1", "benchmark", source_config).canonical_id != "finance-agent-v2"
    assert resolver.resolve("hlab-v1", "benchmark", source_config).canonical_id != "hlab"
    assert resolver.resolve("emb-v1-1", "benchmark", source_config).canonical_id != "emb-vals"
    assert resolver.resolve("finance agent v1", "benchmark", source_config).canonical_id != "finance-agent"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("finance_agent", "finance-agent"),
        ("fabv2", "finance-agent-v2"),
        ("fabv2-1", "finance-agent-v2-1"),
        ("fabv2-1 overall", "finance-agent-v2-1"),
    ],
)
def test_finance_agent_versions_have_distinct_ids_in_one_family(resolver, raw, expected):
    result = resolver.resolve(raw, "benchmark", "vals-ai")
    assert result.canonical_id == expected
    assert result.family_key == "finance-agent"
    assert result.parent_canonical_id is None


def test_fab_v2_1_aliases_are_scoped_to_vals_ai(resolver):
    for raw in ("fabv2-1", "fabv2-1 overall"):
        assert resolver.resolve(raw, "benchmark").canonical_id is None


@pytest.mark.parametrize(
    "tail,subset", [("overall", None), ("financial_modeling", "financial modeling")]
)
def test_fab_v2_1_keeps_task_categories_as_subsets(resolver, tail, subset):
    match = resolver.resolve_structured_benchmark(f"vals_ai.fabv2-1.{tail}", "vals-ai")
    assert match is not None
    assert match.canonical_id == "finance-agent-v2-1"
    assert match.subset == subset
    assert not match.subset_is_identity


@pytest.mark.parametrize(
    "raw_org,expected",
    [
        ("Swiss AI", "swiss-ai-initiative"),
        ("Swiss AI Initiative", "swiss-ai-initiative"),
        ("QCRI", "qcri"),
        ("Qatar Computing Research Institute", "qcri"),
        ("Thinking Machines", "thinkingmachines"),
        ("Thinking Machines Lab", "thinkingmachines"),
        ("UTTER Project", "utter-project"),
        ("Ant Group", "inclusionAI"),
        ("inceptionai", "inception42"),
        ("Core42", "core42"),
        ("Inception Labs", "inception"),
        ("inception-ai", "inception"),
        ("LMArena (formerly LMSYS)", "lmarena-ai"),
        ("Institute of Foundation Models", "IFM"),
        ("Together AI", "togethercomputer"),
        ("Arcee AI", "arcee-ai"),
        ("Essential AI", "essentialai"),
        ("Fireworks AI", "fireworks"),
        ("Huawei Noah & USTC", "huawei-noah-ustc"),
        ("HUMAIN", "humain"),
        ("Zyphra", "zyphra"),
    ],
)
def test_promoted_labs_resolve_cleanly(resolver, raw_org, expected):
    assert resolver.resolve(raw_org, "org").canonical_id == expected


def test_joint_namespace_is_not_either_party(resolver):
    # `huawei-noah-ustc` is Huawei Noah's Ark Lab and USTC together; neither
    # party's own name is an alias of it.
    for raw in ("Huawei", "Huawei Noah's Ark Lab", "USTC"):
        assert resolver.resolve(raw, "org").canonical_id != "huawei-noah-ustc"


def test_model_family_is_not_a_developer(resolver):
    # EuroLLM is a model family of `utter-project`, not a developer name.
    assert resolver.resolve("EuroLLM", "org").canonical_id != "utter-project"


def test_inception_labs_and_inception_ai_remain_distinct(resolver):
    # Inception Labs (Mercury, HF `inception-ai`) and Inception42 (Jais, a G42
    # company, HF `inception42`) are different developers.
    labs = resolver.resolve("Inception Labs", "org").canonical_id
    jais = resolver.resolve("inceptionai", "org").canonical_id
    assert labs == "inception"
    assert jais == "inception42"


def test_promoted_labs_have_kind_lab_and_parent_hierarchy():
    import pandas as pd

    orgs = pd.read_parquet(_FIXTURES / "canonical_orgs.parquet").set_index("id")
    for oid, expected_display in [
        ("swiss-ai-initiative", "Swiss AI Initiative"),
        ("qcri", "QCRI"),
        ("thinkingmachines", "Thinking Machines Lab"),
        ("utter-project", "UTTER Project"),
        ("inclusionAI", "Ant Group"),
        ("inception42", "Inception42"),
        ("lmsys", "LMSYS"),
        ("IFM", "Institute of Foundation Models"),
        ("togethercomputer", "Together AI"),
        ("fireworks", "Fireworks AI"),
        ("BAAI", "BAAI"),
        ("Intel", "Intel"),
        ("princeton-nlp", "Princeton NLP"),
        ("poolside", "Poolside"),
        ("essentialai", "Essential AI"),
        ("arcee-ai", "Arcee AI"),
        ("meituan", "Meituan"),
        ("huawei-noah-ustc", "Huawei Noah & USTC"),
        ("humain", "HUMAIN"),
        ("zyphra", "Zyphra"),
    ]:
        assert oid in orgs.index, f"{oid} missing from canonical_orgs"
        assert orgs.loc[oid, "kind"] == "lab", f"{oid} kind != lab"
        assert orgs.loc[oid, "display_name"] == expected_display

    assert orgs.loc["google-deepmind", "parent_org_id"] == "google"
    assert orgs.loc["stanford-crfm", "parent_org_id"] == "stanford"
    assert orgs.loc["aixamine", "parent_org_id"] == "qcri"
    assert orgs.loc["IFM", "parent_org_id"] == "mbzuai"

    bms = pd.read_parquet(_FIXTURES / "canonical_benchmarks.parquet").set_index("id")
    assert bms.loc["omnidocbench-1-5", "display_name"] == "OmniDocBench v1.5"


@pytest.mark.parametrize(
    "raw_model,expected",
    [
        ("openai/api-gpt-4o-search", "openai/gpt-4o-search"),
        ("amazon/nova-2-0-lite-reasoning", "aws/nova-2-0-lite-reasoning"),
        ("amazon/nova-2-0-lite-reasoning-low", "aws/nova-2-0-lite-reasoning-low"),
        ("amazon/nova-2-0-lite-reasoning-medium", "aws/nova-2-0-lite-reasoning-medium"),
        # Google DeepMind subsidiary prefix -> Google canonicals
        ("google-deepmind/gemini-3.1-pro-preview", "google/gemini-3.1-pro-preview"),
        ("google-deepmind/gemma-4-31b-it", "google/gemma-4-31B-it"),
        # Letter-digit boundary splitting & org-verified bare-body fallback
        ("openai/gpt2-xl", "openai-community/gpt2-xl"),
        ("upstage/solar-pro4", "upstage/solar-pro-4"),
        ("allen-institute-for-ai/olmo-3-1-32b-instruct", "allenai/Olmo-3.1-32B-Instruct"),
        ("thinking-machines/inkling-small", "thinkingmachines/Inkling-Small"),
        ("liquid-ai/lfm2-5-vl-1-6b", "liquidai/lfm2-5-vl-1-6b"),
        ("trillion-labs/tri-21b-think-v0-5", "trillionlabs/tri-21b-think-v0-5"),
        # Misattributed developer corrections
        ("google/palmyra-x", "writer/palmyra-x"),
        ("Qwen/DeepSeek-R1-Distill-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
        ("Qwen/deepseek-r1-distill-qwen-32b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"),
        ("meta-llama/llama-3.3-nemotron-super-49b-v1.5", "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5"),
        ("google/gemma-2-9b-it-SimPO", "princeton-nlp/gemma-2-9b-it-SimPO"),
        ("tatsu-lab/alpaca-7b", "stanford/Alpaca-7B"),
        # HELM's gpt2 deployment loads openai-community/gpt2 (124M)
        ("openai/gpt2", "openai-community/gpt2"),
        # Every casing of IFM's K2-V2 id is the base checkpoint outside
        # Artificial Analysis (test_k2_v2_reading_is_scoped_to_artificial_analysis)
        ("ifm/k2-v2", "IFM/K2-V2"),
        ("Ifm/K2-V2", "IFM/K2-V2"),
        ("meta/muse-glimmer-30b", "meta-models/Muse-Glimmer-30B"),
        ("meta-models/Muse-Glimmer-30B", "meta-models/Muse-Glimmer-30B"),
        ("bfl/flux-1-dev-fp8", "black-forest-labs/FLUX.1-dev-FP8"),
        ("openai/code-davinci-002", "openai/code-davinci-002"),
    ],
)
def test_corpus_audit_model_normalizations_and_corrections(resolver, raw_model, expected):
    assert resolver.resolve(raw_model, "model").canonical_id == expected


def test_negative_guards_never_overstrip_or_cross_developers(resolver):
    # Genuine product names containing tier/mode words stay distinct
    assert resolver.resolve("openai/gpt-4o-search", "model").canonical_id == "openai/gpt-4o-search"
    assert resolver.resolve("openai/gpt-4o", "model").canonical_id == "openai/gpt-4o"
    assert resolver.resolve("qwen/qwen3-max", "model").canonical_id != resolver.resolve("qwen/qwen3", "model").canonical_id
    # Cross-developer bare-body matches are rejected
    assert resolver.resolve("other-lab/gpt-4o", "model").canonical_id != "openai/gpt-4o"
    assert resolver.resolve("other-lab/claude-sonnet-4.5", "model").canonical_id != "anthropic/claude-sonnet-4.5"
    # Google DeepMind stays its own org entity even though model prefixes fold to google
    assert resolver.resolve("Google DeepMind", "org").canonical_id == "google-deepmind"


def test_cleaned_display_names_and_voxtral_org_attribution():
    import pandas as pd

    models = pd.read_parquet(_FIXTURES / "canonical_models.parquet").set_index("id")
    # Voxtral Mini 3B models carry mistralai org_id
    assert models.loc["voxtral-mini-3b", "org_id"] == "mistralai"
    assert models.loc["voxtral-mini-3b-2507", "org_id"] == "mistralai"
    # OpenRouter vendor prefixes & pricing tags stripped from stored display_name
    assert models.loc["inclusionAI/Ling-3.2-air", "display_name"] == "Ling 3.2 Air"
    assert models.loc["baidu/ERNIE-5.5-Flash-Preview", "display_name"] == "ERNIE 5.5 Flash Preview"
    assert models.loc["kt/midm-k-3.0-pro", "display_name"] == "Mi:dm K 3.0 Pro"
    # Ollama `name:12b` slug labels are humanized as on main, not left as slugs
    assert models.loc["mistralai/mistral-large-3-675b", "display_name"] == "Mistral Large 3:675b"
    # A discount tag names its own SKU; stripping it would duplicate the base name
    assert models.loc["openai/gpt-5-6-sol-discounted", "display_name"] == "GPT-5.6 Sol (50% off)"
    assert models.loc["openai/gpt-5.6-sol", "display_name"] == "GPT-5.6 Sol"
    # Spaced versions fixed without mangling <version> <size> models
    assert models.loc["meta/muse-wonder-1-0", "display_name"] == "Muse Wonder 1.0"
    assert models.loc["mistralai/mistral-large-4-0", "display_name"] == "Mistral Large 4.0"
    assert models.loc["meta-llama/Meta-Llama-3-8B", "display_name"] == "Meta Llama 3 8B"
    assert models.loc["google/gemma-2-9b-it", "display_name"] == "Gemma 2 9B It"


def test_meta_models_org_and_open_model_params_backfill(resolver):
    import pandas as pd

    assert resolver.resolve("meta-models", "org").canonical_id == "meta"
    models = pd.read_parquet(_FIXTURES / "canonical_models.parquet").set_index("id")
    assert models.loc["meta-models/Muse-Spark-Open-816B-A42B", "org_id"] == "meta"
    assert models.loc["meta-models/Muse-Spark-Open-816B-A42B", "params_billions"] == 822.04
    assert pd.isna(models.loc["meta/muse-spark-open", "params_billions"])
    assert models.loc["meta-models/Muse-Glimmer-30B", "params_billions"] == 29.78
    assert models.loc["moonshotai/kimi-vl-a3b-instruct", "params_billions"] == 16.41
    assert models.loc["microsoft/phi-4", "params_billions"] == 14.66
    assert pd.isna(models.loc["moonshotai/kimi-k2", "params_billions"])
    assert models.loc["cohere/command-a", "params_billions"] == 111.06
    assert pd.isna(models.loc["mistralai/mixtral-8x22b", "params_billions"])
    assert models.loc["mistralai/mixtral-8x22b-instruct", "params_billions"] == 140.63


@pytest.mark.parametrize(
    ("raw", "source", "expected"),
    [
        # Artificial Analysis's two creator slugs are one source model (one
        # model and creator UUID, "K2-V2 (High)"): the Instruct model.
        ("ifm/k2-v2", "artificial-analysis-llms", "LLM360/K2-V2-Instruct"),
        ("mbzuai/k2-v2", "artificial-analysis-llms", "LLM360/K2-V2-Instruct"),
        # Elsewhere the string is the base checkpoint's repo id.
        ("ifm/k2-v2", None, "IFM/K2-V2"),
        ("ifm/k2-v2", "openeval", "IFM/K2-V2"),
        ("IFM/K2-V2", None, "IFM/K2-V2"),
        ("Ifm/K2-V2", None, "IFM/K2-V2"),
        ("mbzuai/k2-v2", None, "LLM360/K2-V2-Instruct"),
    ],
)
def test_k2_v2_ids_resolve_by_source(resolver, raw, source, expected):
    """Effort is a run attribute, never an entity."""
    res = resolver.resolve(raw, "model", source)
    assert (res.canonical_id, res.reasoning_effort) == (expected, None)
