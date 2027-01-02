"""Developer spellings observed in EEE records (a stated developer value or a
model id namespace) resolve to the organisation they name. Skips without
built fixtures."""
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


@pytest.mark.parametrize(
    "observed,expected",
    [
        ("Google Research", "google-research"),
        ("DeepMind", "google-deepmind"),
        ("Google", "google"),
        # Vals: `ant/ling-3.0-flash-2607`, provider `Ant`.
        ("ant", "inclusionAI"),
        # `mosaicml/mpt-7b-instruct`, stated developer `MosaicML`.
        ("mosaicml", "databricks"),
        ("MosaicML", "databricks"),
        # `salesforce-sovereign-intelligence/SOV-Transcribe-1`.
        ("salesforce-sovereign-intelligence", "Salesforce"),
        # `stepfun-ai/Step-Audio-R1`.
        ("stepfun-ai", "stepfun"),
        # WeatherBench 2: `huawei/pangu-weather`, stated developer `Huawei`.
        ("huawei", "huawei"),
        ("Huawei", "huawei"),
        # `huawei-bayerlab/marigold-v2-0`.
        ("huawei-bayerlab", "huawei"),
        # `ServiceNow-AI/Apriel-1.5-15b-Thinker`.
        ("ServiceNow-AI", "servicenow"),
        # `Reson8/Rumble-2-Flash` and Vals' `reson8/resonant-1`.
        ("Reson8", "Reson8"),
        ("reson8", "Reson8"),
        # `OpenMOSS-Team/MOSS-TTS` and `openmoss-team/...moss-transcribe-diarize`.
        ("OpenMOSS-Team", "OpenMOSS-Team"),
        ("openmoss-team", "OpenMOSS-Team"),
        # Artificial Analysis creator `AI21 Labs` (slug `ai21-labs`).
        ("ai21-labs", "ai21"),
        ("AI21 Labs", "ai21"),
        # Artificial Analysis creator slug `arcee`; LiveBench organisation `Arcee`.
        ("arcee", "arcee-ai"),
        # llm-stats organisation id `lg` (LG AI Research); MMLU-Pro developer `lg-ai`.
        ("lg", "LGAI-EXAONE"),
        ("lg-ai", "LGAI-EXAONE"),
        # Arena developer and Artificial Analysis creator `KwaiKAT`.
        ("kwaikat", "kuaishou"),
        ("KwaiKAT", "kuaishou"),
        # `meituan-longcat/LongCat-Flash-Omni`; Artificial Analysis creator `LongCat`.
        ("meituan-longcat", "meituan"),
        ("longcat", "meituan"),
        ("LongCat", "meituan"),
        # llm-stats organisation id `shanghai-ai-lab` (Shanghai AI Laboratory).
        ("shanghai-ai-lab", "internlm"),
        # Artificial Analysis creator `SpaceXAI`.
        ("spacexai", "xai"),
        ("SpaceXAI", "xai"),
        # llm-stats organisation id `inceptionlabs` (Inception).
        ("inceptionlabs", "inception"),
        # Hub namespaces that only re-upload one lab's releases:
        # `openai-community/gpt2`, `mistral-community/Mistral-7B-v0.2`.
        ("openai-community", "openai"),
        ("mistral-community", "mistralai"),
    ],
)
def test_observed_developer_spelling_resolves(resolver, observed, expected):
    assert resolver.resolve(observed, "org").canonical_id == expected


@pytest.mark.parametrize(
    "raw_model,expected,expected_org",
    [
        # MMLU-Pro lists these without an organisation; the lab's own model
        # card or paper carries the same MMLU-Pro score.
        ("unknown/hunyuan-a13b", "tencent/Hunyuan-A13B-Pretrain", "tencent"),
        ("unknown/hunyuan-large", "tencent/Tencent-Hunyuan-Large", "tencent"),
        ("unknown/hunyuanturbos", "tencent/hunyuan-turbos", "tencent"),
        ("unknown/nemotron-h-56b-base", "nvidia/Nemotron-H-56B-Base-8K", "nvidia"),
        ("unknown/nemotron-h-8b-base", "nvidia/Nemotron-H-8B-Base-8K", "nvidia"),
        (
            "unknown/nemotron-3-nano-30b-a3b-base",
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
            "nvidia",
        ),
        ("unknown/seed2.0-lite", "bytedance-seed/seed-2.0-lite", "bytedance"),
        ("unknown/seed2.0-mini", "bytedance-seed/seed-2.0-mini", "bytedance"),
        ("unknown/seed2.0-pro", "bytedance/seed-2.0-pro", "bytedance"),
        # The same leaderboard entries as recorded under the lab's namespace.
        ("tencent/hunyuan-a13b", "tencent/Hunyuan-A13B-Pretrain", "tencent"),
        ("tencent/hunyuan-large", "tencent/Tencent-Hunyuan-Large", "tencent"),
        ("tencent/hunyuanturbos", "tencent/hunyuan-turbos", "tencent"),
        ("nvidia/nemotron-h-56b-base", "nvidia/Nemotron-H-56B-Base-8K", "nvidia"),
        ("nvidia/nemotron-h-8b-base", "nvidia/Nemotron-H-8B-Base-8K", "nvidia"),
        (
            "nvidia/nemotron-3-nano-30b-a3b-base",
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
            "nvidia",
        ),
        ("bytedance/seed2.0-pro", "bytedance/seed-2.0-pro", "bytedance"),
    ],
)
def test_unattributed_leaderboard_model_resolves_to_its_labs_model(
    resolver, raw_model, expected, expected_org
):
    assert resolver.resolve(raw_model, "model", "mmlu-pro").canonical_id == expected
    models = pd.read_parquet(_FIXTURES / "canonical_models.parquet").set_index("id")
    assert models.loc[expected, "org_id"] == expected_org
    assert not raw_model.startswith("unknown/") or raw_model not in models.index


def test_family_name_prefix_resolves_to_the_labs_model(resolver):
    # Inspect logs write the xAI API prefix `grok/` where the organisation goes.
    assert resolver.resolve("grok/grok-2-1212", "model", "GAIA").canonical_id == "xai/grok-2-1212"
    assert resolver.resolve("grok", "org").canonical_id != "xai"
    models = pd.read_parquet(_FIXTURES / "canonical_models.parquet").set_index("id")
    assert "grok/grok-2-1212" not in models.index


@pytest.mark.parametrize(
    "raw_model,source_config,expected",
    [
        ("ai21-labs/jamba-1-6-large", "artificial-analysis-llms", "ai21/jamba-1.6-large"),
        ("ai21-labs/jamba-1-5-large", "artificial-analysis-llms", "ai21-labs/ai21-jamba-1-5-large"),
        ("ai21labs/jamba-1.5-large", "vals-ai", "ai21-labs/ai21-jamba-1-5-large"),
        ("ai21/jamba-1.5-large", "helm_lite", "ai21-labs/ai21-jamba-1-5-large"),
        ("inceptionlabs/mercury-2", "llm-stats", "inception/mercury-2"),
        ("inception/mercury-2", "artificial-analysis-llms", "inception/mercury-2"),
        ("shanghai-ai-lab/internlm3-8b-instruct", "mmlu-pro", "internlm/internlm3-8b-instruct"),
        ("lg-ai/exaone-3.5-32b-instruct", "mmlu-pro", "LGAI-EXAONE/EXAONE-3.5-32B-Instruct"),
        ("longcat/longcat-flash-lite", "artificial-analysis-llms", "meituan-longcat/LongCat-Flash-Lite"),
        ("meituan/longcat-flash-lite", "llm-stats", "meituan-longcat/LongCat-Flash-Lite"),
        ("spacexai/grok-4", "artificial-analysis-llms", "xai/grok-4"),
        ("arcee/arcee-trinity-large-preview", "livebench", "arcee-ai/trinity-large-preview"),
    ],
)
def test_one_model_row_per_model_under_a_folded_developer_spelling(
    resolver, raw_model, source_config, expected
):
    assert resolver.resolve(raw_model, "model", source_config).canonical_id == expected
    models = pd.read_parquet(_FIXTURES / "canonical_models.parquet").set_index("id")
    assert raw_model == expected or raw_model not in models.index


@pytest.mark.parametrize(
    "raw_model,source_config,expected",
    [
        # GPT-2 XL (1.5B): the hub repo and the earlier curated id are one model.
        ("openai-community/gpt2-xl", "hfopenllm_v2", "openai-community/gpt2-xl"),
        ("openai/gpt2-xl", "epoch-ai-benchmarking", "openai-community/gpt2-xl"),
        ("openai/gpt-2-xl", None, "openai-community/gpt2-xl"),
        # Papers with Code's "GPT-2" records state 1,542M parameters.
        ("openai/gpt-2", "paperswithcode", "openai-community/gpt2-xl"),
        # GPT-2 (124M): the hub repo and the earlier curated id are one model.
        ("openai-community/gpt2", "aixamine_hallucination", "openai-community/gpt2"),
        ("openai/gpt2", "mmlu-winogrande-afr", "openai-community/gpt2"),
        ("openai/gpt-2", None, "openai-community/gpt2"),
        ("gpt2", None, "openai-community/gpt2"),
        ("google research/T5-11B", None, "google/T5-11B"),
        # Mixtral 8x22B v0.1: the community repo and Mistral AI's repo are one model.
        ("mistral-community/Mixtral-8x22B-v0.1", "hfopenllm_v2", "mistralai/Mixtral-8x22B-v0.1"),
        ("mistralai/Mixtral-8x22B-v0.1", "epoch-ai-benchmarking", "mistralai/Mixtral-8x22B-v0.1"),
        ("Mixtral-8x22B-v0.1", None, "mistralai/Mixtral-8x22B-v0.1"),
        # Qwen 4 Max: models.dev's Venice relabel was minted as `alibaba/qwen-4-max`
        # next to its own `qwen/qwen4-max` entry.
        ("alibaba/qwen-4-max", "paperswithcode", "qwen/qwen4-max"),
        ("Qwen 4 Max", "paperswithcode", "qwen/qwen4-max"),
        ("qwen-4-max", None, "qwen/qwen4-max"),
        ("qwen/qwen4-max", "vals-ai", "qwen/qwen4-max"),
        # Bare models.dev ids folded into their lab's id.
        ("inkling-256k", None, "thinkingmachines/inkling-256k"),
        ("muse-ember-1.0", None, "meta/muse-ember-1-0"),
        ("muse-ember-1-0", None, "meta/muse-ember-1-0"),
        # Amazon Bedrock ids, which name the vendor twice.
        ("us.openai.gpt-6.3-astra", None, "openai/gpt-6.3-astra"),
        ("openai.gpt-6.3-astra", None, "openai/gpt-6.3-astra"),
        ("global.zai.glm-5.4", None, "zai-org/GLM-5.4"),
        ("us.zai.glm-5.4", None, "zai-org/GLM-5.4"),
    ],
)
def test_reupload_and_lab_id_resolve_to_one_model(resolver, raw_model, source_config, expected):
    assert resolver.resolve(raw_model, "model", source_config).canonical_id == expected


# "medium" in a GPT-2 name is the model's size, not an effort tier on the 124M
# model.
@pytest.mark.parametrize(
    "raw_model,expected",
    [
        ("openai/gpt2-medium", "openai-community/gpt2-medium"),
        ("openai/gpt-2-medium", "openai-community/gpt2-medium"),
        ("gpt-2-medium", "openai-community/gpt2-medium"),
        ("together/openai-community/gpt-2-medium", "openai-community/gpt2-medium"),
        ("openai/gpt-2-medium-high", "openai-community/gpt2-medium"),
        ("openai/gpt2-large", "openai-community/gpt2-large"),
        ("openai/gpt-2-large", "openai-community/gpt2-large"),
    ],
)
def test_sized_gpt2_name_resolves_to_its_own_size(resolver, raw_model, expected):
    assert resolver.resolve(raw_model, "model").canonical_id == expected

