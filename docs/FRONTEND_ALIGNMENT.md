# Registry ↔ Eval Cards Frontend Normalization Contract

This document describes how `eval-entity-registry` canonical entities, aliases,
and display overrides align with `evaleval/eval-cards` and
`evaleval/eval_cards_backend_pipeline`.

## 1. Organization Identity & Lab Promotion

### Zero-Canonical-Rename Rule
Existing canonical org `id`s are never renamed or deleted. When a generated
community stub in `seed/orgs.generated.yaml` is promoted to a curated lab in
`seed/orgs.yaml`, it keeps its existing canonical `id` (e.g.
`swiss-ai-initiative`, `thinkingmachines`, `utter-project`, `inclusionAI`,
`BAAI`, `Intel`, `princeton-nlp`, `poolside`,
`essentialai`, `fireworks`, `arcee-ai`, `togethercomputer`, `meituan`,
`huawei-noah-ustc`) while upgrading `kind: lab`, `display_name`, `website`, and
`aliases`. On `id` collision during seeding, the curated `seed/orgs.yaml` record
supersedes `seed/orgs.generated.yaml` automatically.

### Parent-Org Hierarchy (`parent_org_id`)
Research divisions and evaluation platforms keep their own canonical org rows
for precise evaluator attribution while linking to their parent organization
via `parent_org_id`:

| Sub-Org Canonical ID | Display Name | `parent_org_id` | Purpose |
| --- | --- | --- | --- |
| `google-deepmind` | `Google DeepMind` | `google` | Preserves DeepMind evaluator attribution while rolling up to `Google` for developer-level views |
| `stanford-crfm` | `Stanford CRFM` | `stanford` | Preserves `Stanford CRFM` (HELM suites) evaluator attribution while rolling up to `Stanford University` |
| `aixamine` | `aiXamine` | `qcri` | Unifies the 10 aiXamine trust-evaluation suites under `aiXamine` with parent `QCRI` |
| `IFM` | `Institute of Foundation Models` | `mbzuai` | Developer of the K2 models; launched by MBZUAI. Its HF namespace `IFM` succeeds `LLM360` |

### Strict Entity Disambiguation
- **`inception` (`Inception Labs`, Mercury diffusion LLMs, HF `inception-ai`)**,
  **`inception42` (Inception42, a G42 company, author of Jais, HF
  `inception42`; earlier namespace `inceptionai`)** and **`core42` (G42 cloud
  and infrastructure)** are distinct organizations and must never share
  aliases or merge.
- **`lmarena-ai` (Arena, formerly LMArena / Chatbot Arena)** is its own
  company since 2025 and its own org; **`lmsys`** keeps MT-Bench and the
  Vicuna models.
- **`internlm` (`Shanghai AI Laboratory`)** owns `OpenGVLab` and `InternLM`
  aliases.

### Official Lab Set (`kind: lab`)
The frontend's `OFFICIAL_DEVELOPER_NAMES` (`lib/known-developers.ts`) mirrors
`canonical_orgs.kind == 'lab'`. Promoting research labs and open consortia
(`Swiss AI Initiative`, `QCRI`, `Thinking Machines Lab`, `UTTER Project`, `Inception42`,
`Ant Group`, `Institute of Foundation Models`, `HUMAIN`, `Together AI`, `Arcee AI`, `OpenBMB`,
`Shanghai AI Laboratory`, `Essential AI`, `Poolside`, `Salesforce`, `BAAI`,
`Meituan`, `Contextual AI`, `Huawei Noah & USTC`, `Intel`, `Zyphra`, `Prime Intellect`,
`Princeton NLP`, `LMSYS`, `TIGER-Lab`, `Fireworks AI`, `Kuaishou`) in
`seed/orgs.yaml` keeps the registry as the single source of truth so future
snapshots emit clean display names and `kind = 'lab'` directly.

## 2. Model Scaffold Stripping & Misattribution Fixes

- **Misattributed upstream models** (`seed/models/enrichments/upstream_corrections.yaml`):
  Writer Palmyra models misfiled under `google/palmyra-*` and DeepSeek-R1
  distills misfiled under `meta/DeepSeek-R1-Distill-Llama-*` resolve directly
  to their true canonicals (`writer/*`, `deepseek-ai/*`). Version raws reach
  their version leaves (`google/palmyra-x-004`/`-v2`/`-v3`), and
  `google/palmyra-x5-v1-bedrock` reaches `writer/palmyra-x5` with
  `inference_platform` `amazon-bedrock`.
- **Evaluation scaffold / mode suffixes** (`strategies/fuzzy.py`):
  The fuzzy pass peels the suffixes in `_STRIP_SUFFIXES` (BFCL `-fc` and
  `-prompt`, reasoning effort, `-hf`, quantization) in up to 2 passes without
  touching genuine product tiers (`gpt-5-mini`, `qwen3-max`,
  `mistral-medium`). The evaluation setup suffixes in `_SETUP_SUFFIXES`
  (`-with-tools`, `-w-tools`, `-no-tools`, `-fallback`, `-with-fallback(s)`,
  `-default-fallback`) are read only at the end of the id, in either order
  with an effort tier, and reported in `run_setup` (`{"tools": "yes"}`).
  The id without its conditions must then name the model by an alias or a
  lossless rewrite: a setup id that reaches its model only by dropping
  another word (`-fp8`, `-bf16`, a date) or that repeats a condition
  (`-with-tools-no-tools`) stays unresolved. Other harness and scaffold
  suffixes (`-provider-adapter`, `-agent-swarm`, `-claude-code`, `-search`,
  `-w-python`, etc.) are not peeled: the resolution result has no field for
  those run conditions, so peeling them would pool conditioned runs with the
  base model's runs. Such a raw resolves only through a registered alias.
  Thinking-off suffixes (`-no-thinking`, `-non-thinking`) are not peeled
  either: thinking off is a mode leaf in the base model's group, so such a raw
  resolves through the leaf's aliases and stays unresolved where no leaf is
  registered. The spellings `-nothinking`, `-nothink` and `-thinking-none`
  are still in the list, unchanged from before this work. A peel that drops
  an effort, budget or setup the result cannot report is vetoed.
- **Most specific entity**: every rewrite (the `google-deepmind` parent
  rewrite, the letter-digit split, the bare-body fallback) returns the most
  specific registered entity: the dated version, mode or quantized leaf. The
  backend groups leaves at the base model.
- **Bogus hyphen-split org recovery** (`_drop_bogus_hyphen_split_org`):
  Inputs of shape `<prefix>/<prefix>-<tail>` where `<prefix>` has `>= 2`
  hyphens (e.g. `nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools`)
  strip the bogus prefix before resolution while leaving legitimate
  single-hyphen orgs (`meta-llama/`) untouched.

## 3. Benchmark Normalization & Display Overrides

- **Spaced-decimal version normalization**: `omnidocbench-1-5` carries curated
  `display_name: "OmniDocBench v1.5"` and explicit aliases for spaced-decimal
  forms (`OmniDocBench v1 5`, `OmniDocBench 1 5`, `OmniDocBench v1.5`,
  `OmniDocBench 1.5`), mirrored in `seed/display_overrides.yaml`.
- **aiXamine suite branding**: `seed/composites.yaml` and `seed/families.yaml`
  unify the 10 `aixamine-*` suites under family `aixamine`, and
  `seed/display_overrides.yaml` preserves canonical `aiXamine` casing.

## 4. Metric Scale Bounds & Folds

Authoritative scale bounds live in `seed/metrics.yaml` and per-benchmark naming
folds in `seed/metric_folds.yaml`, mirrored by `lib/metric-scales.ts` in
`eval_cards`:

- **Artificial Analysis composite indices (`artificial-analysis-index`, `[0, 100]`)**:
  `artificial-analysis-intelligence-index`, `artificial-analysis-coding-index`,
  and `artificial-analysis-math-index` fold catch-all `score` onto
  `artificial-analysis-index` (`min_score: 0.0`, `max_score: 100.0`) and declare
  `preferred_metric: artificial-analysis-index`.
- **AA-Omniscience Index (`aa-omniscience-index`, `[-100, 100]`)**:
  Canonical metric capturing Artificial Analysis' hallucination-penalizing
  knowledge reliability scale.
- **MT-Bench (`judge-score-1-10`, `[1, 10]`)**:
  `mt-bench` (source `mt-bench`), `mt-bench-turn-1`, and `mt-bench-turn-2` fold
  `score` onto `judge-score-1-10`.
- **MoralBench (`moralbench-human-weighted-score`, `[0, 5]`)**:
  Upper bound updated from `null` to `5.0` per the 0–5 human Likert scale in
  Ji et al. (arXiv:2410.18484).
- **CapArena (`caparena-net-wins`, `[-100, 100]`)**:
  `caparena-auto` folds `score` onto `caparena-net-wins`.
- **Explicitly unbounded ratings (`elo`, `[-inf, +inf]`)**:
  `agent-poker-bench` (Vals.ai normalized TrueSkill × 40) and `cfeval`
  (llm-stats) fold `score` onto `elo`. `codeforces` (llm-stats) has no fold:
  17 of its 19 values are ratings divided by 3000 and 2 are raw ratings, and a
  fold covers every fact of a (benchmark, metric, source).

## 5. Verification Workflow

After any seed or resolver change:

```bash
find fixtures -name '*.parquet' -delete
uv run eval-entity-registry seed --local
uv run pytest tests/test_gate_invariants.py tests/test_entity_normalization_and_aliases.py packages/eval-entity-resolver/tests/
uv run python scripts/check_code_hygiene.py
```
