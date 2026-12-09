"""Fuzzy matching strategy: targeted stem rewrites (known suffix strips, host
and org prefix handling) checked against the exact/normalized alias index.
No generic string similarity, which would merge distinct versions, sizes and
variants (``gpt-5-mini`` must never fold into ``gpt-5``).

PRECISION-LOSS POLICY: the strip list collapses ``-hf`` re-uploads and
quantization suffixes (``-fp8``, ``-int4``, ``-awq``, ``-gguf``, ...) onto the
base canonical when no quantized canonical is aliased. Benchmark scores differ
measurably between quantization levels, so a resolved row may represent any
reported quantization; consumers needing that precision must read the original
``model_route_id`` and ``generation_args``, not the canonical_id alone.
"""
from __future__ import annotations

import re
from typing import Callable, Mapping, NamedTuple, Optional, Sequence

from eval_entity_resolver.normalization import normalize


# Stripped only from the end of the raw value; longer suffixes first so a
# shorter one cannot pre-empt a compound (`-int8` vs `-int8-awq`). Host
# suffixes (`-together`, `-bedrock`, `-openrouter`) are deliberately absent:
# they live in `_HOST_SUFFIXES`, which `host_platform_of` reads.
# Reasoning-effort tiers a source welds onto the model name, mapped to the
# tier they state. `-max` IS an effort tier (arc-agi's low/high/max ladder).
# Longer spellings first so `-high-effort` is read before `-high`.
_EFFORT_SUFFIXES: dict[str, str] = {
    "-xhigh-effort": "xhigh",
    "-max-effort": "max",
    "-high-effort": "high",
    "-medium-effort": "medium",
    "-low-effort": "low",
    "-minimal-effort": "minimal",
    "-xhigh": "xhigh",
    "-high": "high",
    "-medium": "medium",
    "-low": "low",
    "-minimal": "minimal",
    "-max": "max",
}

# Evaluation setups a source welds onto the model name, mapped to the kind
# and value they state. Longer spellings first so `-default-fallback` is read
# before `-fallback`. Deliberately absent from `_STRIP_SUFFIXES`: a setup word
# is removed only as a condition `reasoning_run_condition_of` reads off the
# end of the id, so one in the middle (`-with-tools-fp8`) is never dropped.
_SETUP_SUFFIXES: dict[str, tuple[str, str]] = {
    "-adaptive-reasoning": ("thinking", "adaptive"),
    "-default-fallback": ("fallback", "default"),
    "-with-fallbacks": ("fallback", "yes"),
    "-with-fallback": ("fallback", "yes"),
    "-fallback": ("fallback", "yes"),
    "-with-tools": ("tools", "yes"),
    "-w-tools": ("tools", "yes"),
    "-no-tools": ("tools", "no"),
}

_STRIP_SUFFIXES = [
    # Evaluation-mode suffixes (BFCL).
    "-fc",
    "-prompt",
    # Genuine `-max` products (qwen3-max) are safe because exact/normalized
    # matching wins before fuzzy ever strips.
    *_EFFORT_SUFFIXES,
    "-non-reasoning",
    "-xhigh",
    "-high",
    "-medium",
    "-low",
    "-minimal",
    "-max",
    # Thinking-style suffixes.
    "-highthinking",
    "-nothinking",
    "-nothink",
    "-thinking-none",
    # HF re-upload of an official release: same weights.
    "-hf",
    # Quantization variants: see the module docstring's precision-loss policy.
    "-int4-awq",
    "-int8-awq",
    "-int4-gptq",
    "-int8-gptq",
    "-fp4",
    "-fp8",
    "-fp16",
    "-bf16",
    "-int4",
    "-int8",
    "-q4",
    "-q8",
    "-awq",
    "-gptq",
    "-gguf",
    "-quant",
    # Bedrock's model-version tag (`nova-2-lite-v1:0`).
    ":0",
]

# Tail patterns applied after the literal suffixes; each must anchor on `$`.
_STRIP_SUFFIX_PATTERNS: list[re.Pattern[str]] = [
    # Drops the whole thinking-budget tail (`-thinking-16k` → base); the
    # mode-leaf stem (`-thinking`) is tried first so an aliased thinking-mode
    # canonical wins when it exists.
    re.compile(r"[-_]thinking[-_]\d+k$", re.IGNORECASE),
    # A trailing packed date (`-20251101`) is deliberately NOT stripped: that
    # always lands on the bare family and loses the snapshot's identity and
    # `release_date`. Snapshots are minted as their own canonicals with a
    # version edge instead, and an aliased snapshot wins before fuzzy runs.
]

# ---------------------------------------------------------------------------
# Benchmark run-configuration vocabulary
# ---------------------------------------------------------------------------
# Harness task names weld the run configuration into the benchmark name
# (`mmlu_flan_cot_zeroshot_college_physics`); methodology is not benchmark
# identity, so these tokens are dropped anywhere in the name. Deliberately NOT
# here: `mc1`/`mc2` (metric identity) and `bool`/`mcq` (answer format, which the
# registry models as distinct subsets).
_BENCHMARK_RUN_CONFIG_TOKENS = frozenset({
    "cot", "zeroshot", "fewshot", "0shot", "flan", "gen",
})
_BENCHMARK_SHOT_TOKEN_RE = re.compile(r"^\d+shot$")


def _strip_run_config_tokens(value: str) -> str | None:
    """Remaining tokens space-joined after dropping run-configuration tokens, or
    None when nothing was dropped or nothing would survive."""
    tokens = re.split(r"[\s_\-]+", value.strip())
    kept = [
        t for t in tokens
        if t.lower() not in _BENCHMARK_RUN_CONFIG_TOKENS
        and not _BENCHMARK_SHOT_TOKEN_RE.match(t.lower())
    ]
    if not kept or len(kept) == len(tokens):
        return None
    return " ".join(kept)


def _benchmark_stem_match(
    raw_value: str, alias_store, source_config: Optional[str]
) -> tuple[Optional[str], float]:
    """One candidate, built by removing run-configuration tokens. Runs after
    exact and normalized, so a canonical whose name genuinely carries such a
    token still wins on its own spelling."""
    candidate = _strip_run_config_tokens(raw_value)
    if candidate is None:
        return None, 0.0
    canonical_id = (
        alias_store.lookup(candidate, "benchmark", source_config)
        or alias_store.get_normalized_lookup("benchmark", source_config).get(
            normalize(candidate)
        )
    )
    if canonical_id is None:
        return None, 0.0
    return canonical_id, _STEM_CONFIDENCE

from eval_entity_resolver.fold import _ORG_ALIASES, _norm_org_key, dev_org_of_prefix  # noqa: E402,F401


# Subsidiary orgs that hold no model canonicals of their own; model prefixes
# fold onto the parent developer while org resolution keeps the subsidiary id.
_MODEL_ORG_PARENT_REWRITES: dict[str, str] = {
    "google-deepmind": "google",
    "google-research": "google",
}


def _canon_org(prefix: str, org_map: dict) -> str:
    """Canonical developer org for an id-prefix (lowercase key, then
    separator-stripped key), else the prefix itself."""
    resolved = org_map.get(prefix.lower()) or org_map.get(_norm_org_key(prefix)) or prefix
    return _MODEL_ORG_PARENT_REWRITES.get(resolved.lower(), resolved)


def _orgs_agree(
    raw_value: str,
    matched_id: str,
    org_map: Optional[dict] = None,
    known_orgs: Optional[frozenset] = None,
) -> bool:
    """False-merge guard: True unless `raw_value` and `matched_id` carry org
    prefixes that fold to DIFFERENT developers.

    A fuzzy stem match must never cross developers (`DevQuasar/...` must not
    match `DevQuasar-3/...`); same-developer namespaces (meta-llama vs facebook)
    fold equal under `org_map` and still match; org-less candidates have no org
    to disagree on. `org_map` is the store-backed namespace -> developer map
    (falls back to `_ORG_ALIASES`). Two prefixes resolving to DIFFERENT ids in
    `known_orgs` are never separator-merged (`Enno-Ai` vs `EnnoAi`, both real
    rows, stay distinct); the case/separator fold applies only to the
    unregistered tail (`aleph-alpha` whose only registered twin is `AlephAlpha`)."""
    if "/" not in raw_value or "/" not in matched_id:
        return True
    m = org_map if org_map is not None else _ORG_ALIASES
    ca = _canon_org(raw_value.split("/", 1)[0], m)
    cm = _canon_org(matched_id.split("/", 1)[0], m)
    if ca == cm:
        return True
    if known_orgs is not None and ca in known_orgs and cm in known_orgs:
        return False
    return _norm_org_key(ca) == _norm_org_key(cm)

# Hosting platforms, gateways and missing-developer placeholders: dropped as a
# prefix so the bare model body is tried, since they are not developers.
# Deliberately broader than the registry's platform table: stripping for
# matching is independent of platform attribution (`host_platform_of`).
_HOST_PREFIX_TOKENS: tuple[str, ...] = (
    "unknown",
    "bedrock", "amazon-bedrock", "aws-bedrock",
    "azure", "azure-openai", "azure-cognitive-services",
    "vertex", "google-vertex", "vertex-anthropic",
    "fireworks", "fireworks-ai",
    "groq",
    "together", "togetherai", "together-ai",
    "openrouter",
    "perplexity-agent",
    "deepinfra", "anyscale", "novita", "novita-ai", "replicate",
    "ollama", "ollama-cloud",
    "github-models", "github-copilot",
    "lambda", "baseten", "modal", "runpod", "cerebras",
    "sap-ai-core", "cloudflare-ai-gateway", "aihubmix",
    "kilo", "vercel", "llmgateway", "poe",
)

_HOST_PREFIXES_TO_STRIP = frozenset(_HOST_PREFIX_TOKENS)

# Host suffixes: stripped as a unit so the stem can match.
_HOST_SUFFIXES: tuple[str, ...] = ("-together", "-bedrock", "-openrouter")


def _drop_bogus_hyphen_split_org(value: str) -> str | None:
    """Recover from upstream hyphen-split org artifacts where a model stem was
    mistakenly split into `<body-prefix>/<body-prefix>-<tail>` (e.g.
    `nvidia-nemotron-3-nano-30b-a3b-bf16-w/nvidia-nemotron-3-nano-30b-a3b-bf16-w-tools`).

    Requires at least two hyphens in the prefix so legitimate hyphenated orgs
    (`meta-llama/meta-llama-3-8b`) are untouched."""
    if "/" not in value:
        return None
    org, rest = value.split("/", 1)
    if org.count("-") < 2 or not rest:
        return None
    if rest.lower().startswith(org.lower() + "-"):
        return rest
    return None


def _drop_duplicated_org_prefix(value: str) -> str | None:
    """Collapse a repeated-org-prefix typo (``openai/openai-o1`` →
    ``openai/o1``), or None when the prefix is not duplicated.

    Shapes: ``<org>/<org>[-_/]<rest>`` and the route_id slug forms
    ``<org>__<org>[-_]<rest>`` / ``<org>__<org>__<rest>``. Token equality is
    case-insensitive; the original casing is preserved so exact aliases still
    match. The two leading tokens must be equal in full: a substring overlap
    (``gpt-4/gpt-4-turbo``) is a real two-segment path, not a typo, and the
    heuristic only fires when the org token has no hyphen (model-family
    prefixes like ``gpt-4`` do; hyphenated orgs such as ``mistral-ai`` are
    rewritten by the org-alias pass instead).
    """
    if not value:
        return None

    if "/" in value:
        first_slash = value.index("/")
        org = value[:first_slash]
        rest = value[first_slash + 1:]
        if not org or not rest:
            return None
        if "-" in org:
            return None
        org_lower = org.lower()
        if "/" in rest:
            second, after = rest.split("/", 1)
            if second.lower() == org_lower and after:
                return f"{org}/{after}"
        for sep in ("-", "_"):
            prefix = org_lower + sep
            if rest.lower().startswith(prefix) and len(rest) > len(prefix):
                return f"{org}/{rest[len(prefix):]}"

    if "__" in value:
        first = value.index("__")
        org = value[:first]
        rest = value[first + 2:]
        if not org or not rest:
            return None
        if "-" in org:
            return None
        org_lower = org.lower()
        if "__" in rest:
            second, after = rest.split("__", 1)
            if second.lower() == org_lower and after:
                return f"{org}__{after}"
        for sep in ("-", "_"):
            prefix = org_lower + sep
            if rest.lower().startswith(prefix) and len(rest) > len(prefix):
                return f"{org}__{rest[len(prefix):]}"

    return None


def _drop_host_prefix(value: str) -> tuple[str, Optional[str]] | None:
    """``(rest, host_token)`` when the developer prefix (``host/`` or
    ``host.``) is a known hosting platform, else None. ``host_token`` is
    lowercased; ``rest`` keeps the raw casing.
    """
    if "/" in value:
        org, rest = value.split("/", 1)
        org_lower = org.lower()
        if org_lower in _HOST_PREFIXES_TO_STRIP and rest:
            return (rest, org_lower)
    if "." in value:
        # Bedrock-style `bedrock.anthropic.claude-3-5-sonnet`: only the
        # segment before the first dot can be the host.
        first_dot = value.index(".")
        org = value[:first_dot]
        rest = value[first_dot + 1:]
        org_lower = org.lower()
        if org_lower in _HOST_PREFIXES_TO_STRIP and rest:
            return (rest, org_lower)
    return None

# Below exact (1.0) and normalized (0.95) so the tier is recoverable from the
# confidence alone.
_STEM_CONFIDENCE = 0.90


def _strip_suffix(value: str) -> str | None:
    """Stem after stripping one known suffix, or None when none matched.
    Underscore-separated forms (`_max`, `_fp8`) match the hyphenated list;
    `reasoning_run_condition_of` reads the same separators."""
    lower_dashed = value.lower().replace("_", "-")
    for suffix in _STRIP_SUFFIXES:
        if lower_dashed.endswith(suffix) and len(value) > len(suffix):
            return value[: len(value) - len(suffix)]
    for pattern in _STRIP_SUFFIX_PATTERNS:
        m = pattern.search(value)
        if m and m.start() > 0:
            return value[: m.start()]
    return None


def _strip_host_suffix(value: str) -> tuple[str, str] | None:
    """``(stem, host_suffix)`` after stripping a trailing host suffix
    (`-together` / `-bedrock` / `-openrouter`), or None."""
    lower = value.lower()
    for suffix in _HOST_SUFFIXES:
        if lower.endswith(suffix):
            return (value[: len(value) - len(suffix)], suffix)
    return None


class HostPlatform(NamedTuple):
    platform_id: str
    # The leading host token (`fireworks`) when the platform was read off a
    # prefix; None for a suffix capture, which can never be a developer.
    prefix_token: Optional[str]


def host_platform_of(
    raw_value: str, host_token_platforms: Mapping[str, str]
) -> Optional[HostPlatform]:
    """The serving platform a raw model id names through a host token
    (`together/…`, `bedrock.…`, `…-bedrock`), or None. A function of the raw
    id alone, so it holds whichever strategy matched the id.

    ``host_token_platforms`` maps a host-token spelling to a platform id
    (``CanonicalStore.host_token_platforms``). A suffix beats a prefix: a host
    token in the model name is the stronger per-run signal.
    """
    suffix = _strip_host_suffix(raw_value)
    if suffix:
        platform_id = host_token_platforms.get(suffix[1])
        if platform_id is not None:
            return HostPlatform(platform_id, None)
    prefix = _drop_host_prefix(raw_value)
    if prefix:
        platform_id = host_token_platforms.get(f"{prefix[1]}/")
        if platform_id is not None:
            return HostPlatform(platform_id, prefix[1])
    return None


class RunCondition(NamedTuple):
    # Reasoning-effort tier (`low`, `xhigh`) the id states, or None.
    effort: Optional[str]
    # Thinking-token budget (`-thinking-16k` -> 16000) the id states, or None.
    reasoning_tokens: Optional[int]
    # The raw id without the condition (any host suffix put back): the names
    # of the model the condition was run on, most specific first.
    stems: tuple[str, ...]
    # Evaluation setup the id states (`-with-tools` -> {"tools": "yes"}),
    # keyed by kind; empty when it states none.
    setup: dict[str, str]
    # The raw id without the setup alone, when a tier sits right inside it
    # (`qwen3-max-no-tools` -> `qwen3-max`): the tier word can be part of the
    # model's name. Empty otherwise.
    setup_stems: tuple[str, ...]

    def kept_mode_stems(self) -> tuple[str, ...]:
        """`stems` a stated budget or setup is tried on. Without a budget, a
        tier on a mode word (`-thinking-high`) names only the mode leaf: the
        tier alone does not say the run thought."""
        return self.stems if self.reasoning_tokens is not None else self.stems[:1]


_THINKING_BUDGET_RE = re.compile(r"^(.*)([-_]thinking)[-_](\d+)k$", re.IGNORECASE)
_MODE_TAIL_RE = re.compile(r"^(.*)[-_](?:thinking|reasoning)$", re.IGNORECASE)


# Claude runs may name a second model used for fallback. Require a complete
# primary name so the "opus-5" in "claude-opus-5-fallback" stays the primary.
_CLAUDE_FALLBACK = re.compile(
    r"(?:^|/)claude[-_](?:opus|sonnet|haiku|fable)[-_]\d+(?:\.\d+)*"
    r"(?:[-_][\w.-]+)?(?P<suffix>[-_]opus[-_](?P<version>\d+(?:\.\d+)*)"
    r"(?P<refusal>[-_]refusal)?[-_]fallback)$", re.IGNORECASE,
)


def _ending(body: str, suffixes) -> Optional[str]:
    """The first of `suffixes` that `body` ends in (`_` read as `-`), or None."""
    lower = body.lower().replace("_", "-")
    return next(
        (s for s in suffixes if lower.endswith(s) and len(body) > len(s)), None
    )


def reasoning_run_condition_of(raw_value: str) -> Optional[RunCondition]:
    """The reasoning-effort tier, thinking-token budget and evaluation setup
    a raw model id ends in (`…-low`, `…-high-effort`, `…-thinking-16k`,
    `…-thinking-120k-high`, `…-medium-bedrock`, `…-with-tools-max-effort`,
    `…-max-default-fallback`), or None. A tier and setup suffixes come in
    either order; each kind is read once, so a repeated or conflicting word
    (`-with-tools-no-tools`) stays in the stem. A function of the raw id
    alone. A tier word can also be part of a product name (`mistral-medium`),
    so the caller confirms the condition against the model a stem resolves to
    (`Resolver._reasoning_run_condition`)."""
    # A hyphen-split org (`kimi-k3-max-w/kimi-k3-max-w-tools`) is undone
    # first, so a stem keeps the model's whole name.
    value = _drop_bogus_hyphen_split_org(raw_value) or raw_value
    host = _strip_host_suffix(value)
    body, host_suffix = (host[0], value[len(host[0]):]) if host else (value, "")
    effort = None
    setup: dict[str, str] = {}
    setup_stems: tuple[str, ...] = ()
    while True:
        if "fallback" not in setup and (named := _CLAUDE_FALLBACK.search(body)):
            setup["fallback"] = f"Opus {named['version']}" + (" on refusal" if named["refusal"] else "")
            body = body[:named.start("suffix")]
            setup_stems = ()
            continue
        suffix = _ending(body, [s for s, (kind, _) in _SETUP_SUFFIXES.items() if kind not in setup])
        if suffix is not None:
            setup[_SETUP_SUFFIXES[suffix][0]] = _SETUP_SUFFIXES[suffix][1]
            setup_stems = ()
        elif effort is None and (suffix := _ending(body, _EFFORT_SUFFIXES)) is not None:
            effort = _EFFORT_SUFFIXES[suffix]
            if setup:
                setup_stems = (body + host_suffix,)
        else:
            break
        body = body[: len(body) - len(suffix)]
    budget = _THINKING_BUDGET_RE.match(body)
    if budget is None:
        if effort is None and not setup:
            return None
        # `-thinking-high`: the mode leaf first, then the model (the tier says
        # it reasoned).
        mode = _MODE_TAIL_RE.match(body) if effort is not None else None
        if mode:
            return RunCondition(
                effort, None, (body + host_suffix, mode.group(1) + host_suffix),
                setup, setup_stems,
            )
        return RunCondition(effort, None, (body + host_suffix,), setup, setup_stems)
    base, thinking, thousands = budget.groups()
    # A thinking-mode model (`…-thinking`) is the closer match when the
    # registry holds one; the plain model is the fallback.
    return RunCondition(
        effort, int(thousands) * 1000,
        (base + thinking + host_suffix, base + host_suffix), setup, setup_stems,
    )


def mode_leaf_run_condition(
    canonical_id: str, parents: Sequence[Mapping]
) -> Optional[RunCondition]:
    """The run condition a canonical model states in its own id
    (`openai/o3-mini-high`), when the registry holds it as a mode leaf: a
    `variant` of a base model on `axis: mode`. ``parents`` is the canonical's
    decoded edge list. A tier-named canonical with no such edge is its own
    product (`qwen/qwen3-max`), so it states no condition."""
    is_mode_leaf = any(
        isinstance(edge, Mapping)
        and edge.get("relationship") == "variant"
        and edge.get("axis") == "mode"
        for edge in parents
    )
    return reasoning_run_condition_of(canonical_id) if is_mode_leaf else None


def _strip_loss(value: str, stripped: str) -> int:
    """0 when the strip removed exactly the run condition `value` states (the
    result reports it, or the resolver vetoes the match), else 1. Dropping a
    mode token as well (`-thinking-16k` to the base) is lossy, so a registered
    mode leaf is tried first."""
    stated = reasoning_run_condition_of(value)
    if stated is None:
        return 1
    if stripped == stated.stems[0]:
        return 0
    # `-thinking-32k-high` to `-thinking-32k`: the tier went, the rest of the
    # condition stays in the name.
    kept = reasoning_run_condition_of(stripped)
    return 0 if kept is not None and kept.stems[0] == stated.stems[0] else 1


# ``qwen-2-72b`` ↔ ``qwen2-72b``. Safe because distinguishing tokens sit on the
# other side of a separator (``gpt-4`` vs ``gpt-4-mini`` keeps ``-mini``).
_LETTER_DIGIT_DASH = re.compile(r"([a-zA-Z])-(\d)")
_LETTER_DIGIT_JOINED = re.compile(r"([a-zA-Z])(\d)")


def _collapse_letter_digit_dashes(value: str) -> str | None:
    """Value with letter-digit boundary dashes removed, or None if unchanged."""
    collapsed = _LETTER_DIGIT_DASH.sub(r"\1\2", value)
    if collapsed == value:
        return None
    return collapsed


def _split_letter_digit_boundary(value: str) -> str | None:
    """Insert a dash at letter-digit boundaries in the model body (`gpt4` →
    `gpt-4`, `llama3.2-3b` → `llama-3.2-3b`), leaving any org prefix intact."""
    if "/" in value:
        org, body = value.split("/", 1)
        split_body = _LETTER_DIGIT_JOINED.sub(r"\1-\2", body)
        if split_body == body:
            return None
        return f"{org}/{split_body}"
    split = _LETTER_DIGIT_JOINED.sub(r"\1-\2", value)
    if split == value:
        return None
    return split


def _normalize_org(value: str, org_dev_map: Optional[dict] = None) -> str | None:
    """Value with a known org-alias or subsidiary prefix rewritten, or None."""
    if "/" not in value:
        return None
    org, rest = value.split("/", 1)
    org_lower = org.lower()
    m = org_dev_map if org_dev_map is not None else _ORG_ALIASES
    canonical_org = m.get(org_lower) or _ORG_ALIASES.get(org_lower)
    if canonical_org is not None:
        canonical_org = _MODEL_ORG_PARENT_REWRITES.get(canonical_org.lower(), canonical_org)
    else:
        canonical_org = _MODEL_ORG_PARENT_REWRITES.get(org_lower)
    if canonical_org is None or canonical_org.lower() == org_lower:
        return None
    return f"{canonical_org}/{rest}"


# Anchored at a word boundary so `gptq-int4` and `o3rganization` do not match.
_OPENAI_MODEL_BODY_RE = re.compile(
    r"^(?:gpt|chatgpt|o\d|davinci|babbage|curie|ada)(?:-|$)",
    re.IGNORECASE,
)


def _is_openai_shaped(value: str) -> bool:
    """True if `value` looks like an OpenAI model handle.

    ISO-date peeling is scoped to OpenAI because only its cadence emits daily
    snapshots (`gpt-5-2025-08-07`) of an aliased month form (`gpt-5-2025-08`);
    other orgs use other date formats (Anthropic `YYYYMMDD`, Allen-AI `1124`),
    so peeling broadly would conflate distinct snapshots.
    """
    if value.lower().startswith("openai/"):
        return True
    body = value.split("/", 1)[1] if "/" in value else value
    return bool(_OPENAI_MODEL_BODY_RE.match(body))


# Strict component widths so a context length (`-32k`) is never peeled; the
# year range is checked at strip time so future snapshots need no regex bump.
_ISO_DATE_FULL_RE = re.compile(r"^(.+)-(\d{4})-(\d{2})-(\d{2})$")
_ISO_DATE_MONTH_RE = re.compile(r"^(.+)-(\d{4})-(\d{2})$")
_ISO_DATE_YEAR_RE = re.compile(r"^(.+)-(\d{4})$")


def _strip_openai_iso_date(value: str) -> list[str]:
    """Progressively truncated candidates for an OpenAI-shaped value ending in
    an ISO date, each still carrying at least one date component:
    `openai/gpt-5-2025-08-07` → `[openai/gpt-5-2025-08, openai/gpt-5-2025]`.

    The bare-family candidate is deliberately omitted: collapsing a snapshot
    onto its family pointer loses the snapshot's identity and `release_date`;
    an unknown snapshot is minted as its own canonical with a version edge
    instead. A year-only value therefore yields `[]`.
    """
    if not _is_openai_shaped(value):
        return []

    # Rejects 4-digit tokens that are not years (parameter sizes, batch numbers).
    def _is_release_year(s: str) -> bool:
        try:
            y = int(s)
        except ValueError:
            return False
        return 2015 <= y <= 2035

    candidates: list[str] = []
    m = _ISO_DATE_FULL_RE.match(value)
    if m:
        prefix, y, mo, d = m.groups()
        if _is_release_year(y) and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            candidates.append(f"{prefix}-{y}-{mo}")
            candidates.append(f"{prefix}-{y}")
            return candidates

    m = _ISO_DATE_MONTH_RE.match(value)
    if m:
        prefix, y, mo = m.groups()
        if _is_release_year(y) and 1 <= int(mo) <= 12:
            candidates.append(f"{prefix}-{y}")
            return candidates

    return candidates


def fuzzy_match(
    raw_value: str,
    entity_type: str,
    threshold: float,  # unused; kept for API compat
    alias_store,
    source_config: Optional[str] = None,
    org_dev_map: Optional[dict] = None,
    known_orgs: Optional[frozenset] = None,
    accept: Optional[Callable[[str, str], bool]] = None,
    strip_free: bool = False,
) -> tuple[Optional[str], float]:
    """Returns ``(canonical_id, confidence)``; canonical_id is None on no
    match. ``accept(candidate, canonical_id)`` can veto a hit (the resolver
    vetoes one that drops a run condition it cannot report). ``strip_free``
    counts every suffix strip and date peel as lossy and tries only the
    lossless rewrites (developer spelling, separators, host token, split org
    repair)."""
    if entity_type == "benchmark":
        return _benchmark_stem_match(raw_value, alias_store, source_config)

    # The rewrites below are model-specific; on metrics/harnesses they would
    # merge unrelated entities that merely share a host-like prefix or tail.
    if entity_type != "model":
        return None, 0.0

    candidates_to_try: list[str] = []
    # Lossy steps (suffix strips, date peels) taken to reach each candidate. A
    # strip of the effort tier or thinking budget the raw states is not lossy:
    # the result reports that condition.
    # Candidates are tried fewest lossy steps first, so a lossless rewrite of
    # the full id (org alias, separators, host token) reaches a registered
    # leaf (`alibaba/qwen3-235b-a22b-non-thinking`) before a strip of the
    # literal id reaches its base.
    lossy: dict[str, int] = {raw_value: 0}

    def add(candidate: str, parent: str, lossy_step: int) -> None:
        candidates_to_try.append(candidate)
        steps = lossy[parent] + lossy_step
        lossy[candidate] = min(lossy.get(candidate, steps), steps)

    def strip_loss(value: str, stripped: str) -> int:
        return 1 if strip_free else _strip_loss(value, stripped)

    # Before the generic strip; the stem is re-stripped (`model-fc-together`
    # → drop `-together`, then `-fc`).
    suffix_capture = _strip_host_suffix(raw_value)
    if suffix_capture:
        stem, _ = suffix_capture
        add(stem, raw_value, 0)
        stem_stripped = _strip_suffix(stem)
        if stem_stripped:
            add(stem_stripped, stem, strip_loss(stem, stem_stripped))

    # Peel up to 2 stacked suffixes (`-high-fp8`).
    cur = raw_value
    for _ in range(2):
        stripped = _strip_suffix(cur)
        if not stripped:
            break
        add(stripped, cur, strip_loss(cur, stripped))
        cur = stripped

    # A thinking-budget tail stacked with a tier or a host
    # (`model-thinking-120k-high`, `model-thinking-16k-bedrock`) reaches what
    # the single budget suffix does: a budget leaf the peel reached
    # (`model-thinking-32k`), then the mode leaf `model-thinking`, else the
    # model, whose budget says it thought; tier, budget and host are reported.
    # A tier on a mode word (`model-thinking-high`) reaches the mode leaf by the
    # peel and nothing broader: the tier alone does not say the run thought.
    # A stated setup reaches its stems only here, the id without the setup
    # alone first (`qwen3-max-no-tools` tries `qwen3-max` before `qwen3`).
    stated = reasoning_run_condition_of(raw_value)
    if stated is not None and (stated.reasoning_tokens is not None or stated.setup):
        for stem in stated.setup_stems + stated.kept_mode_stems():
            add(stem, raw_value, strip_loss(raw_value, stem))
            host_stem = _strip_host_suffix(stem)
            if host_stem:
                add(host_stem[0], stem, 0)

    for val in [raw_value] + candidates_to_try[:]:
        unsplit = _drop_bogus_hyphen_split_org(val)
        if unsplit:
            add(unsplit, val, 0)
            cur_u = unsplit
            for _ in range(2):
                stripped_u = _strip_suffix(cur_u)
                if not stripped_u:
                    break
                add(stripped_u, cur_u, strip_loss(cur_u, stripped_u))
                cur_u = stripped_u

    for val in [raw_value] + candidates_to_try[:]:
        host = _drop_host_prefix(val)
        if host:
            bare, _ = host
            add(bare, val, 0)
            stripped_bare = _strip_suffix(bare)
            if stripped_bare:
                add(stripped_bare, bare, strip_loss(bare, stripped_bare))

    # Before org normalization so the collapsed string can still be rewritten.
    for val in [raw_value] + candidates_to_try[:]:
        deduped = _drop_duplicated_org_prefix(val)
        if deduped:
            add(deduped, val, 0)

    for val in [raw_value] + candidates_to_try[:]:
        rewritten = _normalize_org(val, org_dev_map)
        if rewritten:
            add(rewritten, val, 0)

    # Last, so it composes with every earlier rewrite.
    for val in [raw_value] + candidates_to_try[:]:
        collapsed = _collapse_letter_digit_dashes(val)
        if collapsed:
            add(collapsed, val, 0)
        split = _split_letter_digit_boundary(val)
        if split:
            add(split, val, 0)

    for val in [raw_value] + candidates_to_try[:]:
        for peeled in _strip_openai_iso_date(val):
            add(peeled, val, 1)

    raw_org = raw_value.split("/", 1)[0].lower() if "/" in raw_value else None

    def order(candidate: str) -> tuple[int, bool]:
        org = candidate.split("/", 1)[0].lower() if "/" in candidate else None
        # A placeholder or host prefix (`unknown/`) is not a developer to keep.
        return lossy[candidate], raw_org not in _HOST_PREFIXES_TO_STRIP and org != raw_org

    candidates_to_try = sorted(dict.fromkeys(candidates_to_try), key=order)

    norm_lookup = alias_store.get_normalized_lookup(entity_type, source_config)

    def ok(candidate: str, canonical_id: Optional[str]) -> bool:
        return (
            canonical_id is not None
            and _orgs_agree(candidate, canonical_id, org_dev_map, known_orgs)
            and (accept is None or accept(candidate, canonical_id))
        )

    def direct(candidate: str) -> Optional[str]:
        # Org-agree against the candidate, not raw_value: a hosted raw
        # (`together/meta-llama/Llama-3-8B`) carries the host as its prefix.
        exact_id = alias_store.lookup(candidate, entity_type, source_config)
        if ok(candidate, exact_id):
            return exact_id
        canonical_id = norm_lookup.get(normalize(candidate))
        return canonical_id if ok(candidate, canonical_id) else None

    # Org-verified bare-body fallback: bridges same-developer namespace pairs
    # where the canonical id uses a sibling org spelling (e.g. `minimax-ai/` vs
    # `MiniMaxAI/`, `amazon/` vs `aws/`). Requires `/` on the matched canonical
    # so `_orgs_agree` always verifies developer identity.
    seen_bodies: set[tuple[str, str]] = set()

    def bare_body(candidate: str) -> Optional[str]:
        if "/" not in candidate:
            return None
        org, body = candidate.split("/", 1)
        key = (org.lower(), body.lower())
        if not body or key in seen_bodies:
            return None
        seen_bodies.add(key)
        exact_id = alias_store.lookup(body, entity_type, source_config)
        if exact_id is not None and "/" in exact_id and ok(candidate, exact_id):
            return exact_id
        canonical_id = norm_lookup.get(normalize(body))
        if canonical_id is not None and "/" in canonical_id and ok(candidate, canonical_id):
            return canonical_id
        return None

    # The bare-body fallback is a lossless rewrite too: at each number of
    # lossy steps it runs after the direct lookups and before the next step,
    # so `amazon/nova-2-0-pro-reasoning-low` reaches the `aws/` mode leaf
    # before the base `amazon/nova-2-0-pro` its mode-dropped stem names.
    tiers = [0] if strip_free else sorted({lossy[c] for c in candidates_to_try} | {0})
    for tier in tiers:
        level = [c for c in candidates_to_try if lossy[c] == tier]
        for candidate in level:
            hit = direct(candidate)
            if hit is not None:
                return hit, _STEM_CONFIDENCE
        for candidate in ([raw_value] if tier == 0 else []) + level:
            hit = bare_body(candidate)
            if hit is not None:
                return hit, _STEM_CONFIDENCE

    return None, 0.0
