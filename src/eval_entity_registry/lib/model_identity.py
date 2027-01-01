"""Model identity keys.

`identity_key` groups candidate duplicates for the seed generators and the
duplicate gate. It drops serving tags (`-fast`, `:...`), `@` and parenthesized
suffixes and Bedrock `-vN:M` versions, so two ids with one key can still be
different models. `retirement_keys` is the comparison used before an id is
folded onto another model: it keeps every token in its stated order."""
from __future__ import annotations

import json
import re

from eval_entity_registry.lib.collision_fold import _bsizes
from eval_entity_registry.lib.seed_io import resolve_oracle_path

_NUM_TOKEN_RE = re.compile(r"^\d+[a-z]?$")


def normalize_modelsdev_id(raw: str, strip_variants: bool = True) -> str:
    """Normalize a models.dev model id to an underlying-model spelling
    (host/region/account scaffolding stripped, separators unified).

    `strip_variants=True` also collapses identity variants (-turbo/-thinking/
    -fp8/...) for routing/dedup grouping. Pass False for alias derivation: a
    variant must never emit its base's id as an alias, which double-claims it
    and aborts the seed. Serving tags (`:free`, `-fast`, ...) are stripped
    regardless."""
    s = raw.strip()
    s = s.lstrip("~")  # openrouter '~' latest marker
    s = re.sub(r"^accounts/[^/]+/models/", "", s)
    s = re.sub(r"^hf:", "", s)
    s = re.sub(r"^@cf/", "", s)
    s = re.sub(r"^clarifai/[^/]+/models/", "", s)
    s = re.sub(r"^route/", "", s)
    s = re.sub(r"^orcarouter/", "", s)
    s = s.replace("--", "/")  # sap style
    s = re.sub(r"^databricks-", "", s)
    s = re.sub(r"^azure-", "", s)
    s = re.sub(r"^aws-", "", s)
    s = re.sub(r"^openai-", "", s)
    s = re.sub(r"^anthropic-", "", s)
    s = re.sub(r"^ai21-", "ai21/", s)
    s = re.sub(r"^stealth/", "", s)
    s = _strip_host_region_prefixes(s)
    if "/" in s:
        s = s.split("/")[-1]
    s = _strip_host_region_prefixes(s)
    s = s.lower()
    s = s.replace("@default", "")
    s = re.sub(r"@(\d{8})$", r"-\1", s)
    s = re.sub(r"@.*$", "", s)
    s = _BEDROCK_VER_RE.sub("", s)
    # A trailing `:NNN<unit>` is a size spec (`gpt-oss:120b`), not a serving tag;
    # the unit is required so `:1024` / `:1.0` still strip as tags.
    s = re.sub(r":(\d+(?:\.\d+)?[bmkt])$", r"-\1", s)
    prev = None
    while prev != s:
        prev = s
        s = _TAG_SUFFIX_RE.sub("", s)           # scaffolding tags: always
        if strip_variants:
            s = _IDENTITY_VARIANT_RE.sub("", s)  # identity variants: routing/dedup only
    s = re.sub(r"(\d)\.(\d)", r"\1-\2", s)
    s = re.sub(r"[_\s]+", "-", s)
    s = re.sub(r"\(.*$", "", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s


_HOST_PREFIXES = ["amazon.", "anthropic.", "qwen.", "meta.", "google.", "cohere.",
                  "ai21.", "deepseek.", "mistral."]
_REGION_PREFIXES = ["us.", "eu.", "jp.", "au.", "apac.", "global."]
# Serving/routing tags: pure scaffolding, stripped even for alias derivation
# (`gpt-4o:free` is `gpt-4o`); `-tee` / `-maas` are serving modes. A `:NNNb`
# size spec is converted before this fires.
_TAG_SUFFIX_RE = re.compile(r"(:.*$)|(-fast$)|(-precision$)|(-free$)|(-maas$)|(-tee$)")
# Identity variants (a different canonical): stripped only for routing/dedup,
# never for alias derivation (see normalize_modelsdev_id).
_IDENTITY_VARIANT_RE = re.compile(
    r"(-thinking$)|(-think$)|(-reasoner$)|(-reasoning$)"
    r"|(-turbo$)"
    r"|(-fp8$)|(-bf16$)|(-int8$)|(-awq$)|(-gptq$)"
)
_BEDROCK_VER_RE = re.compile(r"-v\d+:\d+$")


def _strip_host_region_prefixes(s: str) -> str:
    changed = True
    while changed:
        changed = False
        for rp in _REGION_PREFIXES:
            if s.startswith(rp):
                s = s[len(rp):]
                changed = True
        for hp in _HOST_PREFIXES:
            if s.startswith(hp):
                s = s[len(hp):]
                changed = True
    return s


def safe_sig(key: str) -> str:
    """Token-multiset signature for the merge pass. Words sorted, version
    numbers order-preserved (so `gpt-4-5` != `gpt-5-4`)."""
    toks = key.split("-")
    words = sorted(t for t in toks if not _NUM_TOKEN_RE.match(t))
    nums = [t for t in toks if _NUM_TOKEN_RE.match(t)]
    return "|".join(words) + "#" + "-".join(nums)


def _slugify(value: str) -> str:
    """Lowercase, collapse whitespace/underscores to hyphens, drop display-only
    punctuation; dots, hyphens and slashes are preserved."""
    s = value.strip().lower()
    s = re.sub(r"[()\[\]{}]", "", s)
    s = re.sub(r"[\s_]+", "-", s)
    s = re.sub(r"-+", "-", s)
    return s.strip("-")


def _variant_identity(s: str) -> str:
    """Variant-preserving leaf identity of a spelling (serving tags stripped,
    size/mode/quant/stage/version tokens kept)."""
    return _slugify(normalize_modelsdev_id(s, strip_variants=False)).rsplit("/", 1)[-1]


def _identity_sig(s: str) -> str:
    """Order-insensitive, variant-preserving signature: `claude-haiku-3`
    matches `claude-3-haiku`; an added or removed token other than a stripped
    serving tag changes it."""
    return safe_sig(_variant_identity(s))


def identity_key(cid: str, hf_to_dev: dict[str, str]) -> tuple:
    """(developer org, order-insensitive variant-preserving name signature,
    b-sizes) of a model id, for duplicate-candidate grouping; the org folds
    through the curated map (`build_curated_org_map`), an org-less id keys
    under org ""."""
    org, name = cid.split("/", 1) if "/" in cid else ("", cid)
    return (hf_to_dev.get(org.lower(), org.lower()), _identity_sig(name), _bsizes(name))


_BEDROCK_HOSTED_RE = re.compile(
    r"^(" + "|".join(re.escape(p[:-1]) for p in _HOST_PREFIXES) + r")\.(.+-v\d+:\d+)$"
)


# A token is a run of Unicode letters and digits; everything else separates.
_TOKEN_RE = re.compile(r"[^\W_]+")


def _token_sig(name: str) -> str:
    return "-".join(_TOKEN_RE.findall(name.strip().lower()))


def retirement_keys(form: str, hf_to_dev: dict[str, str]) -> frozenset:
    """Keys under which `form` names the same model as another form: the
    developer org, folded through the curated org map (an org-less form keys
    under ""), and the name's tokens (runs of Unicode letters and digits) in
    the order stated. Only case and separators are ignored. A Bedrock model id
    (`amazon.nova-pro-v1:0`) also keys under its host developer without the
    host prefix, keeping `-vN:M`, so it matches only a form that states the
    same version; a host naming another developer adds no key."""
    org, name = form.split("/", 1) if "/" in form else ("", form)
    dev = hf_to_dev.get(org.lower(), org).lower()
    name = name.strip().lower()
    keys = {(dev, _token_sig(name))}
    hosted = _BEDROCK_HOSTED_RE.match(name)
    if hosted:
        host = hf_to_dev.get(hosted.group(1), hosted.group(1)).lower()
        if dev in ("", host):
            keys.add((host, _token_sig(hosted.group(2))))
    return frozenset(keys)


# HF `fixed_near_miss` redirects are did-you-mean matches that can map a raw
# EEE string to a different model (size/generation/uploader swap); such a
# redirect must not become a confirmed alias. Blocked by the curated denylist
# (curation/audit_bad_nearmiss.json), a genuine size-token change, or a
# cross-developer org. Version-vs-size (`Yi-1.5-34B`) and MoE active-param
# (`A22B`) tokens are not size changes.
_NM_SIZE_RE = re.compile(r'(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z])', re.I)
_NM_ACTIVE_RE = re.compile(r'(?<![a-z0-9])a\d+(?:\.\d+)?b', re.I)


def _nm_sizes(name: str) -> set[str]:
    return set(_NM_SIZE_RE.findall(_NM_ACTIVE_RE.sub(" ", name.lower())))


def _load_audit_bad_nearmiss() -> frozenset[str]:
    p = resolve_oracle_path("audit_bad_nearmiss.json")
    try:
        return frozenset(json.loads(p.read_text()).get("raws", []))
    except FileNotFoundError:  # pragma: no cover
        return frozenset()


_AUDIT_BAD_NEARMISS = _load_audit_bad_nearmiss()


def _fold_org(org: str, hf_to_dev: dict[str, str]) -> str:
    """Developer identity of an HF org spelling: curated remap, then separators
    and case collapsed, so a same-uploader rename folds equal (`DeepAutoAI` ==
    `DeepAuto-AI`) while a cross-uploader move stays distinct."""
    return re.sub(r"[^a-z0-9]", "", hf_to_dev.get(org.lower(), org.lower()))


def nearmiss_changes_identity(raw: str, fixed: str, hf_to_dev: dict[str, str]) -> str | None:
    """Reason a fixed_near_miss raw->fixed redirect must not be aliased (it
    changes model identity), else None. Signals: audit denylist; genuine size
    change; cross-developer org (per `_fold_org`, so a same-uploader rename is
    not flagged)."""
    if raw in _AUDIT_BAD_NEARMISS:
        return "audit-confirmed wrong redirect"
    rn, fn = raw.split("/", 1)[-1], fixed.split("/", 1)[-1]
    rs, fs = _nm_sizes(rn), _nm_sizes(fn)
    if rs and fs and rs.isdisjoint(fs):
        return f"size change {sorted(rs)}->{sorted(fs)}"
    if "/" in raw and "/" in fixed:
        ro = raw.split("/", 1)[0]
        if ro.lower() != "unknown":
            rd = _fold_org(ro, hf_to_dev)
            fd = _fold_org(fixed.split("/", 1)[0], hf_to_dev)
            if rd != fd:
                return f"cross-dev-org {rd}!={fd}"
    return None
