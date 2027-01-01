"""Read-only access to the canonical entity tables, used by the resolver to
enrich a match with metadata and hierarchy. Mirrors `AliasStore`: parquet/HF
loading with an empty-table fallback. Writes are a service-side concern."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Parquet filenames per entity type (registry fixtures / HF dataset naming).
_TABLES = {
    "model": "canonical_models",
    "benchmark": "canonical_benchmarks",
    "metric": "canonical_metrics",
    "harness": "eval_harnesses",
    "org": "canonical_orgs",
    "family": "canonical_families",
    "composite": "canonical_composites",
    "inference_platform": "canonical_inference_platforms",
}

# Scalar parent column for non-model types; models carry a typed `parents`
# JSON list instead (`decode_parents`).
_PARENT_FIELD = {
    "benchmark": "parent_benchmark_id",
    "org": "parent_org_id",
}


# ---------------------------------------------------------------------------
# Helpers (pure; the service wrapper imports these)
# ---------------------------------------------------------------------------

def _is_na(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _na_to_none(value: Any) -> Any:
    return None if _is_na(value) else value


def _is_list_like(value: Any) -> bool:
    """A list or a pyarrow/numpy array of values, not a scalar or a string."""
    return hasattr(value, "__iter__") and not isinstance(value, (str, bytes, dict))


def _safe_json_load(s: str, default: Any = None) -> Any:
    """`json.loads` that returns `default` on any decode/type error."""
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return default


def _parse_eval_name_layout(layout: Any) -> Optional[int]:
    """`source.benchmark` → 0, `source.category.benchmark` → 1, …; None for
    anything that is not a dotted token list starting with `source` and
    ending with `benchmark`."""
    if not isinstance(layout, str):
        return None
    tokens = [t.strip() for t in layout.split(".")]
    if len(tokens) < 2 or tokens[0] != "source" or tokens[-1] != "benchmark":
        return None
    if any(not t for t in tokens[1:-1]):
        return None
    return len(tokens) - 2


def _layout_owner_segments(layout: str) -> int:
    """1 when the grouping segment right before the benchmark is declared
    `owner` (`source.owner.benchmark`), else 0."""
    return int(layout.split(".")[-2].strip() == "owner")


def _hf_repo_id_of(ent: Optional[dict], canonical_id: Optional[str]) -> Optional[str]:
    """The model's HF repo id when the registry can ATTEST it, else None.

    Attested = HF oracle provenance (`resolution_source == "hf"`) or hub-stats
    confirmation of that exact id (`metadata.hf_id == canonical_id`); a shadow
    slug whose `metadata.hf_id` names a DIFFERENT repo is excluded. None means
    "not attested", not "not on HF": a non-null value is reliable, a null is not
    a negative claim."""
    if not ent or not canonical_id:
        return None
    if _na_to_none(ent.get("resolution_source")) == "hf":
        return canonical_id
    md = _na_to_none(ent.get("metadata"))
    if isinstance(md, str) and md.strip():
        # metadata is free-form JSON and may parse to a non-dict.
        md_obj = _safe_json_load(md, {})
        if isinstance(md_obj, dict) and md_obj.get("hf_id") == canonical_id:
            return canonical_id
    return None


def decode_parents(value) -> list[dict]:
    """Decode `canonical_models.parents` (JSON list of edges); accepts NA, None,
    empty strings and pre-decoded lists, returning [] for anything unparseable."""
    if _is_na(value) or value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s or s in ("[]", "null"):
            return []
        decoded = _safe_json_load(s, default=[])
        return list(decoded) if isinstance(decoded, list) else []
    return []


def variant_parent_id(parents: list[dict]) -> Optional[str]:
    """Id of the first `variant` edge in a parents list, or None."""
    for edge in parents:
        if isinstance(edge, dict) and edge.get("relationship") == "variant":
            pid = edge.get("id")
            if pid:
                return pid
    return None


# Hub pipeline tags of a model whose output is generated text.
_TEXT_GENERATING_PIPELINES = frozenset({
    "text-generation", "text2text-generation", "image-text-to-text",
    "video-text-to-text", "audio-text-to-text", "image-to-text", "any-to-any",
})
# Hub pipeline tags of a model whose output is an image, a video, audio or a
# 3D asset. Every other tag says nothing either way: a chat model can carry
# `feature-extraction`, `translation` or `question-answering` on the Hub, and
# `audio-to-audio` covers speech-to-speech language models.
_NON_TEXT_PIPELINES = frozenset({
    "text-to-image", "image-to-image", "image-text-to-image",
    "unconditional-image-generation",
    "text-to-video", "image-to-video", "image-text-to-video", "video-to-video",
    "text-to-speech", "text-to-audio",
    "text-to-3d", "image-to-3d",
})
# Curated tags of a model whose output is an image.
_NON_TEXT_TAGS = frozenset({"image-gen", "diffusion"})


def _json_field(entity: dict, key: str) -> Any:
    """A JSON-encoded column decoded, or None; a pre-decoded value as is."""
    value = entity.get(key)
    return _safe_json_load(value) if isinstance(value, str) else value


def _row_generates_text(entity: dict) -> Optional[bool]:
    """Whether one canonical model row says its model generates text, or
    None when the row does not say. Most specific statement first: the
    output modalities, then the Hub pipeline tag, then the curated tags."""
    modalities = _json_field(entity, "output_modalities")
    if _is_list_like(modalities) and len(modalities):
        return "text" in list(modalities)
    metadata = _json_field(entity, "metadata")
    pipeline_tag = metadata.get("pipeline_tag") if isinstance(metadata, dict) else None
    if pipeline_tag in _TEXT_GENERATING_PIPELINES:
        return True
    if pipeline_tag in _NON_TEXT_PIPELINES:
        return False
    tags = _json_field(entity, "tags")
    if _is_list_like(tags) and _NON_TEXT_TAGS.intersection(tags):
        return False
    return None


def _kwarg_for(entity_type: str) -> str:
    """Constructor kwarg for an entity_type (English plurals, so no `<type>s_df`
    rule: `harnesses_df`, `families_df`)."""
    return {
        "model": "models_df",
        "benchmark": "benchmarks_df",
        "metric": "metrics_df",
        "harness": "harnesses_df",
        "org": "orgs_df",
        "family": "families_df",
        "composite": "composites_df",
        "inference_platform": "inference_platforms_df",
    }[entity_type]


# ---------------------------------------------------------------------------
# CanonicalStore
# ---------------------------------------------------------------------------

class CanonicalStore:
    """One DataFrame per entity type with O(1) `lookup(entity_type, id)`.
    Empty tables are valid; `lookup` returns None."""

    def __init__(
        self,
        models_df: Optional[pd.DataFrame] = None,
        benchmarks_df: Optional[pd.DataFrame] = None,
        metrics_df: Optional[pd.DataFrame] = None,
        harnesses_df: Optional[pd.DataFrame] = None,
        orgs_df: Optional[pd.DataFrame] = None,
        families_df: Optional[pd.DataFrame] = None,
        composites_df: Optional[pd.DataFrame] = None,
        inference_platforms_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self._tables: dict[str, pd.DataFrame] = {
            "model": models_df if models_df is not None else pd.DataFrame(),
            "benchmark": benchmarks_df if benchmarks_df is not None else pd.DataFrame(),
            "metric": metrics_df if metrics_df is not None else pd.DataFrame(),
            "harness": harnesses_df if harnesses_df is not None else pd.DataFrame(),
            "org": orgs_df if orgs_df is not None else pd.DataFrame(),
            "family": families_df if families_df is not None else pd.DataFrame(),
            "composite": composites_df if composites_df is not None else pd.DataFrame(),
            "inference_platform": (
                inference_platforms_df if inference_platforms_df is not None else pd.DataFrame()
            ),
        }
        self._host_token_platforms: Optional[dict[str, str]] = None
        self._index: dict[str, dict[str, dict]] = {}
        # benchmark_id → family_id, built lazily from canonical_families.
        self._benchmark_to_family: Optional[dict[str, str]] = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_parquet(cls, path: str | Path) -> "CanonicalStore":
        """Load every `_TABLES` entry from `<path>/<table>.parquet`; missing or
        unreadable files become empty tables."""
        p = Path(path)
        kwargs: dict[str, pd.DataFrame] = {}
        for entity_type, fname in _TABLES.items():
            file = p / f"{fname}.parquet"
            if not file.exists():
                logger.info(
                    "CanonicalStore.from_parquet: %s not found; using empty table",
                    file,
                )
                continue
            try:
                df = pd.read_parquet(file)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "CanonicalStore.from_parquet: failed to read %s (%s: %s); "
                    "falling back to empty table",
                    file, type(exc).__name__, exc,
                )
                continue
            kwargs[_kwarg_for(entity_type)] = df
        return cls(**kwargs)

    @classmethod
    def from_hf(cls, repo_id: str) -> "CanonicalStore":
        """Load every `_TABLES` entry from `<table>/part-0.parquet` in a HF
        Dataset repo; missing tables become empty tables."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )

        kwargs: dict[str, pd.DataFrame] = {}
        for entity_type, fname in _TABLES.items():
            try:
                local = hf_hub_download(
                    repo_id=repo_id,
                    filename=f"{fname}/part-0.parquet",
                    repo_type="dataset",
                )
                df = pd.read_parquet(local)
            except (
                RepositoryNotFoundError,
                EntryNotFoundError,
                HfHubHTTPError,
                FileNotFoundError,
                OSError,
                ValueError,
            ) as exc:
                logger.warning(
                    "CanonicalStore.from_hf: failed to load %s from %r (%s: %s); "
                    "using empty table",
                    fname, repo_id, type(exc).__name__, exc,
                )
                continue
            kwargs[_kwarg_for(entity_type)] = df
        return cls(**kwargs)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def _ensure_index(self, entity_type: str) -> dict[str, dict]:
        if entity_type in self._index:
            return self._index[entity_type]
        df = self._tables.get(entity_type)
        idx: dict[str, dict] = {}
        if df is not None and not df.empty and "id" in df.columns:
            for _, row in df.iterrows():
                cid = row["id"]
                if isinstance(cid, str):
                    idx[cid] = {k: _na_to_none(v) for k, v in row.items()}
        self._index[entity_type] = idx
        return idx

    def lookup(self, entity_type: str, canonical_id: str) -> Optional[dict]:
        """The canonical row as a dict (NaN coerced to None), or None."""
        if not canonical_id:
            return None
        return self._ensure_index(entity_type).get(canonical_id)

    def host_token_platforms(self) -> dict[str, str]:
        """Lowercased host-token spelling (`together/`, `-bedrock`) →
        `canonical_inference_platforms.id`, inverted from the table's
        `aliases`. Empty when the store carries no platform table."""
        if self._host_token_platforms is None:
            mapping: dict[str, str] = {}
            for platform_id, row in self._ensure_index("inference_platform").items():
                aliases = row.get("aliases")
                if isinstance(aliases, str):
                    aliases = _safe_json_load(aliases, default=[])
                if _is_list_like(aliases):
                    for alias in aliases:
                        if isinstance(alias, str) and alias:
                            mapping[alias.lower()] = platform_id
            self._host_token_platforms = mapping
        return self._host_token_platforms

    def platform_developer_org(self, platform_id: str) -> Optional[str]:
        """The developer org that operates `platform_id`, from the platform
        row's `canonical_org`, or None for a platform that only serves other
        developers' models. A platform and a developer are separate entities;
        this column is the one declared link between them."""
        row = self._ensure_index("inference_platform").get(platform_id) or {}
        org = _na_to_none(row.get("canonical_org"))
        return org if isinstance(org, str) and org else None

    def require_host_token_platforms(self, origin: str) -> None:
        """Refuse a registry snapshot that cannot attribute any host token.
        Without this every `inference_platform` resolves to None and nothing
        downstream can tell that from a model served by no platform."""
        if not self.host_token_platforms():
            raise ValueError(
                f"registry snapshot at {origin} has no host tokens in "
                "canonical_inference_platforms (table missing, empty, or "
                "without aliases); inference_platform cannot be resolved"
            )

    def eval_name_layout(self, source_config: str) -> Optional[int]:
        """The declared dotted-`evaluation_name` layout of `source_config`,
        read from `metadata.eval_name_layout` of the composite that lists it:
        `source.benchmark` or `source.<namespace>.…benchmark`. Returns the
        number of grouping segments between the source segment and the
        benchmark (0 for `source.benchmark`), or None when the source
        declares no layout — callers must then not strip anything."""
        layout = self._eval_name_layout_of(source_config)
        return layout[0] if layout else None

    def eval_name_owner_segments(self, source_config: str) -> int:
        """How many of `eval_name_layout`'s grouping segments are the
        benchmark's owner (`source.owner.benchmark`): an account a benchmark
        name is only unique within, so it stays in the spelling of a
        benchmark the registry does not know. 0 for a source with no layout."""
        layout = self._eval_name_layout_of(source_config)
        return layout[1] if layout else 0

    def _eval_name_layout_of(self, source_config: str) -> Optional[tuple[int, int]]:
        """`(grouping segments, owner segments)` declared for `source_config`."""
        from eval_entity_resolver.normalization import normalize

        cached = getattr(self, "_eval_name_layout_by_config", None)
        if cached is None:
            cached = {}

            def _json(value: Any) -> Any:
                return _safe_json_load(value) if isinstance(value, str) else value

            for row in self._ensure_index("composite").values():
                meta = _json(row.get("metadata"))
                layout = meta.get("eval_name_layout") if isinstance(meta, dict) else None
                depth = _parse_eval_name_layout(layout)
                if depth is None:
                    continue
                for member in _json(row.get("source_configs")) or []:
                    config = member.get("config") if isinstance(member, dict) else member
                    if isinstance(config, str) and config:
                        cached[normalize(config)] = (depth, _layout_owner_segments(layout))
            self._eval_name_layout_by_config = cached
        return cached.get(normalize(source_config))

    @property
    def org_dev_map(self) -> dict[str, str]:
        """HF-namespace -> developer-org map: `_ORG_ALIASES` unioned with the
        loaded `canonical_orgs` (`id` / `hf_org` / `aliases`). Cached."""
        cached = getattr(self, "_org_dev_map", None)
        if cached is not None:
            return cached
        from eval_entity_resolver.fold import build_curated_org_map

        df = self._tables.get("org")
        records: list[dict] = []
        if df is not None and not df.empty:
            for rec in df.to_dict("records"):
                rec = {k: _na_to_none(v) for k, v in rec.items()}
                # `aliases` is a JSON-encoded VARCHAR in the parquet tables.
                al = rec.get("aliases")
                if isinstance(al, str):
                    rec["aliases"] = _safe_json_load(al, default=[])
                records.append(rec)
        self._org_dev_map = build_curated_org_map(records)
        return self._org_dev_map

    # ------------------------------------------------------------------
    # Enrichment (pure functions of the loaded tables)
    # ------------------------------------------------------------------

    def benchmark_family_enrichment(
        self, benchmark_id: Optional[str]
    ) -> dict:
        """Family/category fields for a matched benchmark.

          - `family_key`: id of the canonical_families row listing
            `benchmark_id` (a slice inherits its parent's family); falls back
            to the parent-walk terminus, i.e. `benchmark_id` itself for a
            singleton.
          - `category`: the family's curated category, or None.
          - `composite_keys`: always [] here; which composites a benchmark
            appears in is a fact only the producer's view layer has.
        """
        if not benchmark_id:
            return {"family_key": None, "category": None, "composite_keys": []}

        if self._benchmark_to_family is None:
            self._benchmark_to_family = self._build_benchmark_to_family_index()

        family_key = self._benchmark_to_family.get(benchmark_id)

        if family_key is None:
            visited: set[str] = {benchmark_id}
            cur = benchmark_id
            while True:
                bench_row = self.lookup("benchmark", cur)
                if bench_row is None:
                    break
                parent = _na_to_none(bench_row.get("parent_benchmark_id"))
                if not parent or parent == cur or parent in visited:
                    break
                visited.add(parent)
                cur = parent
                fam = self._benchmark_to_family.get(parent)
                if fam:
                    family_key = fam
                    break
            if family_key is None:
                family_key = cur

        family_row = self.lookup("family", family_key)
        category = (
            _na_to_none(family_row.get("category"))
            if family_row is not None
            else None
        )
        return {
            "family_key": family_key,
            "category": category,
            "composite_keys": [],
        }

    # ------------------------------------------------------------------
    # Hierarchy: ancestry + typed resolution_detail
    # ------------------------------------------------------------------

    def _family_to_composite(self, family_id: Optional[str]) -> Optional[str]:
        """The family's first `composite_keys` entry, else the first composite
        whose `family_id` points back at it; None for a root family."""
        if not family_id:
            return None
        family_row = self.lookup("family", family_id)
        if family_row is not None:
            keys = family_row.get("composite_keys")
            if isinstance(keys, str):
                keys = _safe_json_load(keys, default=[])
            if isinstance(keys, list):
                for k in keys:
                    if isinstance(k, str) and k:
                        return k
        comp_df = self._tables.get("composite")
        if comp_df is not None and not comp_df.empty and "family_id" in comp_df.columns:
            hit = comp_df[comp_df["family_id"] == family_id]
            if not hit.empty:
                cid = hit.iloc[0].get("id")
                if isinstance(cid, str):
                    return cid
        return None

    def compute_ancestry(
        self, entity_type: str, canonical_id: Optional[str],
        matched_entity: Optional[dict] = None,
    ) -> list[dict]:
        """Ordered `[{canonical_id, level}]` from the matched entity's immediate
        parent up to the root; `[]` for a root.

        - model: group (when != leaf) then family (when distinct from both).
        - benchmark: family (when != self) then that family's composite.
        - family: its composite.
        - composite/metric/harness/org: [].
        """
        if not canonical_id:
            return []
        out: list[dict] = []
        if entity_type == "model":
            ent = matched_entity if matched_entity is not None else self.lookup("model", canonical_id)
            if not ent:
                return []
            group = _na_to_none(ent.get("model_group_id"))
            family = _na_to_none(ent.get("model_family_id"))
            if group and group != canonical_id:
                out.append({"canonical_id": group, "level": "group"})
            if family and family != canonical_id and family != group:
                out.append({"canonical_id": family, "level": "family"})
            return out
        if entity_type == "benchmark":
            fam = self.benchmark_family_enrichment(canonical_id)
            family_key = fam.get("family_key")
            if family_key and family_key != canonical_id:
                out.append({"canonical_id": family_key, "level": "family"})
            composite = self._family_to_composite(family_key)
            if composite and composite != canonical_id:
                out.append({"canonical_id": composite, "level": "composite"})
            return out
        if entity_type == "family":
            composite = self._family_to_composite(canonical_id)
            if composite and composite != canonical_id:
                out.append({"canonical_id": composite, "level": "composite"})
            return out
        return out

    def resolution_detail(
        self, entity_type: str, canonical_id: Optional[str],
        raw_value: Optional[str] = None,
        matched_entity: Optional[dict] = None,
    ) -> dict:
        """Typed resolution-detail sub-object keyed by entity_type.

        - model:     {"granularity": variant|group|family,
                      "hf_repo_id": str|None (see `_hf_repo_id_of`)}
        - benchmark: {"level": composite|family|benchmark|slice,
                      "matched_subset": str|None}
        - harness:   {} here; the resolver fills {harness_version_stripped,
                     bare_name, bare_tier} on a version-stripped match.
        - others:    {}
        """
        if entity_type == "model":
            ent = matched_entity if matched_entity is not None else self.lookup("model", canonical_id)
            gran = _na_to_none((ent or {}).get("resolution_granularity")) if ent else None
            return {"granularity": gran, "hf_repo_id": _hf_repo_id_of(ent, canonical_id)}
        if entity_type == "benchmark":
            ent = matched_entity if matched_entity is not None else self.lookup("benchmark", canonical_id)
            level = "benchmark"
            matched_subset: Optional[str] = None
            if ent:
                parent = _na_to_none(ent.get("parent_benchmark_id"))
                if parent and parent != canonical_id:
                    level = "slice"
            # An alias-fold match (`Anatomy` -> mmlu) carries the raw value
            # through so downstream can map it to the folded subset.
            if raw_value and canonical_id and raw_value.strip().lower() != canonical_id.lower():
                matched_subset = raw_value
            return {"level": level, "matched_subset": matched_subset}
        return {}

    def _build_benchmark_to_family_index(self) -> dict[str, str]:
        """benchmark_id → family_id from canonical_families; empty when the
        table is absent so benchmarks still resolve without family ancestry."""
        out: dict[str, str] = {}
        df = self._tables.get("family")
        if df is None or df.empty or "id" not in df.columns:
            return out
        for _, row in df.iterrows():
            family_id = row.get("id")
            if not isinstance(family_id, str):
                continue
            raw = row.get("benchmark_ids")
            if _is_na(raw) or raw is None:
                continue
            if isinstance(raw, list):
                items = raw
            elif isinstance(raw, str):
                s = raw.strip()
                if not s or s in ("[]", "null"):
                    continue
                items = _safe_json_load(s, default=[])
            else:
                continue
            for bid in items:
                if isinstance(bid, str):
                    # Seed validation rejects multi-family benchmarks, so
                    # first-write-wins is safe.
                    out.setdefault(bid, family_id)
        return out

    def parent_canonical_id(
        self, entity_type: str, entity: Optional[dict]
    ) -> Optional[str]:
        """Immediate parent id: the first `variant` edge for models, the
        `parent_*_id` column for benchmarks/orgs."""
        if not entity:
            return None
        if entity_type == "model":
            return variant_parent_id(decode_parents(entity.get("parents")))
        field = _PARENT_FIELD.get(entity_type)
        if not field:
            return None
        return _na_to_none(entity.get(field))

    def model_generates_text(self, entity: Optional[dict]) -> Optional[bool]:
        """Whether the registry says this model generates text: True, False,
        or None when it does not say. Read off the model's own row, then off
        its group root, which is the same model in another version,
        precision or mode."""
        if not entity:
            return None
        own = _row_generates_text(entity)
        if own is not None:
            return own
        group_id = _na_to_none(entity.get("model_group_id"))
        if not group_id or group_id == entity.get("id"):
            return None
        root = self.lookup("model", group_id)
        return _row_generates_text(root) if root else None

    def model_metadata_fields(
        self, matched_canonical_id: str, matched_entity: Optional[dict]
    ) -> dict:
        """Model-specific response fields.

        `canonical_id` is the matched LEAF (snapshot, precision and mode all
        distinct); `resolved_leaf_id` equals it (compat). `model_group_id` is
        group membership, a total partition, so it is always set: the group
        root, or the leaf itself for a singleton. The deprecated `root_model_id`
        keeps null-at-root semantics: the group root only when the leaf
        collapses into a larger group, else None. Lineage and metadata fields
        are read off the leaf row, where seed time materialised them."""
        if not matched_entity:
            return {
                "canonical_id": matched_canonical_id,
                "resolved_leaf_id": matched_canonical_id,
                "root_model_id": None,
                "lineage_origin_org_id": None,
                "model_group_id": None,
                "model_family_id": None,
                "lineage_origin_model_id": None,
                "lineage_origin_model_org_id": None,
                "resolution_source": None,
                "resolution_granularity": None,
                "parents": None,
                "open_weights": None,
                "release_date": None,
                "params_billions": None,
            }

        group_id = _na_to_none(matched_entity.get("model_group_id"))
        leaf_id = matched_canonical_id
        parents_decoded = decode_parents(matched_entity.get("parents")) or None
        leaf_family = _na_to_none(matched_entity.get("model_family_id"))
        leaf_lineage_model = _na_to_none(matched_entity.get("lineage_origin_model_id"))
        leaf_lineage_org = _na_to_none(matched_entity.get("lineage_origin_model_org_id"))

        collapses = group_id is not None and group_id != leaf_id
        return {
            "canonical_id": leaf_id,
            "resolved_leaf_id": leaf_id,
            "root_model_id": group_id if collapses else None,
            "lineage_origin_org_id": leaf_lineage_org,
            "model_group_id": group_id,
            "model_family_id": leaf_family,
            "lineage_origin_model_id": leaf_lineage_model,
            "lineage_origin_model_org_id": leaf_lineage_org,
            "resolution_source": _na_to_none(matched_entity.get("resolution_source")),
            "resolution_granularity": _na_to_none(matched_entity.get("resolution_granularity")),
            "parents": parents_decoded,
            "open_weights": _na_to_none(matched_entity.get("open_weights")),
            "release_date": _na_to_none(matched_entity.get("release_date")),
            "params_billions": _na_to_none(matched_entity.get("params_billions")),
        }
