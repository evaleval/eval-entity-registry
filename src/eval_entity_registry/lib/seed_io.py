"""Shared seed-YAML I/O helpers for the generator/refresh scripts, kept in
the installed package so candidate loading and org-map construction cannot
drift between them."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional

import yaml

# Scalar fields a generated enrich record may donate under its `weak:` map.
# The loader applies them last, filling only fields every full entry left
# empty and core.yaml does not carry (even as null). Shared so the generator
# and the loader agree on the field set.
WEAK_SCALAR_FIELDS = (
    "release_date",
    "open_weights",
    "params_billions",
    "input_modalities",
    "output_modalities",
    "architecture",
)


def safe_load_yaml(text: str):
    """Parse trusted seed YAML with ``CSafeLoader`` when libyaml is available.

    ``yaml.safe_load`` always picks the Python loader; the refresh suite reads
    these files dozens of times and the C loader cuts minutes from it.
    """
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(text, Loader=loader)


def resolve_oracle_path(name: str = "hf_model_id_resolution.json") -> Path:
    """Absolute path to a frozen curation input (the HF oracle JSON by default).

    Prefers the committed copy under ``curation/`` (the only one present in a
    single-repo CI checkout), falling back to the workspace parent for local
    dev. Gate suite and generators both call this so the order cannot drift."""
    repo_root = Path(__file__).resolve().parents[3]
    tracked = repo_root / "curation" / name
    return tracked if tracked.exists() else repo_root.parent / name


EEE_INTAKE_FILE = "eee_model_ids.json"


def load_eee_id_resolutions(oracle_path: Optional[Path] = None) -> dict[str, dict]:
    """Every EEE model id on record with its Hugging Face lookup: the frozen
    oracle, then the ids `scripts/refresh_eee_model_ids.py` has appended to
    the intake file beside it.

    The generators and the gates read the population here, so an id the scan
    records is minted and gated like an oracle id. The oracle wins on a shared
    key: an appended record never changes a pinned one."""
    import json

    oracle_path = oracle_path or resolve_oracle_path()
    merged = dict(json.loads(oracle_path.read_text())["resolutions"])
    intake = oracle_path.with_name(EEE_INTAKE_FILE)
    if intake.exists():
        for raw, record in json.loads(intake.read_text())["resolutions"].items():
            merged.setdefault(raw, record)
    return merged


def load_entries_from_yaml(path: Path) -> list[dict]:
    """Entry list from a seed-model YAML file: a flat list or the
    ``{skip_ids, skip_source_ids, entries}`` dict shape. ``[]`` for a missing file."""
    if not path.exists():
        return []
    raw = safe_load_yaml(path.read_text()) or []
    return (raw.get("entries") if isinstance(raw, dict) else raw) or []


def held_out_ids(core_yaml: Path) -> frozenset[str]:
    """Ids core.yaml drops from the seeded tables (`skip_ids` and
    `skip_source_ids`), lowercased: the Hub does not tell two casings of a
    repo id apart, so neither does a comparison against this set."""
    core = safe_load_yaml(core_yaml.read_text()) if core_yaml.exists() else None
    if not isinstance(core, dict):
        return frozenset()
    dropped = [*(core.get("skip_ids") or []), *(core.get("skip_source_ids") or [])]
    return frozenset(i.lower() for i in dropped if isinstance(i, str))


def build_hf_to_dev_from_orgs_yaml(orgs_path: Path) -> dict[str, str]:
    """HF-org-lowercase -> curated developer slug via the shared
    ``eval_entity_resolver.fold.build_curated_org_map``. The alias tier (not
    just ``hf_org``) is what folds e.g. minimaxai->minimax, ai2->allenai."""
    from eval_entity_resolver.fold import build_curated_org_map

    orgs = safe_load_yaml(orgs_path.read_text()) or [] if orgs_path.exists() else []
    return build_curated_org_map(orgs)


def load_org_allowlist(path: Path) -> set[str]:
    """Org spellings verified as distinct uploaders (`orgs_distinct_allowlist.yaml`)."""
    if not path.exists():
        return set()
    return {x for x in (safe_load_yaml(path.read_text()) or []) if isinstance(x, str)}


def build_org_canonicalizer(
    orgs_seed_path: Path,
    orgs_generated_path: Path,
    hf_true_sources: Iterable[Path],
    all_sources: Iterable[Path],
    distinct: set[str],
) -> Callable[[Optional[str]], Optional[str]]:
    """`canon(org_spelling) -> canonical org id`: the curated developer id,
    else the one community casing the seed uses, else the spelling verbatim,
    honoring the distinct-org allowlist. Real-HF sources are the primary
    casing authority; all sources plus the existing org rows the fallback.

    An org that has a row keeps that row's id. A spelling that arrives later
    in a model source never displaces it, however it sorts and whichever
    source carries it: core.yaml is not rewritten by a refresh, so a flipped
    spelling would leave the org split in two."""
    from eval_entity_resolver.fold import (
        _norm_org_key,
        build_community_casing,
        build_curated_org_map,
        canonicalize_org,
    )

    curated_map = build_curated_org_map(load_entries_from_yaml(orgs_seed_path))
    primary = build_community_casing([
        e.get("org_id") for p in hf_true_sources for e in load_entries_from_yaml(p)
        if isinstance(e.get("org_id"), str)
    ])
    rowed = [
        e["id"] for p in (orgs_seed_path, orgs_generated_path)
        for e in load_entries_from_yaml(p) if isinstance(e.get("id"), str)
    ]
    fallback = build_community_casing(
        [e.get("org_id") for p in all_sources for e in load_entries_from_yaml(p)
         if isinstance(e.get("org_id"), str)]
        + rowed
    )
    community = {**fallback, **primary}
    rowed_by_key: dict[str, set[str]] = {}
    for oid in rowed:
        rowed_by_key.setdefault(_norm_org_key(oid), set()).add(oid)
    for key, spellings in rowed_by_key.items():
        if community.get(key) not in spellings:
            community[key] = sorted(spellings)[0]

    def _canon(org):
        if not isinstance(org, str) or not org:
            return org
        return canonicalize_org(org, curated_map, community, distinct)

    return _canon


HUB_STATS_INDEX_DATASET = "evaleval/entity-registry-data"
HUB_STATS_INDEX_FILE = "hub_stats_index/part-0.parquet"


def load_hub_stats_index(local_path: Path):
    """The published HF id index as a DataFrame (`id`, `downloads`): the local
    fixture, else the dataset copy the cron reads; neither fails loudly so a
    generator never silently mints what is on HF."""
    import pandas as pd

    if local_path.exists():
        return pd.read_parquet(local_path, columns=["id", "downloads"])
    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            repo_id=HUB_STATS_INDEX_DATASET,
            filename=HUB_STATS_INDEX_FILE,
            repo_type="dataset",
        )
    except Exception as exc:
        raise RuntimeError(
            f"hub_stats_index unavailable: no {local_path} and the dataset copy "
            f"({HUB_STATS_INDEX_DATASET}) could not be fetched: {exc}"
        ) from exc
    return pd.read_parquet(local, columns=["id", "downloads"])


def hf_namespace_casing(hf_ids) -> dict[str, str]:
    """Lowercased HF namespace -> the one casing `hf_ids` show for it. A
    namespace seen in several casings is left out: the hub does not settle it."""
    seen: dict[str, set[str]] = {}
    for hf_id in hf_ids:
        if isinstance(hf_id, str) and "/" in hf_id:
            ns = hf_id.split("/", 1)[0]
            if ns:
                seen.setdefault(ns.lower(), set()).add(ns)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def apply_namespace_casing(row: dict, casing: dict[str, str]) -> bool:
    """Give a minted org row the HF namespace casing the hub attests for its id.

    Only `display_name` and `hf_org` change, and only where they are a casing
    of the id, so a curated name is never touched; the id is the join key and
    stays. With no attested casing the stored values stay. Returns whether the
    row changed."""
    oid = row.get("id")
    cased = casing.get(oid.lower()) if isinstance(oid, str) else None
    if not cased:
        return False
    changed = False
    for field in ("display_name", "hf_org"):
        value = row.get(field)
        if isinstance(value, str) and value.lower() == cased.lower() and value != cased:
            row[field] = cased
            changed = True
    return changed
