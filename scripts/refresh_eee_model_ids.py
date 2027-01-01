#!/usr/bin/env python3
"""
Record the EEE model ids that name a Hub repo new to the registry.

The HF generator mints a canonical for each recorded id
(`seed_io.load_eee_id_resolutions`), so an id that enters EEE after the
record was written stays no_match, and reaches evalcards as a bare string
with no developer, metadata or lineage, until it is recorded. This script
reads `model_info.id` from every aggregate record of the datastore, resolves
each `(id, collection)` pair against the seeded tables in fixtures/, asks the
Hub about each id that does not resolve, and appends to
curation/eee_model_ids.json the ones it has a repo for, unless the tables
already answer for that repo or its bare name.

Every other id is counted in the report with the reason and left unresolved
(`eee_intake.why_not_recorded`): it is resolved by a curated alias or entry,
or by the adapter that wrote it.

    default   scan, append the ids that name a new Hub repo, print a report
    --check   scan, write nothing, exit 1 when an id on record does not
              resolve or, given `--before`, when a name that resolved in
              those tables (a scanned id or a seeded alias) no longer reaches
              that model

The scheduled workflow (.github/workflows/refresh-eee-model-ids.yml) runs the
default mode, keeps a copy of the tables, runs the generators and the seed,
then runs `--check --before <copy>` over the same scan file.

Usage:
    LOCAL_MODE=true uv run eval-entity-registry seed --local
    LOCAL_MODE=true uv run python scripts/refresh_eee_model_ids.py --scan-file /tmp/eee_scan.json
    cp -r fixtures /tmp/before
    ... generators, seed ...
    LOCAL_MODE=true uv run python scripts/refresh_eee_model_ids.py --check \
        --scan-file /tmp/eee_scan.json --before /tmp/before
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from eval_entity_registry.lib import eee_intake
from eval_entity_registry.lib.seed_io import (
    EEE_INTAKE_FILE,
    build_hf_to_dev_from_orgs_yaml,
    held_out_ids,
    load_eee_id_resolutions,
    load_hub_stats_index,
    resolve_oracle_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "fixtures"
CORE_YAML = REPO_ROOT / "seed" / "models" / "core.yaml"
ORGS_YAML = REPO_ROOT / "seed" / "orgs.yaml"
INTAKE_PATH = resolve_oracle_path().with_name(EEE_INTAKE_FILE)
HUB_STATS_INDEX_PATH = FIXTURES / "hub_stats_index.parquet"

# Unresolved ids printed in full before the report falls back to a count.
_REPORT_LIMIT = 50


def _load_scan(args) -> dict:
    """The scan named by --scan-file when that file exists, else a fresh one
    (written there when the flag is given, so a later step reads the same
    commit of the datastore)."""
    scan_file = Path(args.scan_file) if args.scan_file else None
    if scan_file is not None and scan_file.exists():
        return json.loads(scan_file.read_text())
    with tempfile.TemporaryDirectory() as workdir:
        sha, ids = eee_intake.scan_datastore(args.repo, args.revision, Path(workdir))
    scan = {"repo": args.repo, "commit": sha, "ids": ids}
    if scan_file is not None:
        scan_file.write_text(json.dumps(scan))
    return scan


def _moved_since(before: Path, resolver, ids: dict[str, list[str]]) -> list[tuple]:
    """`eee_intake.moved_ids` over every name the tables in `before` answered
    for: the scanned pairs and the seeded model aliases."""
    import pandas as pd
    from eval_entity_resolver import Resolver

    names = eee_intake.seeded_alias_pairs(pd.read_parquet(before / "aliases.parquet"))
    for model_id, collections in ids.items():
        names[model_id] = [*names.get(model_id, []), *collections]
    return eee_intake.moved_ids(
        resolver,
        eee_intake.resolve_ids(Resolver.from_parquet(before), names),
        eee_intake.resolve_ids(resolver, names),
    )


def _report_left(left: dict[str, list[str]], ids: dict[str, list[str]], named: dict[str, str]) -> None:
    """Ids left unresolved, by the reason and then by the collections that
    carry them, most ids first. An id in `named` is listed with the model or
    the organisation that already answers for its repo or its owner: each is
    one alias or one entry away."""
    for reason in sorted(left, key=lambda r: (-len(left[r]), r)):
        print(f"  left unresolved, {reason}: {len(left[reason])}")
        by_collection = Counter(c for model_id in left[reason] for c in ids[model_id])
        for collection, count in sorted(by_collection.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
            print(f"    {collection}: {count}")
        for model_id in sorted(m for m in left[reason] if m in named):
            print(f"    {model_id}: {named[model_id]}")


def _live_lookup():
    """`eee_intake.look_up_on_hf`'s `live` callable over the Hub API."""
    from huggingface_hub import HfApi

    from eval_entity_registry.config import settings
    from eval_entity_registry.services.hf_id_verifier import live_repo_lookup

    api = HfApi(token=settings.hf_token or None)
    return lambda model_id: live_repo_lookup(api, model_id, 30.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 1 when an id on record does not resolve")
    parser.add_argument("--before", type=Path,
                        help="with --check: tables seeded before the generators ran; "
                             "exit 1 when a name that resolved there no longer reaches that model")
    parser.add_argument("--repo", default=eee_intake.EEE_REPO,
                        help="git URL or path of the EEE datastore")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--scan-file",
                        help="reuse the scan in this file, or write the fresh one to it")
    args = parser.parse_args(argv)

    from eval_entity_resolver import Resolver

    scan = _load_scan(args)
    ids: dict[str, list[str]] = scan["ids"]
    resolver = Resolver.from_parquet(FIXTURES)
    resolved = eee_intake.resolve_ids(resolver, ids)
    unresolved = eee_intake.unresolved_ids(resolved)
    collections = {c for cs in ids.values() for c in cs}
    on_record = load_eee_id_resolutions()
    held_out = held_out_ids(CORE_YAML)
    print(f"EEE datastore {scan['repo']} @ {scan['commit']}")
    print(f"  model ids: {len(ids)} in {len(collections)} collections")
    print(f"  do not resolve: {len(unresolved)}")

    # A recorded id resolves once the generators have run. One a curator has
    # since dropped in core.yaml is held out on purpose.
    unminted = [
        model_id for model_id in unresolved
        if model_id in on_record
        and not eee_intake.is_held_out(
            model_id, on_record[model_id].get("fixed_hf_model_id"), held_out
        )
    ]

    if args.check:
        print(f"  on record, do not resolve: {len(unminted)}")
        for model_id in unminted[:_REPORT_LIMIT]:
            print(f"    {model_id}  ({', '.join(unresolved[model_id])})")
        if len(unminted) > _REPORT_LIMIT:
            print(f"    ... and {len(unminted) - _REPORT_LIMIT} more")
        moved = _moved_since(args.before, resolver, ids) if args.before else []
        if args.before:
            print(f"  no longer reach the model they resolved to: {len(moved)}")
        for name, source, old, new in moved[:_REPORT_LIMIT]:
            print(f"    {name}  ({source or 'any source'}): {old} -> {new or 'no match'}")
        if len(moved) > _REPORT_LIMIT:
            print(f"    ... and {len(moved) - _REPORT_LIMIT} more")
        return 1 if unminted or moved else 0

    if unminted:
        print(f"  on record, not yet minted by the generators: {len(unminted)}")
    index = load_hub_stats_index(HUB_STATS_INDEX_PATH)
    index_ids = {hf_id.lower(): hf_id for hf_id in index["id"]}
    answers, unanswered = eee_intake.look_up_on_hf(
        [model_id for model_id in unresolved if model_id not in on_record],
        index_ids, _live_lookup(),
    )
    hf_to_dev = build_hf_to_dev_from_orgs_yaml(ORGS_YAML)

    def owner_of(form: str):
        return resolver.resolve(form, "model").canonical_id

    def org_of(name: str):
        hit = resolver.resolve(name, "org")
        return hit.canonical_id if hit.strategy in ("exact", "normalized") else None

    records: dict[str, dict] = {}
    left: dict[str, list[str]] = {}
    named: dict[str, str] = {}
    for model_id, hf_id in answers.items():
        reason = eee_intake.why_not_recorded(
            model_id, hf_id, hf_to_dev, held_out, owner_of, org_of
        )
        if reason is None:
            records[model_id] = eee_intake.intake_record(model_id, hf_id, ids[model_id])
            continue
        left.setdefault(reason, []).append(model_id)
        if reason == eee_intake.NAME_IN_USE:
            named[model_id] = eee_intake.model_already_named(hf_id, owner_of)
        elif reason == eee_intake.OWNER_NAMED:
            named[model_id] = eee_intake.owner_named_otherwise(hf_id, hf_to_dev, org_of)
    added = eee_intake.append_records(INTAKE_PATH, records)
    by_status = Counter(r["resolution_status"] for r in records.values())
    print(f"  recorded in curation/{INTAKE_PATH.name}: {added}")
    for status in sorted(by_status):
        print(f"    {status}: {by_status[status]}")
    if unanswered:
        print(f"  no answer from the Hub, left for the next run: {len(unanswered)}")
    _report_left(left, ids, named)
    return 0


if __name__ == "__main__":
    sys.exit(main())
