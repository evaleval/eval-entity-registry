"""EEE model-id intake: read every model id out of the EEE datastore, find
the ones the registry does not resolve, and record each one that names a Hub
repo new to the registry. `scripts/refresh_eee_model_ids.py` is the command
line over this."""
from __future__ import annotations

import json
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from eval_entity_resolver.fold import _norm_org_key
from eval_entity_resolver.models import looks_like_hf_id

from eval_entity_registry.lib.model_identity import nearmiss_changes_identity

EEE_REPO = "https://huggingface.co/datasets/evaleval/EEE_datastore"

_LFS_POINTER = b"version https://git-lfs"

# An LFS-tracked path must come out of `git archive` as the blob git stores:
# with the filter on, an installed git-lfs would try to download each object.
_GIT = (
    "git",
    "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.process=",
    "-c", "filter.lfs.required=false",
)

# Seconds to wait before asking the Hub again after it gave no answer. The sum
# outlasts the Hub's five-minute rate-limit window.
RETRY_WAITS = (15, 30, 60, 120, 240)

LIVE_WORKERS = 4


class ScanError(RuntimeError):
    """The datastore could not be read in full, so the id list is incomplete."""


def iter_record_ids(tar: tarfile.TarFile) -> Iterator[tuple[str, str]]:
    """`(model id, collection)` for every aggregate record in a tar of the
    datastore's `data/` tree. The collection is the directory under `data/`,
    which is the `source_config` the pipeline resolves the id with. A record
    with no model id yields nothing: it names no model downstream either."""
    for member in tar:
        name = member.name
        if not (member.isfile() and name.startswith("data/") and name.endswith(".json")):
            continue
        body = tar.extractfile(member).read()
        if body.startswith(_LFS_POINTER):
            raise ScanError(f"{name} is a git-lfs pointer, not a record")
        try:
            record = json.loads(body)
        except ValueError as exc:
            raise ScanError(f"{name} is not valid JSON: {exc}") from exc
        model_info = record.get("model_info") if isinstance(record, dict) else None
        model_id = model_info.get("id") if isinstance(model_info, dict) else None
        if isinstance(model_id, str) and model_id.strip():
            yield model_id, name.split("/")[1]


def scan_datastore(repo: str, revision: str, workdir: Path) -> tuple[str, dict[str, list[str]]]:
    """Fetch one commit of the datastore into `workdir` and return its sha with
    `{model id: sorted collections}`. One shallow fetch and one archive stream:
    no checkout, no request per file."""
    bare = Path(workdir) / "eee.git"
    subprocess.run([*_GIT, "init", "-q", "--bare", str(bare)], check=True)
    subprocess.run(
        [*_GIT, "-C", str(bare), "fetch", "-q", "--depth", "1", repo, revision], check=True
    )
    sha = subprocess.run(
        [*_GIT, "-C", str(bare), "rev-parse", "FETCH_HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    seen: dict[str, set[str]] = {}
    archive = subprocess.Popen(
        [*_GIT, "-C", str(bare), "archive", "--format=tar", "FETCH_HEAD", "--", "data"],
        stdout=subprocess.PIPE,
    )
    try:
        with tarfile.open(fileobj=archive.stdout, mode="r|") as tar:
            for model_id, collection in iter_record_ids(tar):
                seen.setdefault(model_id, set()).add(collection)
        # tarfile stops at the end-of-archive marker while git may still be
        # writing the padding after it; closing the pipe under it would kill
        # git and read as a failed archive.
        while archive.stdout.read(1 << 20):
            pass
    except BaseException:
        archive.kill()
        raise
    finally:
        archive.stdout.close()
        code = archive.wait()
    if code != 0:
        raise ScanError(f"git archive of {repo}@{revision} exited {code}")
    return sha, {model_id: sorted(seen[model_id]) for model_id in sorted(seen)}


def resolve_ids(
    resolver, scanned: dict[str, list[Optional[str]]]
) -> dict[str, dict[Optional[str], Optional[str]]]:
    """`{id: {collection: canonical or None}}` for every scanned pair. The
    resolve call is the pipeline's: `(raw id, "model", collection)`."""
    return {
        model_id: {c: resolver.resolve(model_id, "model", c).canonical_id for c in collections}
        for model_id, collections in scanned.items()
    }


def unresolved_ids(resolved: dict[str, dict[str, Optional[str]]]) -> dict[str, list[str]]:
    """Ids of `resolve_ids` that resolve to no model in at least one
    collection they appear in, with those collections."""
    out: dict[str, list[str]] = {}
    for model_id, by_collection in resolved.items():
        missing = [c for c, canonical in by_collection.items() if canonical is None]
        if missing:
            out[model_id] = missing
    return out


def seeded_alias_pairs(aliases) -> dict[str, list[Optional[str]]]:
    """`{raw: [source or None, ...]}` over the model rows of a seeded alias
    table, in `resolve_ids`' input shape: every name the registry answered
    for, beside the ids the datastore carries today."""
    rows = aliases[aliases["entity_type"] == "model"]
    pairs: dict[str, list[Optional[str]]] = {}
    for raw, source in zip(rows["raw_value"], rows["source_config"]):
        source = source if isinstance(source, str) and source else None
        if source not in pairs.setdefault(str(raw), []):
            pairs[str(raw)].append(source)
    return pairs


def moved_ids(
    resolver,
    before: dict[str, dict[Optional[str], Optional[str]]],
    now: dict[str, dict[Optional[str], Optional[str]]],
) -> list[tuple[str, Optional[str], str, Optional[str]]]:
    """`(id, collection, canonical before, canonical now)` for each pair that
    resolved in `before` and does not reach that model in `now`: its results
    would move to another model's page, or to none. A canonical folded into
    another is not a move: its id then resolves, by an exact or normalized
    match, to the canonical the pair now reaches."""
    home: dict[str, Optional[str]] = {}

    def _home(canonical: str) -> Optional[str]:
        if canonical not in home:
            hit = resolver.resolve(canonical, "model")
            home[canonical] = (
                hit.canonical_id if hit.strategy in ("exact", "normalized") else None
            )
        return home[canonical]

    moved = []
    for model_id, by_collection in before.items():
        for collection, old in by_collection.items():
            new = now.get(model_id, {}).get(collection)
            if old is None or new == old or (new is not None and _home(old) == new):
                continue
            moved.append((model_id, collection, old, new))
    return moved


def look_up_on_hf(
    model_ids: Iterable[str],
    index_ids: dict[str, str],
    live: Callable[[str], tuple[str, Optional[str]]],
    *,
    waits: Optional[tuple[int, ...]] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Optional[str]], list[str]]:
    """The Hub's answer for each id: `{id: repo id in HF casing, or None when
    the Hub has no such repo}`, and the ids it gave no answer for.

    `index_ids` is the published hub-stats index keyed by lowercased repo id
    (repo ids are unique case-insensitively, so that match names the repo).
    The index leaves repos out, so an id it lacks is asked of `live`, which
    returns `hf_id_verifier.live_repo_lookup`'s `(outcome, hf_id)`. An
    `unknown` outcome is retried after each of `waits` (`RETRY_WAITS` unless
    given); an id still unanswered is returned as such and never recorded as
    missing. Once one id runs out of retries the rest are asked once, so an
    outage costs one wait schedule."""
    if waits is None:
        waits = RETRY_WAITS
    answers: dict[str, Optional[str]] = {}
    ask: list[str] = []
    for model_id in model_ids:
        if not looks_like_hf_id(model_id):
            answers[model_id] = None
        elif model_id.lower() in index_ids:
            answers[model_id] = index_ids[model_id.lower()]
        else:
            ask.append(model_id)

    stop_waiting = threading.Event()

    def _ask(model_id: str) -> tuple[str, str, Optional[str]]:
        for wait in (*waits, None):
            outcome, hf_id = live(model_id)
            if outcome != "unknown":
                return model_id, outcome, hf_id
            if wait is None or stop_waiting.is_set():
                break
            sleep(wait)
        stop_waiting.set()
        return model_id, "unknown", None

    unanswered: list[str] = []
    with ThreadPoolExecutor(LIVE_WORKERS) as pool:
        for model_id, outcome, hf_id in pool.map(_ask, ask):
            if outcome == "unknown":
                unanswered.append(model_id)
            else:
                answers[model_id] = hf_id if outcome == "found" else None
    return answers, unanswered


NOT_ON_THE_HUB = "not on the Hub"
HELD_OUT = "held out by core.yaml"
ANOTHER_MODEL = "the Hub answers with another model's repo"
NAME_IN_USE = "the repo or its name already resolves to a model"
OWNER_NAMED = "the repo's owner already resolves to another organisation"


def is_held_out(model_id: str, hf_id: Optional[str], held_out: frozenset[str]) -> bool:
    """core.yaml drops `model_id` or the Hub repo `hf_id` (`seed_io.held_out_ids`)."""
    return model_id.lower() in held_out or (hf_id or "").lower() in held_out


def model_already_named(hf_id: str, owner_of: Callable[[str], Optional[str]]) -> Optional[str]:
    """The canonical the tables already resolve Hub repo `hf_id`, or its name
    without the owner, to. `owner_of` is the resolver over those tables."""
    return owner_of(hf_id) or owner_of(hf_id.rpartition("/")[2])


def owner_named_otherwise(
    hf_id: str, hf_to_dev: dict[str, str], org_of: Callable[[str], Optional[str]]
) -> Optional[str]:
    """The organisation the tables already resolve the owner of Hub repo
    `hf_id` to, when it is not the one the generators give the repo: its
    curated developer (`hf_to_dev`), else the owner itself. `org_of` is the
    resolver's exact or normalized answer over those tables."""
    owner = hf_id.partition("/")[0]
    named = org_of(owner)
    given = hf_to_dev.get(owner.lower(), owner)
    if named is None or _norm_org_key(named) == _norm_org_key(given):
        return None
    return named


def why_not_recorded(
    model_id: str,
    hf_id: Optional[str],
    hf_to_dev: dict[str, str],
    held_out: frozenset[str],
    owner_of: Callable[[str], Optional[str]],
    org_of: Callable[[str], Optional[str]],
) -> Optional[str]:
    """None when `model_id` names a Hub repo that is new to the registry, else
    the reason the id is left unresolved.

    An id is recorded only with a repo the Hub confirms: the repo's owner is
    its developer and the repo is its entry. An id with no repo is a string
    some adapter wrote, and the text before its slash is that adapter's guess
    at a developer, so minting it would assert a model and a developer no one
    has checked. A redirect to a repo of another size or another developer
    (`nearmiss_changes_identity`) confirms that repo, not this id. An id or a
    repo core.yaml drops is a curator's decision. A repo the tables already
    answer for, by its id or by its bare name, is an existing entry's second
    name, its re-upload or its namesake: minting it would add a duplicate or
    take that name from the entry, and which it is needs a curator. A repo
    whose owner the tables already resolve to another organisation would be
    minted under a second organisation for that developer: its owner is one
    alias in `seed/orgs.yaml` away from the curated one."""
    if hf_id is None:
        return NOT_ON_THE_HUB
    if is_held_out(model_id, hf_id, held_out):
        return HELD_OUT
    if hf_id != model_id and nearmiss_changes_identity(model_id, hf_id, hf_to_dev):
        return ANOTHER_MODEL
    if model_already_named(hf_id, owner_of):
        return NAME_IN_USE
    if owner_named_otherwise(hf_id, hf_to_dev, org_of):
        return OWNER_NAMED
    return None


def intake_record(model_id: str, hf_id: str, first_seen_in: list[str]) -> dict:
    """One record in the frozen oracle's schema, so every reader of that file
    reads this one alike. `hf_id` is the Hub repo that answers for the id and
    `first_seen_in` the collections that carried the id when it was recorded."""
    if hf_id == model_id:
        check, reason, status = "found_exact", "hf_exact_repo_exists", "fixed_exact"
    else:
        check, reason, status = (
            "resolved_to_different_id_failure",
            "hf_resolved_to_different_id",
            "fixed_near_miss",
        )
    return {
        "first_seen_in": first_seen_in,
        "fixed_hf_model_id": hf_id,
        "hf_check_status": check,
        "model_id": model_id,
        "reason": reason,
        "resolution_status": status,
        "resolved_hf_id": hf_id,
        "url": f"https://huggingface.co/{model_id}",
    }


_POLICY = {
    "append_only": (
        "scripts/refresh_eee_model_ids.py adds a record the first time an EEE "
        "model id does not resolve and names a Hub repo new to the registry, "
        "and never rewrites one. An id that leaves EEE keeps its record, so "
        "its canonical keeps resolving."
    ),
    "fixed_exact": "The Hub has a repo with exactly this id.",
    "fixed_near_miss": (
        "The Hub answers this id with another repo id of the same model: a "
        "casing difference or a rename by the same developer."
    ),
}


def append_records(path: Path, records: dict[str, dict]) -> int:
    """Add `records` to the intake file at `path` and return how many were new.
    A key already in the file keeps its stored record."""
    doc = json.loads(path.read_text()) if path.exists() else {"resolutions": {}}
    stored = doc["resolutions"]
    added = 0
    for model_id, record in records.items():
        if model_id not in stored:
            stored[model_id] = record
            added += 1
    if added or not path.exists():
        out = {"policy": _POLICY, "resolutions": {k: stored[k] for k in sorted(stored)}}
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return added
