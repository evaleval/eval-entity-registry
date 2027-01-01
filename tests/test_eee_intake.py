"""EEE model-id intake (`lib/eee_intake.py`, `scripts/refresh_eee_model_ids.py`):
the scan reads every record or fails, an id is recorded once and only when it
names a Hub repo new to the registry, and `--check` refuses tables in which a
recorded id does not resolve or a name moved. The datastore is a git
repository built in a temp dir; the Hub is a stub."""
from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml

from conftest import load_script_module
from eval_entity_registry.lib import eee_intake
from eval_entity_registry.lib.seed_io import EEE_INTAKE_FILE, load_eee_id_resolutions


def _record(model_id) -> bytes:
    return json.dumps({"model_info": {"id": model_id}, "evaluation_results": []}).encode()


def _tar(files: dict[str, bytes]) -> tarfile.TarFile:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, body in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    buf.seek(0)
    return tarfile.open(fileobj=buf, mode="r|")


def _datastore(root, files: dict[str, bytes]) -> str:
    """A git repository holding `files`, standing in for the EEE datastore."""
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "records"], check=True)
    return str(root)


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def test_scan_reads_each_record_id_with_its_collections(tmp_path):
    repo = _datastore(tmp_path / "eee", {
        "data/arena/openai/gpt-x/a.json": _record("openai/gpt-x"),
        "data/helm_lite/openai/gpt-x/b.json": _record("openai/gpt-x"),
        "data/arena/acme/new-model/c.json": _record("acme/new-model"),
        # Not aggregate records: outside data/, or not .json.
        "data/arena/acme/new-model/c_samples.jsonl": _record("ignored/samples"),
        "flat/index.json": _record("ignored/index"),
    })
    (tmp_path / "work").mkdir()
    sha, ids = eee_intake.scan_datastore(repo, "main", tmp_path / "work")
    assert len(sha) == 40
    assert ids == {
        "acme/new-model": ["arena"],
        "openai/gpt-x": ["arena", "helm_lite"],
    }


def test_scan_yields_nothing_for_a_record_without_a_model_id():
    tar = _tar({
        "data/arena/a.json": json.dumps({"model_info": {}}).encode(),
        "data/arena/b.json": json.dumps({"model_info": {"id": "  "}}).encode(),
        "data/arena/c.json": json.dumps(["not", "a", "record"]).encode(),
        "data/arena/d.json": _record("acme/kept"),
    })
    assert list(eee_intake.iter_record_ids(tar)) == [("acme/kept", "arena")]


def test_scan_refuses_an_lfs_pointer():
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n"
    tar = _tar({"data/arena/a.json": pointer})
    with pytest.raises(eee_intake.ScanError, match="git-lfs pointer"):
        list(eee_intake.iter_record_ids(tar))


def test_scan_refuses_a_record_that_is_not_json():
    tar = _tar({"data/arena/a.json": b'{"model_info": {"id": "acme/x"'})
    with pytest.raises(eee_intake.ScanError, match="not valid JSON"):
        list(eee_intake.iter_record_ids(tar))


def test_scan_refuses_a_revision_the_datastore_lacks(tmp_path):
    repo = _datastore(tmp_path / "eee", {"data/arena/a.json": _record("acme/x")})
    (tmp_path / "work").mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        eee_intake.scan_datastore(repo, "no-such-branch", tmp_path / "work")


# ---------------------------------------------------------------------------
# Which ids do not resolve
# ---------------------------------------------------------------------------
class _Hit:
    def __init__(self, canonical_id):
        self.canonical_id = canonical_id
        self.strategy = "exact" if canonical_id else "no_match"


class _Resolver:
    """Resolves `known` everywhere and `scoped` only under its collection;
    `orgs` maps an organisation's name to its id."""

    def __init__(self, known, scoped=(), orgs=None):
        self.known, self.scoped, self.orgs = set(known), set(scoped), dict(orgs or {})

    def resolve(self, raw, entity_type, source_config=None):
        if entity_type == "org":
            return _Hit(self.orgs.get(raw))
        assert entity_type == "model"
        hit = raw in self.known or (raw, source_config) in self.scoped
        return _Hit(raw if hit else None)


def test_unresolved_ids_lists_an_id_with_the_collections_it_fails_in():
    scanned = {
        "openai/gpt-x": ["arena", "helm_lite"],
        "acme/new-model": ["arena"],
        "acme/scoped": ["arena", "helm_lite"],
    }
    resolver = _Resolver(known={"openai/gpt-x"}, scoped={("acme/scoped", "arena")})
    resolved = eee_intake.resolve_ids(resolver, scanned)
    assert resolved["acme/scoped"] == {"arena": "acme/scoped", "helm_lite": None}
    assert eee_intake.unresolved_ids(resolved) == {
        "acme/new-model": ["arena"],
        "acme/scoped": ["helm_lite"],
    }


class _Table:
    """Resolves each key of `aliases` to its value, exactly."""

    def __init__(self, aliases):
        self.aliases = aliases

    def resolve(self, raw, entity_type, source_config=None):
        return _Hit(self.aliases.get(raw))


def test_moved_ids_reports_a_pair_that_reaches_another_model():
    before = {
        "gpt-x": {"arena": "openai/gpt-x"},
        "Model B": {"arena": "acme/model-b", "hle": "acme/model-b"},
        "draft-c": {"arena": "draft-c"},
        "acme/was-unresolved": {"arena": None},
        "acme/now-unresolved": {"arena": "acme/now-unresolved"},
    }
    now = {
        "gpt-x": {"arena": "openai/gpt-x"},                       # unchanged
        "Model B": {"arena": "other/model-b", "hle": "acme/model-b"},  # taken by another model
        "draft-c": {"arena": "acme/Model-C"},                     # draft-c folded into it
        "acme/was-unresolved": {"arena": "acme/was-unresolved"},  # newly resolved
        "acme/now-unresolved": {"arena": None},                   # lost
    }
    # `draft-c` is now an alias of acme/Model-C; acme/model-b still stands.
    resolver = _Table({"draft-c": "acme/Model-C", "acme/model-b": "acme/model-b"})
    assert eee_intake.moved_ids(resolver, before, now) == [
        ("Model B", "arena", "acme/model-b", "other/model-b"),
        ("acme/now-unresolved", "arena", "acme/now-unresolved", None),
    ]


def test_moved_ids_does_not_take_a_fuzzy_match_of_the_old_id_for_a_fold():
    """The old canonical is gone and its id only fuzzy-matches the new one:
    nothing states they are one model, so the pair moved."""
    class _Fuzzy:
        def resolve(self, raw, entity_type, source_config=None):
            hit = _Hit("acme/model-b-v2")
            hit.strategy = "fuzzy"
            return hit

    before = {"Model B": {None: "acme/model-b"}}
    now = {"Model B": {None: "acme/model-b-v2"}}
    assert eee_intake.moved_ids(_Fuzzy(), before, now) == [
        ("Model B", None, "acme/model-b", "acme/model-b-v2"),
    ]


def _aliases(rows):
    import pandas as pd

    return pd.DataFrame(rows, columns=["raw_value", "entity_type", "source_config", "canonical_id"])


def test_seeded_alias_pairs_are_the_model_rows_with_their_source():
    pairs = eee_intake.seeded_alias_pairs(_aliases([
        ("dots.ocr", "model", None, "acme/dots.ocr"),
        ("Overall", "model", "arena", "acme/a"),
        ("Overall", "model", "hle", "acme/b"),
        ("Overall", "model", "hle", "acme/b"),
        ("mmlu", "benchmark", None, "mmlu"),
    ]))
    assert pairs == {"dots.ocr": [None], "Overall": ["arena", "hle"]}


# ---------------------------------------------------------------------------
# The Hub's answer
# ---------------------------------------------------------------------------
def test_lookup_answers_from_the_index_then_the_live_hub():
    asked = []

    def live(model_id):
        asked.append(model_id)
        return {
            "acme/live-model": ("found", "acme/Live-Model"),
            "acme/gone": ("missing", None),
            "acme/bad id": ("invalid", None),
        }[model_id]

    answers, unanswered = eee_intake.look_up_on_hf(
        ["acme/indexed", "acme/live-model", "acme/gone", "acme/bad id", "gpt-bare", "a/b/c"],
        {"acme/indexed": "Acme/Indexed"},
        live,
    )
    assert answers == {
        "acme/indexed": "Acme/Indexed",     # index match is case-insensitive, answer is HF casing
        "acme/live-model": "acme/Live-Model",
        "acme/gone": None,
        "acme/bad id": None,
        "gpt-bare": None,                   # not `org/name`: no repo can carry it
        "a/b/c": None,
    }
    assert unanswered == []
    assert sorted(asked) == ["acme/bad id", "acme/gone", "acme/live-model"]


def test_lookup_retries_an_unknown_answer_and_then_takes_it():
    calls = {"n": 0}
    slept = []

    def live(model_id):
        calls["n"] += 1
        return ("unknown", None) if calls["n"] < 3 else ("found", model_id)

    answers, unanswered = eee_intake.look_up_on_hf(
        ["acme/flaky"], {}, live, waits=(1, 2, 3), sleep=slept.append
    )
    assert answers == {"acme/flaky": "acme/flaky"}
    assert unanswered == []
    assert slept == [1, 2]


def test_lookup_never_records_an_unanswered_id_as_missing():
    """The Hub answering nothing is not the Hub saying the repo is absent: the
    id is returned as unanswered, to be asked again on the next run."""
    slept = []
    answers, unanswered = eee_intake.look_up_on_hf(
        ["acme/down"], {}, lambda model_id: ("unknown", None),
        waits=(1, 2), sleep=slept.append,
    )
    assert answers == {}
    assert unanswered == ["acme/down"]
    assert slept == [1, 2]


def test_lookup_waits_one_schedule_when_the_hub_is_down():
    slept = []
    ids = [f"acme/model-{i}" for i in range(12)]
    answers, unanswered = eee_intake.look_up_on_hf(
        ids, {}, lambda model_id: ("unknown", None), waits=(5,), sleep=slept.append
    )
    assert answers == {}
    assert sorted(unanswered) == sorted(ids)
    # Ids already waiting when the first gives up finish their one wait; the
    # rest are asked once and not waited on.
    assert len(slept) <= eee_intake.LIVE_WORKERS


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model_id,hf_id,reason",
    [
        ("acme/model-7b", "acme/model-7b", None),
        ("acme/model-7b", "Acme/Model-7B", None),             # the Hub's casing
        ("acme-labs/model-7b", "acme/model-7b", None),        # one developer, two org names
        ("acme/model-7b", None, eee_intake.NOT_ON_THE_HUB),
        ("acme/model-7b", "acme/model-13b", eee_intake.ANOTHER_MODEL),      # another size
        ("acme/model-7b", "other-lab/model-7b", eee_intake.ANOTHER_MODEL),  # another developer
        ("acme/held-out", "acme/held-out", eee_intake.HELD_OUT),
        ("ACME/Held-Out", "ACME/Held-Out", eee_intake.HELD_OUT),            # another casing of it
        ("acme/serving-name", "Acme/Held-Out-Repo", eee_intake.HELD_OUT),
        ("acme/old-name", "acme/renamed-7b", eee_intake.NAME_IN_USE),       # the repo has an entry
        ("reupload/base-7b", "reupload/base-7b", eee_intake.NAME_IN_USE),   # its name has one
        # The tables resolve the owner to a curated org the generators do not give it.
        ("Big-Lab-Research/model-7b", "Big-Lab-Research/model-7b", eee_intake.OWNER_NAMED),
        ("acme-labs/model-7b", "acme-labs/model-7b", None),   # the curated org is the one given
        ("New-Lab/model-7b", "new-lab/model-7b", None),       # its own community org, recased
    ],
)
def test_an_id_is_recorded_only_when_it_names_a_repo_new_to_the_registry(model_id, hf_id, reason):
    held_out = frozenset({"acme/held-out", "acme/held-out-repo"})
    hf_to_dev = {"acme-labs": "acme"}
    tables = {"acme/renamed-7b": "acme/renamed-7b", "base-7b": "base-lab/base-7b"}
    orgs = {"Big-Lab-Research": "big-lab", "acme-labs": "acme", "new-lab": "New-Lab"}
    assert eee_intake.why_not_recorded(
        model_id, hf_id, hf_to_dev, held_out, tables.get, orgs.get
    ) == reason


def test_model_already_named_is_the_owner_of_the_repo_id_or_of_its_bare_name():
    tables = {"acme/renamed-7b": "acme/renamed-7b", "base-7b": "base-lab/base-7b"}
    assert eee_intake.model_already_named("acme/renamed-7b", tables.get) == "acme/renamed-7b"
    assert eee_intake.model_already_named("reupload/base-7b", tables.get) == "base-lab/base-7b"
    assert eee_intake.model_already_named("acme/fresh-7b", tables.get) is None


def test_held_out_ids_are_both_core_yaml_lists_lowercased(tmp_path):
    from eval_entity_registry.lib.seed_io import held_out_ids

    core = tmp_path / "core.yaml"
    core.write_text(yaml.safe_dump({
        "skip_ids": ["Acme/Dropped-Everywhere"], "skip_source_ids": ["acme/dropped-from-sources"],
        "entries": [{"id": "acme/kept"}],
    }))
    assert held_out_ids(core) == {"acme/dropped-everywhere", "acme/dropped-from-sources"}
    core.write_text(yaml.safe_dump([{"id": "acme/kept"}]))
    assert held_out_ids(core) == frozenset()
    assert held_out_ids(tmp_path / "absent.yaml") == frozenset()


def test_intake_record_statuses_follow_the_oracle_vocabulary():
    exact = eee_intake.intake_record("acme/Model", "acme/Model", ["arena"])
    moved = eee_intake.intake_record("acme/model", "acme/Model", ["arena", "hle"])
    assert (exact["resolution_status"], exact["fixed_hf_model_id"]) == ("fixed_exact", "acme/Model")
    assert (moved["resolution_status"], moved["fixed_hf_model_id"]) == ("fixed_near_miss", "acme/Model")
    assert moved["first_seen_in"] == ["arena", "hle"]
    oracle_keys = {"fixed_hf_model_id", "hf_check_status", "model_id", "reason",
                   "resolution_status", "resolved_hf_id", "url"}
    assert oracle_keys <= set(exact)


def test_append_records_never_rewrites_a_stored_record(tmp_path):
    path = tmp_path / EEE_INTAKE_FILE
    first = eee_intake.intake_record("acme/b", "Acme/B", ["arena"])
    assert eee_intake.append_records(path, {"acme/b": first}) == 1

    # The repo is renamed on the Hub, and a second id arrives: the stored
    # record stays, so the canonical minted from it is not re-decided.
    again = eee_intake.intake_record("acme/b", "Acme/B-v2", ["arena", "hle"])
    new = eee_intake.intake_record("acme/a", "acme/a", ["hle"])
    assert eee_intake.append_records(path, {"acme/b": again, "acme/a": new}) == 1
    stored = json.loads(path.read_text())["resolutions"]
    assert list(stored) == ["acme/a", "acme/b"]
    assert stored["acme/b"] == first

    before = path.read_bytes()
    assert eee_intake.append_records(path, {"acme/a": new}) == 0
    assert path.read_bytes() == before


def test_recorded_ids_are_the_oracle_plus_the_intake_and_the_oracle_wins(tmp_path):
    oracle = tmp_path / "hf_model_id_resolution.json"
    oracle.write_text(json.dumps({"resolutions": {
        "acme/pinned": {"resolution_status": "fixed_exact", "fixed_hf_model_id": "acme/pinned"},
    }}))
    assert list(load_eee_id_resolutions(oracle)) == ["acme/pinned"]

    (tmp_path / EEE_INTAKE_FILE).write_text(json.dumps({"resolutions": {
        "acme/pinned": {"resolution_status": "fixed_near_miss", "fixed_hf_model_id": "Acme/Pinned-v2"},
        "acme/new": {"resolution_status": "fixed_exact", "fixed_hf_model_id": "acme/new"},
    }}))
    merged = load_eee_id_resolutions(oracle)
    assert list(merged) == ["acme/pinned", "acme/new"]
    assert merged["acme/pinned"]["resolution_status"] == "fixed_exact"


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------
@pytest.fixture
def script(tmp_path, monkeypatch):
    mod = load_script_module("refresh_eee_model_ids", "refresh_eee_model_ids_under_test")
    monkeypatch.setattr(mod, "INTAKE_PATH", tmp_path / EEE_INTAKE_FILE)
    monkeypatch.setattr(mod, "load_eee_id_resolutions", lambda: {})
    orgs = tmp_path / "orgs.yaml"
    orgs.write_text("- id: acme\n  aliases: [Acme-Labs]\n")
    monkeypatch.setattr(mod, "ORGS_YAML", orgs)
    core = tmp_path / "core.yaml"
    core.write_text(yaml.safe_dump({"skip_source_ids": ["Acme/Held-Out"], "entries": []}))
    monkeypatch.setattr(mod, "CORE_YAML", core)
    return mod


def _scan_file(tmp_path, ids: dict[str, list[str]]):
    path = tmp_path / "scan.json"
    path.write_text(json.dumps({"repo": "stub", "commit": "0" * 40, "ids": ids}))
    return str(path)


def _use_resolver(monkeypatch, known, orgs=None):
    import eval_entity_resolver

    monkeypatch.setattr(
        eval_entity_resolver.Resolver, "from_parquet",
        classmethod(lambda cls, path, config=None: _Resolver(known, orgs=orgs)),
    )


def test_check_passes_when_every_scanned_id_resolves(script, tmp_path, monkeypatch, capsys):
    _use_resolver(monkeypatch, {"openai/gpt-x"})
    scan = _scan_file(tmp_path, {"openai/gpt-x": ["arena"]})
    assert script.main(["--check", "--scan-file", scan]) == 0
    assert "do not resolve: 0" in capsys.readouterr().out


def test_check_passes_over_an_unresolved_id_that_is_not_on_record(script, tmp_path, monkeypatch, capsys):
    """An id the Hub has no repo for is never recorded, and no generator is
    asked to mint it: it is counted, not refused."""
    _use_resolver(monkeypatch, {"openai/gpt-x"})
    scan = _scan_file(tmp_path, {"openai/gpt-x": ["arena"], "vit-b/vit-b-16": ["pwc"]})
    assert script.main(["--check", "--scan-file", scan]) == 0
    out = capsys.readouterr().out
    assert "  do not resolve: 1" in out
    assert "on record, do not resolve: 0" in out
    assert not (tmp_path / EEE_INTAKE_FILE).exists(), "--check must write nothing"


def test_check_refuses_an_unresolved_id_that_is_on_record(script, tmp_path, monkeypatch, capsys):
    """A recorded id has a Hub repo the HF generator mints. Left unresolved,
    something between the record and the tables is broken."""
    _use_resolver(monkeypatch, set())
    monkeypatch.setattr(script, "load_eee_id_resolutions", lambda: {
        "acme/new-model": {"fixed_hf_model_id": "Acme/New-Model"},
    })
    scan = _scan_file(tmp_path, {"acme/new-model": ["arena", "hle"], "vit-b/vit-b-16": ["pwc"]})
    assert script.main(["--check", "--scan-file", scan]) == 1
    out = capsys.readouterr().out
    assert "on record, do not resolve: 1" in out
    assert "acme/new-model  (arena, hle)" in out
    assert "vit-b/vit-b-16  (" not in out


@pytest.mark.parametrize("record", [
    {"acme/held-out": {"fixed_hf_model_id": "Acme/Held-Out"}},
    {"acme/serving-name": {"fixed_hf_model_id": "acme/held-out"}},
])
def test_check_passes_over_a_recorded_id_core_yaml_holds_out(script, tmp_path, monkeypatch, capsys, record):
    """A curator who drops a recorded id, or its repo, in core.yaml has
    decided it stays out: the check does not ask for it back."""
    _use_resolver(monkeypatch, set())
    monkeypatch.setattr(script, "load_eee_id_resolutions", lambda: record)
    scan = _scan_file(tmp_path, {model_id: ["hle"] for model_id in record})
    assert script.main(["--check", "--scan-file", scan]) == 0
    assert "on record, do not resolve: 0" in capsys.readouterr().out


def _tables_before_and_now(monkeypatch, tmp_path, before: dict, now: dict, alias_rows):
    """Point `Resolver.from_parquet` at `before` for the returned directory
    and at `now` for the live tables; the directory holds `alias_rows`."""
    import eval_entity_resolver

    earlier = tmp_path / "before"
    earlier.mkdir()
    _aliases(alias_rows).to_parquet(earlier / "aliases.parquet")
    monkeypatch.setattr(
        eval_entity_resolver.Resolver, "from_parquet",
        classmethod(lambda cls, path, config=None: _Table(before if Path(path) == earlier else now)),
    )
    return str(earlier)


def test_check_refuses_a_scanned_id_that_moved_to_another_model(script, tmp_path, monkeypatch, capsys):
    """Every id resolves, but one reaches a different model than it did in
    the tables the run started from: its results would change pages."""
    earlier = _tables_before_and_now(
        monkeypatch, tmp_path,
        before={"acme/kept": "acme/kept", "gpt-x": "openai/gpt-x-original"},
        now={"acme/kept": "acme/kept", "gpt-x": "openai/gpt-x",
             "openai/gpt-x-original": "openai/gpt-x-original"},
        alias_rows=[],
    )
    scan = _scan_file(tmp_path, {"gpt-x": ["arena"], "acme/kept": ["hle"]})
    assert script.main(["--check", "--scan-file", scan, "--before", earlier]) == 1
    out = capsys.readouterr().out
    assert "do not resolve: 0" in out
    assert "no longer reach the model they resolved to: 1" in out
    assert "gpt-x  (arena): openai/gpt-x-original -> openai/gpt-x" in out


def test_check_refuses_a_seeded_alias_that_moved_or_stopped_resolving(script, tmp_path, monkeypatch, capsys):
    """Names no collection carries today still answer for a model: a new
    canonical that takes one, or a change that drops one, is refused."""
    earlier = _tables_before_and_now(
        monkeypatch, tmp_path,
        before={"dots.ocr": "old-org/dots.ocr", "Old Name": "acme/a", "gpt-x": "openai/gpt-x"},
        now={"dots.ocr": "new-org/dots.ocr", "old-org/dots.ocr": "old-org/dots.ocr",
             "gpt-x": "openai/gpt-x"},
        alias_rows=[
            ("dots.ocr", "model", None, "old-org/dots.ocr"),
            ("Old Name", "model", None, "acme/a"),
        ],
    )
    scan = _scan_file(tmp_path, {"gpt-x": ["arena"]})
    assert script.main(["--check", "--scan-file", scan, "--before", earlier]) == 1
    out = capsys.readouterr().out
    assert "do not resolve: 0" in out
    assert "no longer reach the model they resolved to: 2" in out
    assert "dots.ocr  (any source): old-org/dots.ocr -> new-org/dots.ocr" in out
    assert "Old Name  (any source): acme/a -> no match" in out


def test_check_passes_when_a_canonical_was_folded_into_a_new_one(script, tmp_path, monkeypatch, capsys):
    earlier = _tables_before_and_now(
        monkeypatch, tmp_path,
        before={"z-image": "z-image", "Z Image": "z-image"},
        now={"z-image": "Tongyi-MAI/Z-Image", "Z Image": "Tongyi-MAI/Z-Image"},
        alias_rows=[("Z Image", "model", None, "z-image")],
    )
    scan = _scan_file(tmp_path, {"z-image": ["arena"]})
    assert script.main(["--check", "--scan-file", scan, "--before", earlier]) == 0
    assert "no longer reach the model they resolved to: 0" in capsys.readouterr().out


def test_a_fresh_scan_is_written_to_the_scan_file_for_the_later_check(script, tmp_path, monkeypatch):
    _use_resolver(monkeypatch, {"openai/gpt-x"})
    monkeypatch.setattr(
        eee_intake, "scan_datastore",
        lambda repo, revision, workdir: ("a" * 40, {"openai/gpt-x": ["arena"]}),
    )
    path = tmp_path / "scan.json"
    assert script.main(["--check", "--scan-file", str(path)]) == 0
    assert json.loads(path.read_text()) == {
        "repo": eee_intake.EEE_REPO, "commit": "a" * 40, "ids": {"openai/gpt-x": ["arena"]},
    }


def _stub_hub(script, monkeypatch, indexed: list[str], live: dict):
    import pandas as pd

    monkeypatch.setattr(
        script, "load_hub_stats_index",
        lambda path: pd.DataFrame({"id": indexed, "downloads": [1] * len(indexed)}),
    )
    monkeypatch.setattr(script, "_live_lookup", lambda: lambda model_id: live[model_id])
    monkeypatch.setattr(eee_intake, "RETRY_WAITS", ())


def test_default_mode_records_only_ids_that_name_a_new_hub_repo(script, tmp_path, monkeypatch, capsys):
    _use_resolver(
        monkeypatch, {"openai/gpt-x", "base-7b", "acme/renamed-7b"},
        orgs={"Big-Lab-Research": "big-lab"},
    )
    monkeypatch.setattr(script, "load_eee_id_resolutions", lambda: {
        "acme/on-record": {"fixed_hf_model_id": "acme/on-record"},
    })
    _stub_hub(script, monkeypatch, indexed=["Acme/Indexed", "acme/held-out", "reupload/base-7b"], live={
        "acme/live": ("found", "acme/live"),
        "acme-labs/moved": ("found", "acme/moved"),
        "acme/taken-over": ("found", "other-lab/taken-over"),
        "acme/old-name": ("found", "acme/renamed-7b"),
        "Big-Lab-Research/model-7b": ("found", "Big-Lab-Research/model-7b"),
        "acme/gone": ("missing", None),
        "vit-b/vit-b-16": ("missing", None),
        "acme/down": ("unknown", None),
    })
    scan = _scan_file(tmp_path, {
        "openai/gpt-x": ["arena"],          # resolves: not asked about
        "acme/on-record": ["arena"],        # unresolved but already on record
        "acme/indexed": ["arena"],          # the index has it, in the Hub's casing
        "acme/live": ["hle"],
        "acme-labs/moved": ["hle"],         # the same developer's repo under its other org name
        "acme/taken-over": ["hle"],         # the Hub redirects to another developer
        "acme/held-out": ["hle"],           # the Hub has it; core.yaml drops it
        "acme/old-name": ["hle"],           # the Hub redirects to a repo that has an entry
        "reupload/base-7b": ["hle"],        # a repo whose bare name an entry answers for
        "Big-Lab-Research/model-7b": ["hle"],  # a repo whose owner a curated org answers for
        "acme/gone": ["hle", "pwc"],
        "vit-b/vit-b-16": ["pwc"],          # a patch size split at its slash
        "bare-name": ["pwc"],               # not a repo id: never asked
        "acme/down": ["hle"],               # no answer: left for the next run
    })
    assert script.main(["--scan-file", scan]) == 0
    stored = json.loads((tmp_path / EEE_INTAKE_FILE).read_text())["resolutions"]
    assert {k: (v["resolution_status"], v["fixed_hf_model_id"]) for k, v in stored.items()} == {
        "acme-labs/moved": ("fixed_near_miss", "acme/moved"),
        "acme/indexed": ("fixed_near_miss", "Acme/Indexed"),
        "acme/live": ("fixed_exact", "acme/live"),
    }
    out = capsys.readouterr().out
    assert "  do not resolve: 13" in out
    assert "on record, not yet minted by the generators: 1" in out
    assert "recorded in curation/eee_model_ids.json: 3" in out
    assert "no answer from the Hub, left for the next run: 1" in out
    assert "left unresolved, not on the Hub: 3\n    pwc: 3\n    hle: 1\n" in out
    assert "left unresolved, the Hub answers with another model's repo: 1" in out
    assert "left unresolved, held out by core.yaml: 1" in out
    assert (
        "left unresolved, the repo or its name already resolves to a model: 2\n"
        "    hle: 2\n"
        "    acme/old-name: acme/renamed-7b\n"
        "    reupload/base-7b: base-7b\n"
    ) in out
    assert (
        "left unresolved, the repo's owner already resolves to another organisation: 1\n"
        "    hle: 1\n"
        "    Big-Lab-Research/model-7b: big-lab\n"
    ) in out


def test_default_mode_writes_nothing_new_when_the_hub_has_none_of_the_ids(script, tmp_path, monkeypatch):
    _use_resolver(monkeypatch, set())
    _stub_hub(script, monkeypatch, indexed=[], live={"acme/gone": ("missing", None)})
    scan = _scan_file(tmp_path, {"acme/gone": ["hle"]})
    assert script.main(["--scan-file", scan]) == 0
    assert json.loads((tmp_path / EEE_INTAKE_FILE).read_text())["resolutions"] == {}
    before = (tmp_path / EEE_INTAKE_FILE).read_bytes()
    assert script.main(["--scan-file", scan]) == 0
    assert (tmp_path / EEE_INTAKE_FILE).read_bytes() == before
