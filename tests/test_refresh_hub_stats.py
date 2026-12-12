"""The hub-stats refresh script: id casing, entry building, carry-forward,
and the --live snapshot path. Synthetic rows, no network."""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from conftest import load_script_module


@pytest.fixture
def mod():
    return load_script_module("refresh_from_hub_stats")


ORG_ALIAS_MAP = {
    "meta": "meta",
    "meta-llama": "meta",
    "alibaba": "alibaba",
    "qwen": "alibaba",
    "anthropic": "anthropic",
    "huggingface": "huggingface",
    "huggingfaceh4": "huggingface",
    "nous-research": "nous-research",
    "nousresearch": "nous-research",
}

# Normalized form -> real HF repo id.
ALIASES_TO_CANONICAL = {
    "meta-llama-llama-3-1-70b": "meta-llama/Llama-3.1-70B",
    "meta-llama-llama-3-1-70b-instruct": "meta-llama/Llama-3.1-70B-Instruct",
    "qwen-qwen2-5-7b": "Qwen/Qwen2.5-7B",
}


HF_TO_DEV = {
    "meta-llama": "meta",
    "qwen": "alibaba",
}


def test_hf_id_to_canonical_cased_maps_known_org_alias(mod):
    """The id stays the real HF repo id; only org_id maps to the developer."""
    cid, org = mod.hf_id_to_canonical_cased("meta-llama/Llama-3.1-70B", HF_TO_DEV)
    assert cid == "meta-llama/Llama-3.1-70B"
    assert org == "meta"


def test_hf_id_to_canonical_cased_unknown_org_keeps_hf_casing(mod):
    """An unmapped author keeps its HF casing on both segments."""
    cid, org = mod.hf_id_to_canonical_cased("Random-Uploader/Some-Model", HF_TO_DEV)
    assert cid == "Random-Uploader/Some-Model"
    assert org == "Random-Uploader"


def test_hf_id_to_canonical_cased_no_slash_uses_unknown_placeholder(mod):
    """No org prefix gets the `unknown/` placeholder."""
    cid, org = mod.hf_id_to_canonical_cased("Standalone-Model-Name", HF_TO_DEV)
    assert cid == "unknown/Standalone-Model-Name"
    assert org == "unknown"


def test_coerce_date_handles_datetime_str_none(mod):
    assert mod._coerce_date(datetime(2025, 11, 1, 10, 30)) == "2025-11-01"
    assert mod._coerce_date("2025-11-01T10:30:00") == "2025-11-01"
    assert mod._coerce_date(None) is None


def test_extract_license_from_dict(mod):
    assert mod._extract_license({"license": "apache-2.0", "tags": []}) == "apache-2.0"


def test_extract_license_from_json_string(mod):
    assert mod._extract_license('{"license": "mit"}') == "mit"


def test_extract_license_returns_none_when_missing(mod):
    assert mod._extract_license({"tags": []}) is None
    assert mod._extract_license(None) is None


def test_filter_useful_tags(mod):
    tags = [
        "transformers", "safetensors", "deepseek_v4", "text-generation",
        "conversational", "license:mit", "eval-results", "endpoints_compatible",
        "8-bit", "fp8", "region:us", "en", "zh",
    ]
    out = mod._filter_useful_tags(tags)
    assert "license:mit" in out
    assert "eval-results" in out
    assert "safetensors" in out
    assert "en" in out
    assert "zh" in out
    assert "transformers" not in out
    assert "region:us" not in out
    assert "conversational" not in out


def test_build_entry_job_a_existing_canonical(mod):
    """A row matching an existing canonical emits an enrichment entry."""
    row = {
        "id": "meta-llama/Llama-3.1-70B",
        "author": "meta-llama",
        "createdAt": datetime(2024, 7, 14),
        "tags": ["text-generation", "eval-results", "en"],
        "cardData": {"license": "llama3.1", "library_name": "transformers"},
        "safetensors": {"total": 70_500_000_000},
        "baseModels": None,
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "downloadsAllTime": 5_000_000,
        "likes": 12_345,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL)
    assert e is not None
    assert e["id"] == "meta-llama/Llama-3.1-70B"
    # No org_id: the seed-time prefix rule derives it; stamping here would
    # override curated org-less canonicals and dangle unseeded prefixes.
    assert "org_id" not in e
    assert e["release_date"] == "2024-07-14"
    assert e["params_billions"] == 70.5
    assert "parents" not in e, "no baseModels in row → no parents in entry"
    assert "eval-results" in e["tags"]
    metadata = json.loads(e["metadata"])
    assert metadata["source"] == "hub_stats"
    assert metadata["license"] == "llama3.1"
    assert metadata["hf_id"] == "meta-llama/Llama-3.1-70B"


def test_build_entry_propagates_resolvable_parents(mod):
    """A resolvable baseModels id yields `parents` and
    `lineage_origin_model_org_id`."""
    row = {
        "id": "meta-llama/Llama-3.1-70B-Instruct",
        "author": "meta-llama",
        "createdAt": datetime(2024, 7, 23),
        "tags": ["text-generation"],
        "cardData": {"license": "llama3.1"},
        "safetensors": {"total": 141_000_000_000},
        "baseModels": {
            "relation": "finetune",
            "models": [{"id": "meta-llama/Llama-3.1-70B"}],
        },
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "downloadsAllTime": 1_000_000,
        "likes": 999,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL)
    assert e is not None
    assert e["id"] == "meta-llama/Llama-3.1-70B-Instruct"
    assert e["parents"] == [
        {"id": "meta-llama/Llama-3.1-70B", "relationship": "finetune"}
    ]
    assert e["lineage_origin_model_org_id"] == "meta"


@pytest.mark.parametrize(
    ("parent_id", "canonical_org"),
    [
        ("CohereLabs/Command-R", "cohere"),
        ("ibm-granite/Granite-3B", "ibm"),
    ],
)
def test_build_entry_uses_complete_org_map_for_lineage_origin(
    mod, parent_id, canonical_org
):
    """Lineage org ids come from the shared HF-prefix map, so they agree
    across the hub-stats and models.dev crons."""
    child_id = "example/Derived-Model"
    aliases = {
        mod._normalize(child_id): child_id,
        mod._normalize(parent_id): parent_id,
    }
    row = {
        "id": child_id,
        "author": "example",
        "createdAt": datetime(2026, 1, 1),
        "tags": [],
        "cardData": None,
        "safetensors": None,
        "baseModels": {
            "relation": "finetune",
            "models": [{"id": parent_id}],
        },
        "library_name": None,
        "pipeline_tag": None,
        "downloadsAllTime": None,
        "likes": None,
    }
    hf_to_dev = {
        "example": "example",
        "coherelabs": "cohere",
        "ibm-granite": "ibm",
    }

    entry = mod.build_entry(
        row,
        org_alias_map={},
        aliases_to_canonical=aliases,
        hf_to_dev=hf_to_dev,
    )

    assert entry is not None
    assert entry["lineage_origin_model_org_id"] == canonical_org


def test_build_entry_drops_unresolvable_parents(mod):
    """An untracked base yields no parents; a dangling edge would break the graph."""
    row = {
        "id": "meta-llama/Llama-3.1-70B-Instruct",
        "author": "meta-llama",
        "createdAt": datetime(2024, 7, 23),
        "tags": [],
        "cardData": None,
        "safetensors": None,
        "baseModels": {
            "relation": "finetune",
            "models": [{"id": "some-org/model-we-dont-track"}],
        },
        "library_name": None,
        "pipeline_tag": None,
        "downloadsAllTime": None,
        "likes": None,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL)
    assert e is not None
    assert "parents" not in e
    assert "lineage_origin_model_org_id" not in e


def test_build_entry_skips_unknown_hf_ids(mod):
    """Backfill-only: a row with no existing canonical is skipped."""
    row = {
        "id": "casperhansen/llama-3.3-70b-instruct-awq",
        "author": "casperhansen",
        "createdAt": datetime(2024, 12, 6),
        "tags": ["safetensors"],
        "cardData": None,
        "safetensors": None,
        "library_name": None,
        "pipeline_tag": None,
        "downloadsAllTime": None,
        "likes": None,
    }
    assert mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL) is None


def test_build_entry_uses_registry_canonical_id_not_slugified(mod):
    """The emitted id is the registry's exact spelling, never a re-slugify,
    so the seed merge lands on the right row."""
    row = {
        "id": "Qwen/Qwen2.5-7B",
        "author": "Qwen",
        "createdAt": datetime(2024, 9, 16),
        "tags": ["en"],
        "cardData": {"license": "apache-2.0"},
        "safetensors": None,
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "downloadsAllTime": 1000,
        "likes": 50,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL)
    assert e is not None
    assert e["id"] == "Qwen/Qwen2.5-7B"
    assert "org_id" not in e


def test_build_entry_drops_hf_id_claim_when_canonical_is_not_the_repo(mod):
    """Enrichment landing on an org-slug canonical drops `metadata.hf_id`
    (the claim would fail the canonical-id-equals-hf-id gate); the rest of
    the metadata survives."""
    aliases = {
        "deepseek-deepseek-vl2": "deepseek/deepseek-vl2",
        "deepseek-ai-deepseek-vl2": "deepseek/deepseek-vl2",
    }
    row = {
        "id": "deepseek-ai/deepseek-vl2",
        "author": "deepseek-ai",
        "createdAt": datetime(2024, 12, 13),
        "tags": ["image-text-to-text"],
        "cardData": {"license": "other"},
        "safetensors": None,
        "library_name": "transformers",
        "pipeline_tag": "image-text-to-text",
        "downloadsAllTime": 174_382,
        "likes": 385,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, aliases)
    assert e is not None
    assert e["id"] == "deepseek/deepseek-vl2"
    meta = json.loads(e["metadata"])
    assert "hf_id" not in meta, "hf_id claim on a non-repo canonical trips the gate"
    assert meta["source"] == "hub_stats"
    assert meta["downloads_all_time"] == 174_382


# ---------------------------------------------------------------------------
# Carry-forward: a regen never deletes committed enrichment for a model that
# fell out of the fetch.
# ---------------------------------------------------------------------------

def _committed_entry(cid: str, **extra) -> dict:
    e = {
        "id": cid,
        "org_id": cid.split("/")[0],  # legacy committed shape
        "release_date": "2024-01-01",
        "tags": ["en"],
        "aliases": [],
        "metadata": json.dumps({"hf_id": cid, "source": "hub_stats"}, sort_keys=True),
        "review_status": "reviewed",
        "params_billions": 7.0,
        "open_weights": True,
    }
    e.update(extra)
    return e


def test_carry_forward_retains_entry_missing_from_fetch(mod):
    """An id absent from the fetch is retained intact, tagged
    `upstream_status: removed`, with its legacy org_id dropped."""
    committed = [_committed_entry("openai-community/gpt2-cftest")]
    fresh = [_committed_entry("dreamgen/other-model-cftest")]
    fresh[0].pop("org_id")
    out = mod._carry_forward_committed(fresh, committed)
    by_id = {e["id"]: e for e in out}
    kept = by_id["openai-community/gpt2-cftest"]
    assert kept["release_date"] == "2024-01-01"
    assert kept["params_billions"] == 7.0
    assert kept["open_weights"] is True
    assert "org_id" not in kept
    meta = json.loads(kept["metadata"])
    assert meta["upstream_status"] == "removed"
    assert meta["hf_id"] == "openai-community/gpt2-cftest"


def test_carry_forward_reappearance_replaces_and_clears_tag(mod):
    """A reappearing id is replaced by the fresh entry with no tag left behind."""
    committed = [_committed_entry(
        "openai-community/gpt2-cftest",
        metadata=json.dumps({"hf_id": "x", "upstream_status": "removed"}, sort_keys=True),
    )]
    fresh = [_committed_entry("openai-community/gpt2-cftest", release_date="2024-06-01")]
    fresh[0].pop("org_id")
    out = mod._carry_forward_committed(fresh, committed)
    assert len(out) == 1
    (e,) = out
    assert e["release_date"] == "2024-06-01"
    assert "upstream_status" not in json.loads(e["metadata"])


def test_carry_forward_deterministic_and_stable_over_own_output(mod):
    """Deterministic, and a fixed point over its own output."""
    committed = [
        _committed_entry("zz-org/model-b-cftest"),
        _committed_entry("aa-org/model-a-cftest"),
    ]
    fresh = [_committed_entry("mm-org/model-m-cftest")]
    fresh[0].pop("org_id")
    first = mod._carry_forward_committed([dict(e) for e in fresh], committed)
    again = mod._carry_forward_committed([dict(e) for e in fresh], committed)
    assert first == again
    assert [e["id"] for e in first] == sorted(e["id"] for e in first)
    second = mod._carry_forward_committed([dict(e) for e in fresh], first)
    assert second == first


def test_carry_forward_weak_only_fresh_keeps_committed_full_entry(mod):
    """A weak-only fresh entry does not replace a committed full entry: the
    committed fields survive and the weak map is merged in."""
    committed = [_committed_entry("openai-community/gpt2-cftest", params_billions=None)]
    fresh = [{"id": "openai-community/gpt2-cftest", "weak": {"params_billions": 0.14}}]
    (e,) = mod._carry_forward_committed(fresh, committed)
    assert e["release_date"] == "2024-01-01"
    assert e["open_weights"] is True
    assert e["tags"] == ["en"]
    assert e["review_status"] == "reviewed"
    assert e["params_billions"] is None
    assert e["weak"] == {"params_billions": 0.14}
    meta = json.loads(e["metadata"])
    assert meta["hf_id"] == "openai-community/gpt2-cftest"
    assert meta["upstream_status"] == "removed"
    again = mod._carry_forward_committed([dict(x) for x in fresh], [e])
    assert again == [e]


def test_carry_forward_malformed_committed_metadata_does_not_crash(mod):
    """Malformed committed metadata degrades to {} plus the tag, never an exception."""
    committed = [_committed_entry("bad-org/model-x-cftest", metadata="{broken")]
    out = mod._carry_forward_committed([], committed)
    (e,) = out
    assert json.loads(e["metadata"]) == {"upstream_status": "removed"}


def test_approx_params_billions_from_safetensors_total(mod):
    """safetensors.total is the parameter count."""
    assert mod._approx_params_billions({"total": 8_000_000_000}) == 8.0
    assert mod._approx_params_billions({"total": 0}) is None
    assert mod._approx_params_billions(None) is None


def test_build_entry_sets_open_weights_when_safetensors_present(mod):
    """safetensors present means downloadable weights."""
    row = {
        "id": "Qwen/Qwen2.5-7B",
        "author": "Qwen",
        "createdAt": datetime(2024, 9, 16),
        "tags": ["en"],
        "cardData": None,
        "safetensors": {"total": 14_000_000_000},
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "downloadsAllTime": None, "likes": None,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL)
    assert e is not None
    assert e["open_weights"] is True


def test_build_entry_skips_open_weights_when_no_artifacts(mod):
    """No safetensors or gguf: open_weights is left absent (NA), not False."""
    row = {
        "id": "Qwen/Qwen2.5-7B",
        "author": "Qwen",
        "createdAt": datetime(2024, 9, 16),
        "tags": [],
        "cardData": None,
        "safetensors": None,
        "library_name": None, "pipeline_tag": None,
        "downloadsAllTime": None, "likes": None,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, ALIASES_TO_CANONICAL)
    assert e is not None
    assert "open_weights" not in e


# ---------------------------------------------------------------------------
# --live path: pinned snapshot download + sha256 watermark, offline against a
# tiny parquet cut from the frozen cache; all writes go to tmp_path.
# ---------------------------------------------------------------------------

import duckdb  # noqa: E402

from eval_entity_registry.services.hub_stats_snapshot import HubStatsSnapshot  # noqa: E402

_FROZEN = __import__("pathlib").Path(__file__).resolve().parent.parent / "curation" / "hub_stats_frozen.parquet"
_SHA = "c2dc24e395df9df1052f067fcda6314e86ecd84c"
_ETAG = "7fd4aaf31072a5f502622a629749177c03e7d620f8488977d8003a403e9a4974"


class _RecordingCon:
    """DuckDB connection that records every SQL statement."""

    def __init__(self, inner):
        self._inner = inner
        self.sql: list[str] = []

    def execute(self, sql, *a, **k):
        self.sql.append(sql)
        return self._inner.execute(sql, *a, **k)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture
def live_env(mod, monkeypatch, tmp_path):
    """Outputs to tmp; resolve/download hand back a small cut of the frozen cache."""
    small = tmp_path / "models.parquet"
    duckdb.connect().execute(
        f"COPY (SELECT * FROM read_parquet('{_FROZEN}') LIMIT 25) TO '{small}' (FORMAT PARQUET)"
    )
    snap = HubStatsSnapshot("cfahlgren1/hub-stats", _SHA, "models.parquet", _ETAG, small.stat().st_size)
    calls = {"resolve": 0, "download": 0}

    def fake_resolve(token=None, **_):
        calls["resolve"] += 1
        return snap

    def fake_download(s, token=None, **_):
        calls["download"] += 1
        return HubStatsSnapshot(s.repo_id, s.revision, s.filename, s.sha256, s.size, local_path=small)

    monkeypatch.setattr(mod, "resolve_snapshot", fake_resolve)
    monkeypatch.setattr(mod, "download_snapshot", fake_download)
    monkeypatch.setattr(mod, "MODELS_OUT_PATH", tmp_path / "hub_stats.generated.yaml")
    monkeypatch.setattr(mod, "STATE_PATH", tmp_path / "hub_stats.state.json")
    cons: list[_RecordingCon] = []
    real_connect = duckdb.connect

    def recording_connect(*a, **k):
        c = _RecordingCon(real_connect(*a, **k))
        cons.append(c)
        return c

    monkeypatch.setattr(mod.duckdb, "connect", recording_connect)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv(mod.HUB_STATS_LOCAL_PARQUET_ENV, raising=False)
    return dict(snap=snap, small=small, calls=calls, cons=cons, tmp=tmp_path)


def test_live_reads_downloaded_snapshot_locally_and_writes_sha_watermark(mod, live_env, monkeypatch):
    monkeypatch.setattr("sys.argv", ["refresh_from_hub_stats.py", "--live"])
    assert mod.main() == 0
    assert live_env["calls"] == {"resolve": 1, "download": 1}
    # The query runs against the local file: no httpfs, no secret.
    sql = "\n".join(s for c in live_env["cons"] for s in c.sql)
    assert str(live_env["small"]) in sql
    assert "httpfs" not in sql and "CREATE SECRET" not in sql
    assert "huggingface.co" not in sql
    # The watermark is the snapshot's LFS sha256.
    assert mod.MODELS_OUT_PATH.exists()
    state = json.loads(mod.STATE_PATH.read_text())
    assert state[mod.STATE_SHA_KEY] == _ETAG
    assert isinstance(state[mod.STATE_ROWS_KEY], list) and state[mod.STATE_ROWS_KEY]
    assert "parquet_etag" not in state
    import os
    assert mod.HUB_STATS_LOCAL_PARQUET_ENV not in os.environ


def test_live_short_circuits_on_unchanged_sha_before_download(mod, live_env, monkeypatch):
    monkeypatch.setattr("sys.argv", ["refresh_from_hub_stats.py", "--live"])
    assert mod.main() == 0
    assert live_env["calls"]["download"] == 1

    def boom(*a, **k):
        raise AssertionError("download must not run on a no-op cycle")

    monkeypatch.setattr(mod, "download_snapshot", boom)
    n_cons = len(live_env["cons"])
    assert mod.main() == 0  # same sha, same candidates: no-op
    assert live_env["calls"]["resolve"] == 2
    assert len(live_env["cons"]) == n_cons

    # --force bypasses the watermark.
    monkeypatch.setattr("sys.argv", ["refresh_from_hub_stats.py", "--live", "--force"])
    with pytest.raises(AssertionError, match="must not run"):
        mod.main()


def test_legacy_etag_state_is_not_a_watermark(mod, live_env, monkeypatch):
    mod.STATE_PATH.write_text(json.dumps({"parquet_etag": "c215dbd6", "rows_checked_at_etag": []}))
    assert mod.load_state() == {}
    mod.STATE_PATH.write_text(json.dumps({mod.STATE_SHA_KEY: _ETAG, mod.STATE_ROWS_KEY: ["a/b"]}))
    assert mod.load_state() == {mod.STATE_SHA_KEY: _ETAG, mod.STATE_ROWS_KEY: ["a/b"]}
    mod.STATE_PATH.write_text(json.dumps({mod.STATE_SHA_KEY: 5, mod.STATE_ROWS_KEY: ["a/b"]}))
    assert mod.load_state() == {}
    # A legacy-keyed file must NOT short-circuit a live run.
    mod.STATE_PATH.write_text(json.dumps({"parquet_etag": _ETAG, "rows_checked_at_etag": []}))
    monkeypatch.setattr("sys.argv", ["refresh_from_hub_stats.py", "--live"])
    assert mod.main() == 0
    assert live_env["calls"]["download"] == 1


def test_offline_default_reads_frozen_cache_and_writes_no_watermark(mod, live_env, monkeypatch):
    """Without --live the frozen cache is the source and no state is written."""
    monkeypatch.setattr("sys.argv", ["refresh_from_hub_stats.py"])
    assert mod.main() == 0
    assert live_env["calls"] == {"resolve": 0, "download": 0}
    sql = "\n".join(s for c in live_env["cons"] for s in c.sql)
    assert str(mod.FROZEN_CACHE_PATH) in sql
    assert not mod.STATE_PATH.exists()


# ---------------------------------------------------------------------------
# Case-insensitive hub-stats join, ambiguous-canonical weak params,
# multi-dtype safetensors sum, and --fallback-api offline coverage.
# ---------------------------------------------------------------------------

def test_approx_params_billions_sums_multi_dtype_parameters_when_total_absent(mod):
    """When safetensors.total is absent/0, sum positive dtype counts."""
    st = {"parameters": {"BF16": 2_514_970_968, "F32": 62_518_232, "F8_E4M3": 1_023_893_241_856, "I8": None}}
    assert mod._approx_params_billions(st) == 1026.47
    assert mod._approx_params_billions({"total": 0, "parameters": {"F16": 7_240_000_000}}) == 7.24
    assert mod._approx_params_billions({"parameters": {"BF16": None}}) is None


def test_query_hub_stats_matches_case_insensitively(mod, tmp_path):
    """Lowercase models.dev ids match mixed-case HF repo ids in hub-stats parquet."""
    pq = tmp_path / "mini_hub_stats.parquet"
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT
                'PrimeIntellect/INTELLECT-3' AS id,
                'PrimeIntellect' AS author,
                TIMESTAMP '2025-11-26 00:00:00' AS createdAt,
                TIMESTAMP '2025-11-26 00:00:00' AS lastModified,
                100::BIGINT AS downloads,
                500::BIGINT AS downloadsAllTime,
                25::BIGINT AS likes,
                1.0::DOUBLE AS trendingScore,
                ['safetensors']::VARCHAR[] AS tags,
                NULL::VARCHAR AS cardData,
                {{'total': 106852251264::BIGINT, 'parameters': {{'BF16': 106852245504::BIGINT}}}} AS safetensors,
                NULL::VARCHAR AS gguf,
                NULL::STRUCT(relation VARCHAR, models STRUCT(_id VARCHAR, id VARCHAR)[]) AS baseModels,
                'text-generation' AS pipeline_tag,
                'transformers' AS library_name
        ) TO '{pq}' (FORMAT PARQUET)
        """
    )
    rows = mod.query_hub_stats(con, {"PrimeIntellect/intellect-3"}, str(pq))
    assert len(rows) == 1
    assert rows[0]["id"] == "PrimeIntellect/INTELLECT-3"
    assert mod._approx_params_billions(rows[0]["safetensors"]) == 106.85


def test_build_entry_ambiguous_canonical_emits_nothing(mod):
    """An ambiguous canonical gets no entry, not even weak params on its own
    repo: any hub-stats entry for it is read by the models.dev refresh as a
    claim on the near-duplicate pair's shared form."""
    aliases = {"microsoft-phi-3-mini-4k-instruct": "microsoft/Phi-3-mini-4k-instruct"}
    row = {
        "id": "microsoft/Phi-3-mini-4k-instruct",
        "author": "microsoft",
        "createdAt": datetime(2024, 4, 23),
        "tags": ["safetensors"],
        "cardData": None,
        "safetensors": {"total": 3_821_079_552},
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "downloadsAllTime": 1000,
        "likes": 50,
    }
    assert mod.build_entry(
        row, ORG_ALIAS_MAP, aliases,
        ambiguous_canonicals={"microsoft/Phi-3-mini-4k-instruct"},
    ) is None

    other_row = dict(row, id="unsloth/Phi-3-mini-4k-instruct")
    aliases_other = {**aliases, "unsloth-phi-3-mini-4k-instruct": "microsoft/Phi-3-mini-4k-instruct"}
    assert mod.build_entry(
        other_row, ORG_ALIAS_MAP, aliases_other,
        ambiguous_canonicals={"microsoft/Phi-3-mini-4k-instruct"},
    ) is None


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_hf_api_safetensors_handles_total_dtypes_errors_and_429_retry(mod):
    """Covers safetensors.total, multi-dtype sum, 401/403/404 skip, 429 retry, and auth header."""
    import io
    import urllib.error

    seen_headers: list[dict] = []

    def ok_total(req, timeout=15.0):
        seen_headers.append(dict(req.header_items()))
        return _FakeResponse({"safetensors": {"total": 14_660_000_000}})

    assert mod.fetch_hf_api_safetensors("microsoft/phi-4", token="hf_secret", opener=ok_total) == 14.66
    assert seen_headers[0].get("Authorization") == "Bearer hf_secret"

    def ok_dtypes(req, timeout=15.0):
        return _FakeResponse({"safetensors": {"parameters": {"BF16": 7_000_000_000, "F32": 240_000_000}}})

    assert mod.fetch_hf_api_safetensors("org/model", opener=ok_dtypes) == 7.24

    for code in (401, 403, 404):
        attempts = {"n": 0}

        def fail_once(req, timeout=15.0, c=code, a=attempts):
            a["n"] += 1
            raise urllib.error.HTTPError(req.full_url, c, "err", hdrs={}, fp=io.BytesIO(b""))

        assert mod.fetch_hf_api_safetensors("org/gated", opener=fail_once) is None
        assert attempts["n"] == 1, f"HTTP {code} must not retry"

    # 429 retries with Retry-After and succeeds on the second attempt.
    sleeps: list[float] = []
    calls = {"n": 0}

    def rate_limited_then_ok(req, timeout=15.0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", hdrs={"Retry-After": "0.5"}, fp=io.BytesIO(b""),
            )
        return _FakeResponse({"safetensors": {"total": 70_000_000_000}})

    assert mod.fetch_hf_api_safetensors(
        "LLM360/K2-V2-Instruct", opener=rate_limited_then_ok, sleep_fn=sleeps.append,
    ) == 70.0
    assert calls["n"] == 2
    assert sleeps == [0.5]


def test_backfill_params_via_hf_api_respects_curated_and_is_idempotent(mod):
    """Curated params_billions are never overwritten; repeated runs are identical."""
    responses = {
        "org/model-a": 7.24,
        "org/model-b": 14.66,
        "org/curated": 99.0,
    }
    candidates = {
        "org/model-b": ["org/model-b"],
        "org/model-a": ["org/model-a"],
        "org/curated": ["org/curated"],
    }

    def fake_fetch(repo_id, token=None):
        return responses.get(repo_id)

    first = mod.backfill_params_via_hf_api(
        candidates, curated_params_ids={"org/curated"}, limit=10, fetch_fn=fake_fetch,
    )
    second = mod.backfill_params_via_hf_api(
        candidates, curated_params_ids={"org/curated"}, limit=10, fetch_fn=fake_fetch,
    )
    assert first == second
    assert first == [
        {"id": "org/model-a", "weak": {"params_billions": 7.24}},
        {"id": "org/model-b", "weak": {"params_billions": 14.66}},
    ]


def test_fallback_api_values_stay_weak_and_skip_curated_null(mod, live_env, monkeypatch):
    """--fallback-api never queries an id whose params_billions is curated,
    explicit null included, and its values stay weak on an existing entry."""
    import yaml

    core = live_env["tmp"] / "core.yaml"
    core.write_text(yaml.safe_dump({"entries": [
        {"id": "acme/curated-null", "params_billions": None, "open_weights": True},
        {"id": "acme/open-model", "open_weights": True},
    ]}))
    missing = live_env["tmp"] / "missing.yaml"
    monkeypatch.setattr(mod, "CORE_PATH", core)
    monkeypatch.setattr(mod, "_MODEL_SOURCES", (core,))
    monkeypatch.setattr(mod, "_ALIAS_ENRICHMENTS", ())
    monkeypatch.setattr(mod, "ENRICH_PARAMS_PATH", missing)
    monkeypatch.setattr(mod, "ENRICH_UPSTREAM_PATH", missing)
    monkeypatch.setattr(mod, "query_hub_stats", lambda con, ids, source: [{"id": i} for i in sorted(ids)])
    monkeypatch.setattr(
        mod, "build_entry",
        lambda row, *a, **k: {"id": row["id"], "release_date": "2024-01-01", "review_status": "reviewed"},
    )
    queried: list[str] = []

    def fake_fetch(repo_id, token=None):
        queried.append(repo_id)
        return 7.24

    monkeypatch.setattr(mod, "fetch_hf_api_safetensors", fake_fetch)
    monkeypatch.setattr(
        "sys.argv",
        ["refresh_from_hub_stats.py", "--parquet-path", str(live_env["small"]), "--fallback-api"],
    )
    assert mod.main() == 0
    out = {e["id"]: e for e in yaml.safe_load(mod.MODELS_OUT_PATH.read_text())}
    assert queried == ["acme/open-model"]
    assert "params_billions" not in out["acme/curated-null"]
    assert "weak" not in out["acme/curated-null"]
    assert "params_billions" not in out["acme/open-model"]
    assert out["acme/open-model"]["weak"] == {"params_billions": 7.24}


def test_fallback_api_skips_ambiguous_canonicals(mod, live_env, monkeypatch):
    """--fallback-api skips a canonical whose normalized form another canonical
    also claims, as the hub-stats pass does: a row for it would let the
    models.dev reconciler strip the other canonical's alias."""
    import yaml

    core = live_env["tmp"] / "core.yaml"
    core.write_text(yaml.safe_dump({"entries": [
        {"id": "acme/Model-1", "open_weights": True},
        {"id": "acme/acme-model-1", "open_weights": False, "aliases": ["acme-model-1"]},
    ]}))
    missing = live_env["tmp"] / "missing.yaml"
    monkeypatch.setattr(mod, "CORE_PATH", core)
    monkeypatch.setattr(mod, "_MODEL_SOURCES", (core,))
    monkeypatch.setattr(mod, "_ALIAS_ENRICHMENTS", ())
    monkeypatch.setattr(mod, "ENRICH_PARAMS_PATH", missing)
    monkeypatch.setattr(mod, "ENRICH_UPSTREAM_PATH", missing)
    monkeypatch.setattr(mod, "query_hub_stats", lambda con, ids, source: [])
    assert "acme/Model-1" in mod.load_ambiguous_canonicals()
    queried: list[str] = []

    def fake_fetch(repo_id, token=None):
        queried.append(repo_id)
        return 7.24

    monkeypatch.setattr(mod, "fetch_hf_api_safetensors", fake_fetch)
    monkeypatch.setattr(
        "sys.argv",
        ["refresh_from_hub_stats.py", "--parquet-path", str(live_env["small"]), "--fallback-api"],
    )
    assert mod.main() == 0
    out = yaml.safe_load(mod.MODELS_OUT_PATH.read_text()) or []
    assert queried == []
    assert "acme/Model-1" not in {e["id"] for e in out}


def test_parquet_path_cli_reads_custom_local_parquet(mod, live_env, monkeypatch):
    """--parquet-path reads the specified local parquet without hitting live HF."""
    monkeypatch.setattr(
        "sys.argv",
        ["refresh_from_hub_stats.py", "--parquet-path", str(live_env["small"])],
    )
    assert mod.main() == 0
    assert live_env["calls"] == {"resolve": 0, "download": 0}
    sql = "\n".join(s for c in live_env["cons"] for s in c.sql)
    assert str(live_env["small"]) in sql


def test_no_hf_api_request_without_fallback_flag(mod, live_env, monkeypatch):
    """The scheduled refresh runs without --fallback-api and makes no HF API request."""
    def boom(*a, **k):
        raise AssertionError("HF API must not be queried without --fallback-api")

    monkeypatch.setattr(mod, "fetch_hf_api_safetensors", boom)
    monkeypatch.setattr(
        "sys.argv",
        ["refresh_from_hub_stats.py", "--parquet-path", str(live_env["small"])],
    )
    assert mod.main() == 0


def test_enrichment_alias_matches_only_as_written(mod):
    """A hand-written enrichment alias matches a hub id only as written, case
    aside: the Bedrock-style `nvidia/nvidia.nemotron-nano-12b-v2` must not
    claim the different repo `nvidia/NVIDIA-Nemotron-Nano-12B-v2`, which the
    normaliser folds to the same form."""
    index = mod.AliasIndex({
        "nvidia-nvidia-nemotron-nano-9b-v2": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    })
    index.cased["nvidia/nvidia.nemotron-nano-12b-v2"] = "nvidia.nemotron-nano-12b-v2"
    index.cased["ifm/k2-v2-instruct"] = "LLM360/K2-V2-Instruct"
    row = {
        "id": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "author": "nvidia",
        "createdAt": datetime(2025, 8, 18),
        "tags": ["safetensors"],
        "cardData": None,
        "safetensors": {"total": 8_888_000_000},
        "baseModels": {
            "relation": "finetune",
            "models": [{"id": "nvidia/NVIDIA-Nemotron-Nano-12B-v2"}],
        },
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "downloadsAllTime": 1000,
        "likes": 50,
    }
    e = mod.build_entry(row, ORG_ALIAS_MAP, index)
    assert e is not None
    assert "parents" not in e

    # Nor through the slugified second chance, which is not as written.
    underscored = dict(row, baseModels={
        "relation": "finetune",
        "models": [{"id": "nvidia/nvidia.nemotron_nano_12b_v2"}],
    })
    e = mod.build_entry(underscored, ORG_ALIAS_MAP, index)
    assert e is not None
    assert "parents" not in e

    # Nor through a date-stripped version candidate: a dated NVIDIA release
    # must not become a version of a third-party copy that an enrichment
    # alias names with NVIDIA's repo id.
    index.cased["nvidia/openreasoning-nemotron-32b"] = "pamanseau/OpenReasoning-Nemotron-32B"
    index["nvidia-openreasoning-nemotron-32b-1015"] = "nvidia/OpenReasoning-Nemotron-32B-1015"
    dated = dict(row, id="nvidia/OpenReasoning-Nemotron-32B-1015", baseModels=None)
    e = mod.build_entry(dated, ORG_ALIAS_MAP, index)
    assert e is not None
    assert "parents" not in e

    k2 = dict(row, id="IFM/K2-V2-Instruct", baseModels=None)
    e = mod.build_entry(k2, ORG_ALIAS_MAP, index)
    assert e is not None and e["id"] == "LLM360/K2-V2-Instruct"
