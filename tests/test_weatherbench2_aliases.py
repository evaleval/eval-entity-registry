"""WeatherBench 2 is a single benchmark (`weatherbench2`) with 60 variable /
lead-time slices parented under it. All 60 raw EEE slugs resolve to their
canonical slice ids, and every slice declares `parent_benchmark_id = weatherbench2`.
Skips without fixtures."""
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from eval_entity_resolver import Resolver

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)

_DET_VARS = (
    "geopotential_500hpa",
    "humidity_700hpa",
    "precipitation_seeps",
    "surface_pressure",
    "temperature_2m",
    "temperature_850hpa",
    "wind_850hpa",
    "wind_speed_10m",
)
_CRPS_VARS = (
    "geopotential_500hpa_crps",
    "humidity_700hpa_crps",
    "temperature_850hpa_crps",
    "wind_speed_850hpa_crps",
)
_ALL_SLICE_SLUGS = [
    f"{v}_lead{d}d" for v in _DET_VARS for d in (1, 3, 5, 7, 10)
] + [
    f"{v}_lead{d}d" for v in _CRPS_VARS for d in (1, 3, 5, 10, 15)
]


@pytest.fixture(scope="module")
def resolver():
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.mark.parametrize("name", ["weatherbench2", "weatherbench-2", "WeatherBench 2"])
def test_weatherbench2_parent_resolves(resolver, name):
    assert resolver.resolve(name, "benchmark").canonical_id == "weatherbench2"


@pytest.mark.parametrize("raw_slug", _ALL_SLICE_SLUGS)
def test_weatherbench2_slice_resolves(resolver, raw_slug):
    expected = f"weatherbench2-{raw_slug.replace('_', '-')}"
    assert resolver.resolve(raw_slug, "benchmark", "weatherbench2").canonical_id == expected
    assert resolver.resolve(raw_slug, "benchmark").canonical_id == expected


def test_all_60_slices_parent_to_weatherbench2():
    table = pq.read_table(
        _FIXTURES / "canonical_benchmarks.parquet",
        columns=["id", "parent_benchmark_id"],
    )
    rows = dict(zip(table["id"].to_pylist(), table["parent_benchmark_id"].to_pylist()))
    assert rows["weatherbench2"] is None
    for raw_slug in _ALL_SLICE_SLUGS:
        cid = f"weatherbench2-{raw_slug.replace('_', '-')}"
        assert rows[cid] == "weatherbench2"
