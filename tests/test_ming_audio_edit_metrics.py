"""The Ming-Freeform-Audio-Edit leaderboard's metric names (Papers with Code,
audio_editing) each resolve to their own metric entry. Skips without built
fixtures."""
from itertools import product
from pathlib import Path

import pandas as pd
import pytest
from eval_entity_resolver import Resolver

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)

# Every metric name the leaderboard's records carry.
_SEMANTIC = [
    f"Ming {version} {lang} {operation} {metric}"
    for version, lang, operation, metric in product(
        ["Basic", "Full"],
        ["ZH", "EN"],
        ["Deletion", "Insertion", "Substitution"],
        ["WER", "no-edit WER", "ACC", "SIM"],
    )
]
_ACOUSTIC = [
    f"Ming Acoustic {lang} {attribute} {metric}"
    for lang in ["ZH", "EN"]
    for attribute, metrics in [
        ("Pitch", ["WER", "SIM"]),
        ("Speed", ["WER", "SIM", "RDE"]),
        ("Volume", ["WER", "SIM", "RAE"]),
    ]
    for metric in metrics
]
_NAMES = _SEMANTIC + _ACOUSTIC


@pytest.fixture(scope="module")
def resolver():
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.fixture(scope="module")
def metrics():
    return pd.read_parquet(_FIXTURES / "canonical_metrics.parquet").set_index("id")


def test_the_leaderboard_has_64_metric_names():
    assert len(_NAMES) == len(set(_NAMES)) == 64


@pytest.mark.parametrize("name", _NAMES)
def test_ming_metric_name_resolves_to_its_own_entry(resolver, metrics, name):
    expected = name.lower().replace(" ", "-")
    assert resolver.resolve(name, "metric", "paperswithcode").canonical_id == expected
    row = metrics.loc[expected]
    kind = name.split()[-1]
    if kind == "SIM":
        assert (row.lower_is_better, row.min_score, row.max_score) == (False, 0.0, 1.0)
    elif kind == "ACC":
        assert (row.lower_is_better, row.min_score, row.max_score) == (False, 0.0, 100.0)
    else:  # WER, RDE, RAE: error rates in percent, no upper bound
        assert (row.lower_is_better, row.min_score, row.max_score) == (True, 0.0, float("inf"))


@pytest.mark.parametrize("bare,expected", [("WER", "wer"), ("SIM", "sim"), ("ACC", "accuracy")])
def test_bare_metric_names_are_not_shadowed(resolver, bare, expected):
    assert resolver.resolve(bare, "metric", "paperswithcode").canonical_id == expected
