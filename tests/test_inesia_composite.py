"""INESIA's rows in the shared `hle`, `gpqa_diamond` and `IFEval` configs
form one composite, claimed per config by org, so their pages carry a
curated slug and title instead of `<config>--inesia` titled by the harness
name. Skips without fixtures."""
import json
from pathlib import Path

import pandas as pd
import pytest

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_COMPOSITES = _FIXTURES / "canonical_composites.parquet"

pytestmark = pytest.mark.skipif(
    not _COMPOSITES.exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)


def test_inesia_composite_claims_its_org_partitions():
    df = pd.read_parquet(_COMPOSITES)
    rows = df[df["id"] == "inesia-evaluations"]
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row["display_name"] == "INESIA evaluations"
    assert json.loads(row["source_configs"]) == [
        {"config": "hle", "org": "inesia"},
        {"config": "gpqa_diamond", "org": "inesia"},
        {"config": "IFEval", "org": "inesia"},
    ]
