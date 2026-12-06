"""Developer spellings observed in EEE records (a stated developer value or a
model id namespace) resolve to the organisation they name. Skips without
built fixtures."""
from pathlib import Path

import pytest
from eval_entity_resolver import Resolver

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytestmark = pytest.mark.skipif(
    not (_FIXTURES / "aliases.parquet").exists(),
    reason="fixtures not built; run `eval-entity-registry seed --local`",
)


@pytest.fixture(scope="module")
def resolver():
    return Resolver.from_parquet(str(_FIXTURES))


@pytest.mark.parametrize(
    "observed,expected",
    [
        # Vals: `ant/ling-3.0-flash-2607`, provider `Ant`.
        ("ant", "inclusionAI"),
        # `mosaicml/mpt-7b-instruct`, stated developer `MosaicML`.
        ("mosaicml", "databricks"),
        ("MosaicML", "databricks"),
        # `salesforce-sovereign-intelligence/SOV-Transcribe-1`.
        ("salesforce-sovereign-intelligence", "Salesforce"),
        # `stepfun-ai/Step-Audio-R1`.
        ("stepfun-ai", "stepfun"),
        # WeatherBench 2: `huawei/pangu-weather`, stated developer `Huawei`.
        ("huawei", "huawei"),
        ("Huawei", "huawei"),
        # `huawei-bayerlab/marigold-v2-0`.
        ("huawei-bayerlab", "huawei"),
        # `ServiceNow-AI/Apriel-1.5-15b-Thinker`.
        ("ServiceNow-AI", "servicenow"),
        # `Reson8/Rumble-2-Flash` and Vals' `reson8/resonant-1`.
        ("Reson8", "Reson8"),
        ("reson8", "Reson8"),
        # `OpenMOSS-Team/MOSS-TTS` and `openmoss-team/...moss-transcribe-diarize`.
        ("OpenMOSS-Team", "OpenMOSS-Team"),
        ("openmoss-team", "OpenMOSS-Team"),
    ],
)
def test_observed_developer_spelling_resolves(resolver, observed, expected):
    assert resolver.resolve(observed, "org").canonical_id == expected
