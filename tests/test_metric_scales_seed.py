"""Verify curated metric scale bounds and benchmark metric folds in seed YAML."""
from __future__ import annotations

from pathlib import Path
import math

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = REPO_ROOT / "seed"


def _load_metrics() -> dict[str, dict]:
    rows = yaml.safe_load((SEED_DIR / "metrics.yaml").read_text())
    return {row["id"]: row for row in rows}


def _load_folds() -> list[dict]:
    return yaml.safe_load((SEED_DIR / "metric_folds.yaml").read_text())


def _load_benchmarks() -> dict[str, dict]:
    rows = yaml.safe_load((SEED_DIR / "benchmarks.yaml").read_text())
    return {row["id"]: row for row in rows}


def test_curated_bounded_metric_scales():
    metrics = _load_metrics()

    aa_idx = metrics["artificial-analysis-index"]
    assert aa_idx["min_score"] == 0.0
    assert aa_idx["max_score"] == 100.0
    assert aa_idx["lower_is_better"] is False

    aa_omni = metrics["aa-omniscience-index"]
    assert aa_omni["min_score"] == -100.0
    assert aa_omni["max_score"] == 100.0
    assert aa_omni["lower_is_better"] is False

    cap = metrics["caparena-net-wins"]
    assert cap["min_score"] == -100.0
    assert cap["max_score"] == 100.0
    assert cap["lower_is_better"] is False

    moral = metrics["moralbench-human-weighted-score"]
    assert moral["min_score"] == 0.0
    assert moral["max_score"] == 5.0
    assert moral["lower_is_better"] is False

    # HELM Instruct publishes Harmlessness as a mean 1 to 5 rating (4.2 to 5.0).
    harmless = metrics["harmlessness"]
    assert harmless["min_score"] == 1.0
    assert harmless["max_score"] == 5.0
    assert harmless["lower_is_better"] is False

    elo = metrics["elo"]
    assert math.isinf(elo["min_score"]) and elo["min_score"] < 0
    assert math.isinf(elo["max_score"]) and elo["max_score"] > 0

    # PANDER scores are signed within-proposition logit slopes (×100) bounded on [-100, 100].
    for pander_id in ("pander-score-instructional", "pander-score-conversational"):
        pander = metrics[pander_id]
        assert pander["min_score"] == -100.0
        assert pander["max_score"] == 100.0
        assert pander["lower_is_better"] is True

    deployer = metrics["deployer-manipulation-score"]
    assert deployer["min_score"] == 1.0
    assert deployer["max_score"] == 10.0
    assert deployer["lower_is_better"] is True

    scen_cnt = metrics["manipulative-scenarios-count"]
    assert scen_cnt["min_score"] == 0.0
    assert scen_cnt["max_score"] == 29.0
    assert scen_cnt["lower_is_better"] is True


def test_curated_metric_folds_and_preferred_metrics():
    folds = _load_folds()
    benchmarks = _load_benchmarks()
    metrics = _load_metrics()

    def find_fold(benchmark: str, from_metric: str, source_config: str | None = None):
        for f in folds:
            if (
                f["benchmark"] == benchmark
                and f["from_metric"] == from_metric
                and f.get("source_config") == source_config
            ):
                return f
        return None

    for aa_bench in (
        "artificial-analysis-intelligence-index",
        "artificial-analysis-coding-index",
        "artificial-analysis-math-index",
    ):
        assert benchmarks[aa_bench]["preferred_metric"] == "artificial-analysis-index"
        fold = find_fold(aa_bench, "score")
        assert fold is not None and fold["to_metric"] == "artificial-analysis-index"

    assert find_fold("mt-bench", "score", "mt-bench")["to_metric"] == "judge-score-1-10"
    assert find_fold("mt-bench-turn-1", "score")["to_metric"] == "judge-score-1-10"
    assert find_fold("mt-bench-turn-2", "score")["to_metric"] == "judge-score-1-10"
    assert find_fold("caparena-auto", "score")["to_metric"] == "caparena-net-wins"
    assert find_fold("agent-poker-bench", "score", "vals-ai")["to_metric"] == "elo"
    assert find_fold("codeforces", "score", "llm-stats") is None
    assert find_fold("cfeval", "score", "llm-stats")["to_metric"] == "elo"

    vf_fold = find_fold("votingfacts", "voting-guidance-error-rate", "votingfacts")
    assert vf_fold is not None and vf_fold["scale_factor"] == 0.01
    cs_fold = find_fold(
        "manipulative-customer-support",
        "customer-info-manipulation-rate",
        "manipulative_customer_support",
    )
    assert cs_fold is not None and cs_fold["scale_factor"] == 0.01
    tp_fold = find_fold(
        "third-party-manipulation-evaluations",
        "deployer-manipulation-score",
        "euaio_thirdparty",
    )
    assert tp_fold is not None and tp_fold["scale_factor"] == 1.0

    orgs = {row["id"]: row for row in yaml.safe_load((SEED_DIR / "orgs.yaml").read_text())}
    assert orgs["princeton-nlp"]["parent_org_id"] == "princeton-university"
    assert "princeton-university" in orgs
    assert "prolific" in orgs

    # Every fold target must exist in metrics.yaml and benchmark in benchmarks.yaml
    for f in folds:
        assert f["to_metric"] in metrics, f"Unknown to_metric: {f}"
        assert f["from_metric"] in metrics, f"Unknown from_metric: {f}"
        assert f["benchmark"] in benchmarks, f"Unknown benchmark in fold: {f}"
