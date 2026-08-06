"""End-to-end tests over the synthetic world.

These exercise every offline stage in the order the guide runs them, and assert
the properties the paper depends on.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from sybilfpr import figures, pipeline, synthetic
from sybilfpr.cli import main


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One full offline run, reused by every assertion in this module."""
    from sybilfpr.config import Config

    base = tmp_path_factory.mktemp("world")
    config = Config(base=base).ensure_dirs()
    synthetic.write(config)
    pipeline.stage_benign(config)
    results = pipeline.stage_analyze(config, n_boot=500)
    features = pipeline.stage_features(config)
    return config, results, features


def test_synthetic_layout_matches_what_the_real_stages_write(tmp_path):
    from sybilfpr.config import Config

    config = Config(base=tmp_path).ensure_dirs()
    manifest = synthetic.write(config)
    assert manifest["synthetic"] is True
    for name in ("olas_services", "operators", "service_owners",
                 "first_funders", "activity", "hop_first_funders"):
        assert (config.base / "raw" / f"{name}.parquet").exists()
    assert (config.base / "processed" / "malicious_set.parquet").exists()


def test_the_benign_and_malicious_sets_are_disjoint(built):
    config, _, _ = built
    from sybilfpr.benign import check_overlap

    benign = pd.read_parquet(config.processed("benign_set.parquet"))
    malicious = pd.read_parquet(config.processed("malicious_set.parquet"))
    assert check_overlap(benign, malicious) == set()


def test_multi_agent_operators_share_a_funder(built):
    """Guide 4.7 — the check the whole paper rests on."""
    _, results, _ = built
    checks = results["shared_funder_checks"]
    assert checks["share_multiagent_operators_single_funder"] > 0.9


def test_the_shared_funder_heuristic_flags_most_of_a_benign_fleet(built):
    _, results, _ = built
    shared = next(r for r in results["per_heuristic"] if r["heuristic"] == "shared_funder")
    assert shared["FPR"] > 0.5
    assert shared["TPR"] > 0.5  # and it still catches real Sybils


def test_every_heuristic_gets_an_fpr_and_a_clustered_interval(built):
    _, results, _ = built
    assert len(results["per_heuristic"]) == 5
    for row in results["per_heuristic"]:
        assert row["ci_lo"] <= row["FPR"] <= row["ci_hi"] + 1e-9
        assert row["n_clusters"] < row["n_benign"]  # clustered, not per-address


def test_fpr_is_reported_separately_for_fleet_and_infrastructure(built):
    _, results, _ = built
    regimes = {r["regime"] for r in results["fpr_by_regime"]}
    assert {"fleet", "infrastructure"} <= regimes


def test_the_control_panel_includes_the_solo_negative_control(built):
    _, results, _ = built
    names = {r["analysis"] for r in results["controls"]}
    assert "solo (negative control)" in names
    assert "fleet (primary)" in names
    assert results["control_reading"]


def test_operator_level_fpr_is_reported_alongside_address_level(built):
    _, results, _ = built
    assert 0.0 <= results["operator_fpr"]["operator_fpr"] <= 1.0
    assert results["operator_fpr"]["n_operators"] > 1


def test_the_largest_fleet_audit_runs_and_reaches_a_verdict(built):
    _, results, _ = built
    audit = results["large_fleet_audit"]
    assert audit["verdict"] in {"legitimate", "reward_farming", "ambiguous"}
    assert audit["n_addresses"] >= 200


def test_a_dormant_large_fleet_is_caught_as_reward_farming(tmp_path):
    """Change 3's other branch: if those agents never transact they are Sybils
    inside the benign set and must be excluded."""
    from sybilfpr.config import Config

    config = Config(base=tmp_path).ensure_dirs()
    synthetic.write(config, synthetic.SyntheticSpec(large_fleet_dormant=True))
    pipeline.stage_benign(config)
    results = pipeline.stage_analyze(config, n_boot=200)
    assert results["large_fleet_audit"]["verdict"] == "reward_farming"


def test_the_threshold_sweep_covers_k_2_to_50(built):
    config, _, _ = built
    sweep = pd.read_csv(config.results("threshold_sweep.csv"))
    assert list(sweep.k) == list(range(2, 51))
    assert sweep.FPR.between(0, 1).all()


def test_legitimacy_features_reduce_the_fpr_structure_leaves(built):
    _, _, features = built
    rows = {r["feature_set"]: r for r in features["comparison"]}
    assert rows["structural only"]["FPR"] > rows["structural + legitimacy"]["FPR"]


def test_results_are_written_where_the_paper_expects_them(built):
    config, _, _ = built
    for name in ("analysis.json", "per_heuristic.csv", "fpr_by_regime.csv",
                 "controls.csv", "threshold_sweep.csv",
                 "funder_taxonomy_summary.csv", "feature_set_comparison.csv",
                 "ablation.csv"):
        assert config.results(name).exists(), name
    analysis = json.loads(config.results("analysis.json").read_text())
    assert analysis["config"]["etherscan_key"] == "<unset>"  # secrets redacted


def test_all_five_figures_render(built):
    config, _, _ = built
    made = figures.build_all(config)
    assert set(made) == {"fig1", "fig2", "fig3", "fig4", "fig5"}
    for name in ("fig1_fleet_star", "fig2_sweep", "fig3_per_heuristic",
                 "fig4_features", "fig5_before_after"):
        assert config.figures(f"{name}.png").stat().st_size > 1000


def test_cli_offline_runs_the_whole_chain(tmp_path):
    base = str(tmp_path / "cli")
    assert main(["--base", base, "synth"]) == 0
    assert main(["--base", base, "offline", "--n-boot", "200"]) == 0
    assert (tmp_path / "cli" / "figures" / "fig2_sweep.png").exists()


def test_cli_doctor_reports_missing_stages(tmp_path, capsys):
    main(["--base", str(tmp_path), "doctor"])
    out = capsys.readouterr().out
    assert "missing (run `sybilfpr registry`)" in out


def test_analysis_is_reproducible(tmp_path):
    from sybilfpr.config import Config

    config = Config(base=tmp_path).ensure_dirs()
    synthetic.write(config)
    pipeline.stage_benign(config)
    first = pipeline.stage_analyze(config, n_boot=400)
    second = pipeline.stage_analyze(config, n_boot=400)
    assert first["clustered_bootstrap"] == second["clustered_bootstrap"]
    assert first["per_heuristic"] == second["per_heuristic"]
