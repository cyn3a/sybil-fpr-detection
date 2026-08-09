"""Tests for the evaluation layer — the statistics a reviewer will attack."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sybilfpr import evaluation as E


def fleet_frame(n_operators=10, per_operator=20):
    rows = []
    for op in range(n_operators):
        for i in range(per_operator):
            rows.append(
                {
                    "address": f"0x{op}_{i}",
                    "operator": f"0xop{op}",
                    "first_funder": f"0xfund{op}",
                    "kind": "fleet",
                }
            )
    return pd.DataFrame(rows)


def test_evaluate_reports_fpr_tpr_and_counts():
    benign = pd.DataFrame({"address": ["a", "b", "c", "d"]})
    malicious = pd.DataFrame({"address": ["x", "y"]})
    result = E.evaluate(
        lambda a: a in {"a", "b", "c"}, benign, lambda a: a == "x", malicious
    )
    assert result["FPR"] == pytest.approx(0.75)
    assert result["TPR"] == pytest.approx(0.5)
    assert result["precision_sampled"] == pytest.approx(1 / 4)


def test_evaluate_without_a_positive_class_still_gives_fpr():
    benign = pd.DataFrame({"address": ["a", "b"]})
    result = E.evaluate(lambda a: True, benign)
    assert result["FPR"] == 1.0
    assert "TPR" not in result


# ----------------------------------------------- clustered bootstrap


def test_clustered_bootstrap_is_wider_than_a_naive_address_interval():
    """Fleet members flag as a block, so they are not independent draws.

    Half the operators are flagged entirely, half not at all. Per-address
    binomial reasoning would see 200 independent coin flips and give a very
    tight interval; resampling operators correctly sees only 10.
    """
    fleet = fleet_frame(n_operators=10, per_operator=20)
    flagged_ops = {f"0xop{i}" for i in range(5)}
    flags = {r.address: int(r.operator in flagged_ops) for r in fleet.itertuples()}
    groups = dict(zip(fleet.address, fleet.operator))

    clustered = E.clustered_bootstrap_fpr(flags, groups, n_boot=4000, seed=1)
    naive_halfwidth = 1.96 * np.sqrt(0.5 * 0.5 / len(fleet))

    assert clustered["point"] == pytest.approx(0.5)
    assert clustered["n_clusters"] == 10
    clustered_halfwidth = (clustered["hi"] - clustered["lo"]) / 2
    assert clustered_halfwidth > 3 * naive_halfwidth


def test_bootstrap_interval_brackets_the_point_estimate():
    fleet = fleet_frame(n_operators=12, per_operator=5)
    flagged = {a for a in fleet.address if a.endswith("_0")}
    result = E.bootstrap_from_frame(lambda a: a in flagged, fleet, n_boot=2000)
    assert result["lo"] <= result["point"] <= result["hi"]


def test_addresses_without_an_operator_bootstrap_as_singletons():
    df = pd.DataFrame({"address": ["a", "b", "c"], "operator": [None, None, None]})
    result = E.bootstrap_from_frame(lambda a: a != "c", df, n_boot=500)
    assert result["n_clusters"] == 3


def test_bootstrap_is_reproducible_under_a_fixed_seed():
    fleet = fleet_frame(6, 4)
    flagged = {a for a in fleet.address if a.endswith("_1")}
    first = E.bootstrap_from_frame(lambda a: a in flagged, fleet, n_boot=800, seed=3)
    second = E.bootstrap_from_frame(lambda a: a in flagged, fleet, n_boot=800, seed=3)
    assert first == second


# ------------------------------------------------- operator-level FPR


def test_operator_fpr_counts_an_operator_once_one_wallet_is_flagged():
    """In deployment, one flagged wallet taints the whole operator."""
    fleet = fleet_frame(n_operators=10, per_operator=20)
    one_each = {f"0x{op}_0" for op in range(4)}
    result = E.operator_fpr(lambda a: a in one_each, fleet)
    # 4 of 200 addresses = 2% address-level, but 40% of operators are affected.
    assert result["operator_fpr"] == pytest.approx(0.4)
    assert result["n_operators_flagged"] == 4


# --------------------------------------------------------- by regime


def test_fpr_is_reported_separately_per_funding_regime():
    merged = pd.DataFrame(
        {
            "address": [f"0x{i}" for i in range(6)],
            "kind": ["fleet", "fleet", "fleet", "infrastructure",
                     "infrastructure", "mixed"],
        }
    )
    table = E.fpr_by_regime(lambda a: a != "0x0", merged).set_index("regime")
    assert table.loc["fleet", "fpr"] == pytest.approx(2 / 3)
    assert table.loc["infrastructure", "fpr"] == 1.0


def test_fpr_by_regime_requires_the_kind_column():
    with pytest.raises(ValueError, match="kind"):
        E.fpr_by_regime(lambda a: True, pd.DataFrame({"address": ["a"]}))


# --------------------------------------------------------- controls


def test_control_panel_contrasts_fleets_with_the_solo_negative_control():
    fleet = fleet_frame(8, 10)
    solo = pd.DataFrame(
        {"address": [f"0xsolo{i}" for i in range(40)],
         "operator": [f"0xsoloop{i}" for i in range(40)],
         "kind": ["fleet"] * 40, "first_funder": [f"0xf{i}" for i in range(40)]}
    )
    flagged = set(fleet.address)  # every fleet address, no solo address
    panel = E.control_panel(
        lambda a: a in flagged, fleet, solo, n_boot=300
    ).set_index("analysis")
    assert panel.loc["fleet (primary)", "fpr"] == 1.0
    assert panel.loc["solo (negative control)", "fpr"] == 0.0


def test_control_panel_adds_an_exclusion_arm_for_the_largest_funder():
    fleet = fleet_frame(4, 5)
    panel = E.control_panel(
        lambda a: True, fleet, fleet.head(0), big_funder="0xfund0", n_boot=200
    )
    row = panel[panel.analysis == "fleet, excl. largest"]
    assert len(row) == 1
    assert row.n.iloc[0] == 15


# ----------------------------------------------------------- sweep


def test_threshold_sweep_covers_every_k():
    benign = pd.DataFrame({"address": ["a", "b", "c"]})
    sweep = E.threshold_sweep(
        lambda k: (lambda a: k < 3), benign, ks=range(2, 6)
    )
    assert list(sweep.k) == [2, 3, 4, 5]
    assert sweep.iloc[0].FPR == 1.0
    assert sweep.iloc[-1].FPR == 0.0


# ------------------------------- coverage-conditional evaluation


class FundingDetector:
    """A funding-graph heuristic, for the coverage-asymmetry tests."""

    requires_funding = True
    name = "shared_funder"
    params = {"k": 5}

    def __init__(self, flagged):
        self._flagged = set(flagged)

    def flag_fn(self):
        return lambda a: a in self._flagged

    def describe(self):
        return "shared_funder(k=5)"


class BehaviouralDetector(FundingDetector):
    requires_funding = False
    name = "behavioural"


def populations(benign_coverage=0.91, malicious_coverage=0.62, seed=0):
    """Benign resolves well; malicious does not - the real asymmetry."""
    rng = np.random.default_rng(seed)
    benign = pd.DataFrame(
        {
            "address": [f"b{i}" for i in range(400)],
            "operator": [f"op{i % 40}" for i in range(400)],
        }
    )
    benign["first_funder"] = [
        f"f{i % 40}" if rng.random() < benign_coverage else None for i in range(400)
    ]
    malicious = pd.DataFrame({"address": [f"s{i}" for i in range(1000)]})
    malicious["first_funder"] = [
        f"m{i % 50}" if rng.random() < malicious_coverage else None
        for i in range(1000)
    ]
    return benign, malicious


def test_unresolved_addresses_are_excluded_not_counted_as_clean():
    """An address with no funding data is unclassifiable, not innocent.

    Coverage is asymmetric between the two populations, so scoring the
    unresolved as clean deflates TPR far more than FPR - making the heuristic
    look worse at catching Sybils than it is, in the direction that flatters
    the paper. This test pins the correction.
    """
    benign, malicious = populations()
    funded_b = [a for a, f in zip(benign.address, benign.first_funder) if f]
    funded_m = [a for a, f in zip(malicious.address, malicious.first_funder) if f]
    # Flag exactly 80% of the resolvable addresses in each population.
    flagged = set(funded_b[: int(len(funded_b) * 0.8)]) | set(
        funded_m[: int(len(funded_m) * 0.8)]
    )

    table = E.per_heuristic_table(
        {"shared_funder": FundingDetector(flagged)},
        benign,
        {"shared_funder": FundingDetector(flagged)},
        malicious,
        n_boot=100,
    ).iloc[0]

    assert table.TPR == pytest.approx(0.8, abs=0.02)
    assert table.FPR == pytest.approx(0.8, abs=0.02)
    assert table.n_malicious_excluded > 300
    assert table.coverage_conditional


def test_a_behavioural_heuristic_keeps_every_address():
    """Only funding-graph detectors need the restriction."""
    benign, malicious = populations()
    table = E.per_heuristic_table(
        {"behavioural": BehaviouralDetector(set(benign.address))},
        benign,
        {"behavioural": BehaviouralDetector(set())},
        malicious,
        n_boot=100,
    ).iloc[0]

    assert not table.coverage_conditional
    assert table.n_benign == len(benign)
    assert table.n_malicious == len(malicious)
    assert table.n_benign_excluded == 0


def test_excluded_counts_are_reported_for_transparency():
    benign, malicious = populations(benign_coverage=1.0, malicious_coverage=0.5)
    table = E.per_heuristic_table(
        {"shared_funder": FundingDetector(set())},
        benign,
        {"shared_funder": FundingDetector(set())},
        malicious,
        n_boot=100,
    ).iloc[0]
    assert table.n_benign_excluded == 0
    assert table.n_malicious_excluded == pytest.approx(500, abs=60)
