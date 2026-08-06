"""Tests for the audited detectors.

These check the detectors are implemented *faithfully*. A weakened heuristic
would make the paper's result meaningless, so the tests assert that each one
really does fire on the pattern it claims to detect.
"""

from __future__ import annotations

import pandas as pd

from sybilfpr import heuristics as H


def funding_frame():
    """One 10-address fleet, one pair, one lone address."""
    rows = [{"address": f"0xa{i}", "first_funder": "0xtreasury",
             "first_funded_ts": 1000 + i * 60} for i in range(10)]
    rows += [{"address": f"0xb{i}", "first_funder": "0xsmall",
              "first_funded_ts": 5000 + i * 60} for i in range(2)]
    rows.append({"address": "0xc0", "first_funder": "0xsolo", "first_funded_ts": 9000})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ H1


def test_a_fleet_collapses_into_one_cluster():
    """The paper in one assertion: ten agents, one treasury, one accused ring."""
    clusters = H.build_funding_clusters(funding_frame())
    sizes = {clusters[f"0xa{i}"]["cluster_size"] for i in range(10)}
    ids = {clusters[f"0xa{i}"]["cluster_id"] for i in range(10)}
    assert ids == {clusters["0xa0"]["cluster_id"]}  # all one cluster
    assert sizes == {11}  # ten agents plus the treasury node


def test_size_basis_funded_excludes_the_funder_node():
    clusters = H.build_funding_clusters(funding_frame(), size_basis="funded")
    assert clusters["0xa0"]["cluster_size"] == 10


def test_cluster_threshold_flags_the_fleet_and_spares_the_pair():
    detector = H.SharedFunderHeuristic(funding_frame(), k=5)
    flag = detector.flag_fn()
    assert all(flag(f"0xa{i}") for i in range(10))
    assert not flag("0xb0")
    assert not flag("0xc0")


def test_lowering_k_widens_the_net_monotonically():
    df = funding_frame()
    counts = [
        len(H.SharedFunderHeuristic(df, k=k).flagged() & set(df.address))
        for k in (2, 5, 11, 12)
    ]
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] == 0  # no cluster reaches 12


def test_unknown_address_is_not_flagged():
    assert not H.SharedFunderHeuristic(funding_frame(), k=2).flag_fn()("0xzzz")


def test_addresses_without_a_funder_are_excluded_from_clustering():
    df = funding_frame()
    df.loc[len(df)] = {"address": "0xnofund", "first_funder": None,
                       "first_funded_ts": None}
    assert "0xnofund" not in H.build_funding_clusters(df)


# ------------------------------------------------------------ H2


def test_cofunding_flags_a_tight_deployment_window():
    """A fleet deployment funds every agent within minutes."""
    flagged = H.CoFundingWindowHeuristic(
        funding_frame(), window_hours=1, min_group=5
    ).flagged()
    assert {f"0xa{i}" for i in range(10)} <= flagged
    assert "0xb0" not in flagged


def test_cofunding_spares_addresses_funded_far_apart():
    df = pd.DataFrame(
        [{"address": f"0xd{i}", "first_funder": "0xslow",
          "first_funded_ts": i * 30 * 86400} for i in range(10)]
    )
    assert H.CoFundingWindowHeuristic(df, window_hours=24, min_group=5).flagged() == set()


def test_cofunding_respects_min_group():
    assert H.CoFundingWindowHeuristic(
        funding_frame(), window_hours=1, min_group=20
    ).flagged() == set()


# ------------------------------------------------------------ H3/H4


def activity_frame(n=20, gap_cv=0.1, lifespan=30.0, counterparties=2, n_tx=100):
    return pd.DataFrame(
        [
            {"address": f"0xa{i}", "n_tx": n_tx, "lifespan_days": lifespan,
             "n_counterparties": counterparties, "gap_cv": gap_cv,
             "gap_median": 300.0}
            for i in range(n)
        ]
    )


def test_behavioural_heuristic_flags_a_uniform_group():
    """Identical software on identical schedules is exactly what this looks for."""
    flagged = H.BehaviouralSimilarityHeuristic(activity_frame()).flagged()
    assert len(flagged) == 20


def test_behavioural_heuristic_spares_scattered_behaviour():
    import numpy as np

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        [
            {"address": f"0xs{i}", "n_tx": int(rng.integers(1, 10000)),
             "lifespan_days": float(rng.integers(1, 2000)),
             "n_counterparties": int(rng.integers(1, 500)),
             "gap_cv": float(rng.uniform(0, 8)), "gap_median": 1.0}
            for i in range(30)
        ]
    )
    flagged = H.BehaviouralSimilarityHeuristic(df, eps=0.15, min_samples=5).flagged()
    assert len(flagged) < len(df) / 2


def test_classic_rules_flag_a_legitimate_agent_by_design():
    """Young, purpose-built and running on a timer - which every honest agent
    fleet is, by construction. Guide 6.4."""
    agent = {"lifespan_days": 30, "n_counterparties": 3, "gap_cv": 0.1}
    assert H.classic_rule_row(agent)


def test_classic_rules_spare_an_old_diverse_wallet():
    veteran = {"lifespan_days": 900, "n_counterparties": 60, "gap_cv": 2.4}
    assert not H.classic_rule_row(veteran)


def test_classic_rules_need_all_three_conditions():
    assert not H.classic_rule_row(
        {"lifespan_days": 30, "n_counterparties": 50, "gap_cv": 0.1}
    )
    assert not H.classic_rule_row(
        {"lifespan_days": 400, "n_counterparties": 3, "gap_cv": 0.1}
    )


def test_classic_rules_treat_missing_data_as_not_flagged():
    assert not H.classic_rule_row({"lifespan_days": 30, "n_counterparties": 3})


# ------------------------------------------------------------ H5


def test_tracerank_scores_and_flags_a_tail():
    detector = H.TraceRankHeuristic(funding_frame(), percentile=50.0)
    flagged = detector.flagged()
    assert detector.scores_ is not None
    assert 0 < len(flagged) <= len(funding_frame())


# ------------------------------------------------------------ assembly


def test_build_detectors_returns_all_five():
    detectors = H.build_detectors(funding_frame(), activity_frame())
    assert set(detectors) == {
        "shared_funder", "cofunding_window", "behavioural",
        "classic_rules", "tracerank",
    }
    for detector in detectors.values():
        assert isinstance(detector.flagged(), set)
        assert detector.describe()


def test_detectors_tolerate_empty_inputs():
    empty_funding = pd.DataFrame(columns=["address", "first_funder", "first_funded_ts"])
    empty_activity = pd.DataFrame(
        columns=["address", "n_tx", "lifespan_days", "n_counterparties", "gap_cv"]
    )
    for detector in H.build_detectors(empty_funding, empty_activity).values():
        assert detector.flagged() == set()
