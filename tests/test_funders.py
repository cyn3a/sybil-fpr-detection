"""Tests for the funder taxonomy and the large-fleet audit."""

from __future__ import annotations

import pandas as pd
import pytest

from sybilfpr import funders


def merged_frame():
    """One fleet funder, one infrastructure funder, one singleton."""
    rows = []
    # A fleet funder: 20 addresses, all one operator.
    for i in range(20):
        rows.append({"address": f"0xf{i}", "first_funder": "0xfleet",
                     "service_id": i, "operator": "0xop_one"})
    # Infrastructure: 10 addresses, 10 unrelated operators.
    for i in range(10):
        rows.append({"address": f"0xi{i}", "first_funder": "0xinfra",
                     "service_id": 100 + i, "operator": f"0xop_{i}"})
    # A mixed funder: 10 addresses across 3 operators.
    for i in range(10):
        rows.append({"address": f"0xm{i}", "first_funder": "0xmixed",
                     "service_id": 200 + i, "operator": f"0xop_m{i % 3}"})
    rows.append({"address": "0xs0", "first_funder": "0xsingle",
                 "service_id": 300, "operator": "0xop_s"})
    return pd.DataFrame(rows)


def test_taxonomy_separates_fleets_from_infrastructure():
    """Cluster size cannot tell these apart; the operator ratio can."""
    profile = funders.build_funder_taxonomy(merged_frame()).set_index("first_funder")
    assert profile.loc["0xfleet", "kind"] == "fleet"
    assert profile.loc["0xinfra", "kind"] == "infrastructure"
    assert profile.loc["0xmixed", "kind"] == "mixed"
    assert profile.loc["0xsingle", "kind"] == "singleton"


def test_operator_ratio_is_the_discriminator():
    profile = funders.build_funder_taxonomy(merged_frame()).set_index("first_funder")
    assert profile.loc["0xfleet", "op_ratio"] == pytest.approx(1 / 20)
    assert profile.loc["0xinfra", "op_ratio"] == pytest.approx(1.0)


def test_a_big_cluster_alone_does_not_imply_a_fleet():
    """The 20-address fleet and the 10-address infrastructure funder both
    produce large clusters. Only the regime label distinguishes them."""
    profile = funders.build_funder_taxonomy(merged_frame())
    big = profile[profile.n_addrs >= 10]
    assert set(big.kind) == {"fleet", "infrastructure", "mixed"}


def test_taxonomy_thresholds_are_configurable_and_recorded():
    profile = funders.build_funder_taxonomy(
        merged_frame(), op_ratio_infra=0.2, min_operators_infra=3
    ).set_index("first_funder")
    # A looser threshold reclassifies the mixed funder as infrastructure.
    assert profile.loc["0xmixed", "kind"] == "infrastructure"


def test_tag_addresses_labels_unfunded_rows():
    merged = merged_frame()
    merged.loc[len(merged)] = {"address": "0xnone", "first_funder": None,
                               "service_id": 999, "operator": "0xop_n"}
    profile = funders.build_funder_taxonomy(merged)
    tagged = funders.tag_addresses(merged, profile).set_index("address")
    assert tagged.loc["0xnone", "kind"] == "unfunded"


def test_shared_funder_check_is_reported_per_operator():
    checks = funders.shared_funder_checks(merged_frame())
    # Every multi-agent operator here draws from exactly one funder.
    assert checks["share_multiagent_operators_single_funder"] == pytest.approx(1.0)


def test_shared_funder_check_falls_when_funding_is_diverse():
    merged = merged_frame()
    merged.loc[merged.address == "0xf0", "first_funder"] = "0xother"
    checks = funders.shared_funder_checks(merged)
    assert checks["share_multiagent_operators_single_funder"] < 1.0


# ------------------------------------------------------ large-fleet audit


def activity_frame(addresses, n_tx, lifespan=180.0, counterparties=4):
    return pd.DataFrame(
        [
            {"address": a, "n_tx": n_tx, "n_counterparties": counterparties,
             "lifespan_days": lifespan}
            for a in addresses
        ]
    )


def test_active_large_fleet_is_kept():
    merged = merged_frame()
    activity = pd.concat(
        [
            activity_frame([f"0xf{i}" for i in range(20)], n_tx=300),
            activity_frame([f"0xi{i}" for i in range(10)], n_tx=350),
        ]
    )
    verdict = funders.verify_large_fleet(merged, activity, funder="0xfleet")
    assert verdict.verdict == "legitimate"
    assert verdict.n_addresses == 20


def test_dormant_large_fleet_is_flagged_as_reward_farming():
    """Olas pays rewards per service, so a dormant many-service holder is a
    Sybil sitting inside the benign set and has to be excluded."""
    merged = merged_frame()
    activity = pd.concat(
        [
            activity_frame([f"0xf{i}" for i in range(20)], n_tx=0, lifespan=0),
            activity_frame([f"0xi{i}" for i in range(10)], n_tx=350),
        ]
    )
    verdict = funders.verify_large_fleet(merged, activity, funder="0xfleet")
    assert verdict.verdict == "reward_farming"
    assert verdict.zero_activity_in_fleet == 1.0


def test_partially_active_fleet_is_ambiguous():
    """Below the dormancy threshold but far below the rest on activity.

    Neither branch should claim this one; it goes to the sensitivity analysis
    and gets reported both ways.
    """
    merged = merged_frame()
    fleet_addrs = [f"0xf{i}" for i in range(20)]
    activity = pd.concat(
        [
            activity_frame(fleet_addrs[:8], n_tx=0, lifespan=0),
            activity_frame(fleet_addrs[8:], n_tx=5, lifespan=10),
            activity_frame([f"0xi{i}" for i in range(10)], n_tx=350),
        ]
    )
    verdict = funders.verify_large_fleet(merged, activity, funder="0xfleet")
    assert verdict.verdict == "ambiguous"
    assert verdict.zero_activity_in_fleet == pytest.approx(0.4)


def test_audit_defaults_to_the_largest_cluster():
    merged = merged_frame()
    activity = activity_frame(list(merged.address), n_tx=100)
    assert funders.verify_large_fleet(merged, activity).funder == "0xfleet"


def test_activity_sample_is_deterministic():
    calls = []

    def fetch(address):
        calls.append(address)
        return {"address": address, "n_tx": 1}

    addresses = [f"0x{i}" for i in range(100)]
    first = funders.activity_sample(addresses, fetch, n=10, seed=1)
    second = funders.activity_sample(addresses, fetch, n=10, seed=1)
    assert len(first) == 10
    assert list(first.address) == list(second.address)
