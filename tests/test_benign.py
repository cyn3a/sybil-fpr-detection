"""Tests for the ground-truth construction, including the fleet redefinition."""

from __future__ import annotations

import pandas as pd

from sybilfpr import benign as B


def make_registry_frames():
    """A registry shaped like the real one: many single-instance services, a
    handful of which belong to the same operator."""
    services = pd.DataFrame(
        [
            {"service_id": 1, "instances": ["0xa1"], "n_instances": 1,
             "state_name": "Deployed"},
            {"service_id": 2, "instances": ["0xa2"], "n_instances": 1,
             "state_name": "Deployed"},
            {"service_id": 3, "instances": ["0xa3"], "n_instances": 1,
             "state_name": "Deployed"},
            {"service_id": 4, "instances": ["0xb1", "0xb2"], "n_instances": 2,
             "state_name": "Deployed"},
            {"service_id": 5, "instances": ["0xc1"], "n_instances": 1,
             "state_name": "PreRegistration"},
        ]
    )
    operators = pd.DataFrame(
        [
            {"address": "0xa1", "operator": "0xop_alpha"},
            {"address": "0xa2", "operator": "0xop_alpha"},
            {"address": "0xa3", "operator": "0xop_alpha"},
            {"address": "0xb1", "operator": "0xop_beta"},
            {"address": "0xb2", "operator": "0xop_beta"},
            {"address": "0xc1", "operator": "0xop_gamma"},
        ]
    )
    owners = pd.DataFrame(
        [{"service_id": i, "service_owner": f"0xowner{i}"} for i in range(1, 6)]
    )
    return services, operators, owners


def build():
    services, operators, owners = make_registry_frames()
    flat = B.flatten_services(services)
    return B.define_fleets(B.attach_operators(flat, operators, owners))


def test_operator_fleet_definition_beats_the_service_level_filter():
    """Change 2, as a regression test.

    The service-level filter (`n_instances >= 2`) keeps only the two agents of
    service 4 and discards the operator running three single-instance services -
    which is how the original definition kept 32 of 1,862 addresses. The
    operator-level definition recovers them, because the operator, not the
    service, is the economic actor whose agents share a treasury.
    """
    benign = build()

    service_level = benign[benign.service_size >= 2]
    assert len(service_level) == 2

    fleet, solo = B.split_fleet_solo(benign)
    assert len(fleet) == 5  # alpha's three plus beta's two
    assert set(fleet.operator) == {"0xop_alpha", "0xop_beta"}
    assert set(solo.address) == {"0xc1"}


def test_no_addresses_are_discarded_by_the_fleet_split():
    benign = build()
    fleet, solo = B.split_fleet_solo(benign)
    assert len(fleet) + len(solo) == len(benign) == 6


def test_fleet_size_is_operator_wide_not_service_wide():
    benign = build().set_index("address")
    assert benign.loc["0xa1", "fleet_size"] == 3
    assert benign.loc["0xa1", "service_size"] == 1
    assert benign.loc["0xb1", "fleet_size"] == 2


def test_missing_operator_falls_back_to_service_owner():
    services, operators, owners = make_registry_frames()
    operators = operators[operators.address != "0xa1"]
    flat = B.flatten_services(services)
    benign = B.define_fleets(B.attach_operators(flat, operators, owners))
    assert benign.set_index("address").loc["0xa1", "operator"] == "0xowner1"


def test_addresses_are_lowercased_and_deduplicated():
    services = pd.DataFrame(
        [
            {"service_id": 1, "instances": ["0xAbC"], "n_instances": 1},
            {"service_id": 2, "instances": ["0xabc"], "n_instances": 1},
        ]
    )
    flat = B.flatten_services(services)
    assert list(flat.address) == ["0xabc"]


def test_filter_log_records_what_each_filter_removed():
    benign = build()
    filtered, log = B.apply_quality_filters(benign, require_live_state=True)
    assert len(filtered) == 5
    frame = log.to_frame()
    assert frame.iloc[0].removed == 1
    assert "Deployed" in frame.iloc[0]["filter"]


def test_overlap_between_the_two_sets_is_detectable():
    benign = build()
    malicious = pd.DataFrame({"address": ["0xa1", "0xzz"]})
    assert B.check_overlap(benign, malicious) == {"0xa1"}


def test_fleet_summary_reports_the_headline_counts(world):
    from sybilfpr import benign as mod

    flat = mod.flatten_services(world["services"])
    benign = mod.define_fleets(
        mod.attach_operators(flat, world["operators"], world["owners"])
    )
    summary = mod.fleet_summary(benign)
    assert summary["n_addresses"] == len(benign)
    assert summary["n_fleet_addresses"] + summary["n_solo_addresses"] == len(benign)
    assert summary["fleet_size_max"] >= 293
