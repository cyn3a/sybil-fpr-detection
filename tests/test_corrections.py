"""Regression tests for the extraction, set-hygiene and resampling corrections,
and for the robustness tables added alongside them."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sybilfpr import benign as B
from sybilfpr import evaluation as E
from sybilfpr import funders, hop, pipeline, synthetic
from sybilfpr.addresses import PRECOMPILES, RESERVED_ADDRESSES, ZERO_ADDRESS, is_reserved
from sybilfpr.cli import main
from sybilfpr.config import Config

ADDR_A = "0x" + "1a" * 20
ADDR_B = "0x" + "2b" * 20
TX_HASH = "0x" + "c3" * 32


# ------------------------------------------------------- address extraction


def test_a_transaction_hash_is_not_an_address():
    """The first 40 hex digits of a 64-digit hash used to be extracted."""
    assert hop.extract_addresses(f"see tx {TX_HASH} for proof") == []
    assert hop.extract_addresses(f"https://etherscan.io/tx/{TX_HASH}") == []


def test_only_exactly_forty_hex_digits_match():
    assert hop.extract_addresses(ADDR_A + "f") == []          # 41 digits
    assert hop.extract_addresses("0x" + "1a" * 19) == []       # 38 digits
    assert hop.extract_addresses("ab" + ADDR_A) == []          # hex digit before
    assert hop.extract_addresses(f"({ADDR_A}), {ADDR_B}.") == [ADDR_A, ADDR_B]
    assert hop.extract_addresses(f"{ADDR_A}\n{TX_HASH}\n{ADDR_B}") == [ADDR_A, ADDR_B]


def test_case_variants_of_one_address_are_one_address():
    """Lower-casing happens before de-duplication, not after."""
    text = f"{ADDR_A} and again {ADDR_A.upper().replace('0X', '0x')}"
    assert hop.extract_addresses(text) == [ADDR_A]

    issues = [{"number": 7, "title": "t", "body": text}]
    reported = hop.extract_reported_addresses(None, issues, comments={})
    assert list(reported.address) == [ADDR_A]
    assert not reported.duplicated(["address", "issue"]).any()


def test_zero_address_and_precompiles_never_enter_the_adversarial_set():
    assert len(PRECOMPILES) == 10
    assert "0x" + "0" * 39 + "a" in PRECOMPILES and "0x" + "0" * 39 + "b" not in PRECOMPILES
    assert is_reserved(ZERO_ADDRESS.upper().replace("0X", "0x"))
    text = " ".join(sorted(RESERVED_ADDRESSES)) + " " + ADDR_A
    assert hop.extract_addresses(text) == [ADDR_A]

    # ...including when the set is rebuilt from a table written before the fix.
    stale = pd.DataFrame(
        [
            {"address": "0x" + "0" * 39 + "1", "issue": 1, "report_title": "r",
             "still_eligible": False},
            {"address": ADDR_A, "issue": 1, "report_title": "r", "still_eligible": False},
        ]
    )
    assert list(hop.build_malicious_set(stale).address) == [ADDR_A]


def test_saved_comments_make_extraction_offline_and_record_provenance():
    issues = [{"number": 5, "title": "ring", "body": f"body {ADDR_A}", "comments": 1}]
    comments = {"5": [{"body": f"comment {ADDR_B} and {TX_HASH}"}]}
    reported = hop.extract_reported_addresses(None, issues, comments=comments)
    by_addr = reported.set_index("address")
    assert set(by_addr.index) == {ADDR_A, ADDR_B}
    assert by_addr.loc[ADDR_A, "in_body"] and not by_addr.loc[ADDR_A, "in_comments"]
    assert by_addr.loc[ADDR_B, "in_comments"] and not by_addr.loc[ADDR_B, "in_body"]


class _Client(hop.GitHubClient):
    def __init__(self, threads, broken=()):
        super().__init__(token="", pause=0.0)
        self.threads, self.broken = threads, set(broken)

    def paginate(self, path, per_page=100, **params):
        number = int(path.split("/issues/")[1].split("/")[0])
        if number in self.broken:
            raise RuntimeError("401 Unauthorized")
        return self.threads.get(number, [])


def test_a_comment_thread_that_cannot_be_fetched_is_recorded_not_skipped():
    issues = [
        {"number": 1, "title": "a", "body": "", "comments": 2},
        {"number": 2, "title": "b", "body": "", "comments": 1},
        {"number": 3, "title": "c", "body": "", "comments": 0},
    ]
    client = _Client({1: [{"body": ADDR_A, "id": 9, "user": {"login": "x"}}]}, broken={2})
    comments, failures = hop.fetch_issue_comments(client, issues)
    assert set(comments) == {"1"} and set(failures) == {"2"}
    assert "user" not in hop.slim_comments(comments)["1"][0]

    with pytest.raises(RuntimeError, match="comment thread"):
        hop.extract_reported_addresses(client, issues)


# ----------------------------------------------------------- control set


def test_the_zero_address_is_not_a_control_agent():
    services = pd.DataFrame(
        [
            {"service_id": 1, "instances": [ZERO_ADDRESS]},
            {"service_id": 2, "instances": [ZERO_ADDRESS, "0xA1", "0x" + "0" * 39 + "4"]},
            {"service_id": 3, "instances": ["0xb1", "0xb2"]},
        ]
    )
    flat = B.flatten_services(services)
    assert sorted(flat.address) == ["0xa1", "0xb1", "0xb2"]
    # A reserved address does not count towards the size of its service.
    assert flat.set_index("address").service_size.to_dict() == {"0xa1": 1, "0xb1": 2, "0xb2": 2}
    assert len(B.flatten_services(services, drop_reserved=False)) == 5

    facts = B.registry_facts(services, pd.DataFrame(), flat)
    assert facts["n_service_ids_queried"] == 3
    assert facts["n_services_only_reserved_instances"] == 1
    assert facts["n_services_two_or_more_instances"] == 1


def test_bond_facts_count_one_base_unit_bonds():
    benign = pd.DataFrame(
        {"address": ["a", "b", "c"], "operator": ["0xOP", "0xop", "0xother"],
         "service_id": [1, 2, 3], "service_size": [1, 1, 1]}
    )
    bonds = pd.DataFrame(
        {"operator": ["0xop", "0xop", "0xother", "0xgone"],
         "service_id": [1, 2, 3, 9], "bond": [1, 10**16, 1, 1]}
    )
    facts = B.registry_facts(
        pd.DataFrame({"service_id": [1, 2, 3], "instances": [["a"], ["b"], ["c"]]}),
        bonds, benign, {"big": "0xop"},
    )["bonds"]
    assert facts["n_bonds"] == 3 and facts["n_bond_exactly_one_base_unit"] == 2
    assert facts["big"]["n_bonds"] == 2 and facts["big"]["n_bond_exactly_one_base_unit"] == 1


# --------------------------------------------------------------- statistics


def _populations():
    benign = pd.DataFrame(
        {"address": [f"b{o}_{i}" for o in range(8) for i in range(6)],
         "operator": [f"op{o}" for o in range(8) for i in range(6)]}
    )
    malicious = pd.DataFrame(
        {"address": [f"m{r}_{i}" for r in range(12) for i in range(10)],
         "issue": [r for r in range(12) for i in range(10)]}
    )
    b_flag = lambda a: int(a.split("_")[0][1:]) < 6          # 6 of 8 operators  # noqa: E731
    m_flag = lambda a: int(a.split("_")[0][1:]) % 2 == 0     # half the reports  # noqa: E731
    return benign, malicious, b_flag, m_flag


def test_balanced_accuracy_interval_resamples_both_populations():
    benign, malicious, b_flag, m_flag = _populations()
    out = E.paired_bootstrap(b_flag, benign, m_flag, malicious, n_boot=2000, seed=42)
    assert out["FPR"] == pytest.approx(0.75) and out["TPR"] == pytest.approx(0.5)
    assert out["balanced_accuracy"] == pytest.approx(0.375)
    assert out["fpr_minus_tpr"] == pytest.approx(0.25)
    assert out["ba_ci_lo"] < 0.375 < out["ba_ci_hi"]
    assert out["n_control_clusters"] == 8 and out["n_adversarial_clusters"] == 12

    # The control side is the existing operator-clustered bootstrap, unchanged.
    fpr_only = E.bootstrap_from_frame(b_flag, benign, n_boot=2000, seed=42)
    assert (out["fpr_ci_lo"], out["fpr_ci_hi"]) == (fpr_only["lo"], fpr_only["hi"])

    # The adversarial side is clustered by report: far wider than per address.
    per_address = E.paired_bootstrap(
        b_flag, benign, m_flag, malicious.drop(columns="issue"), n_boot=2000, seed=42
    )
    assert (out["tpr_ci_hi"] - out["tpr_ci_lo"]) > 2 * (
        per_address["tpr_ci_hi"] - per_address["tpr_ci_lo"]
    )
    assert out == E.paired_bootstrap(b_flag, benign, m_flag, malicious, n_boot=2000, seed=42)


def test_cluster_size_auc_reports_direction_and_distance():
    out = E.cluster_size_auc([10, 10, 10, 1], [1, 1, 1, 10])
    assert out["auc_raw"] == pytest.approx(4 / 16)            # control is larger
    assert out["auc_folded"] == pytest.approx(12 / 16)
    assert E.cluster_size_auc([1, 2], [3, 4])["auc_raw"] == 1.0
    assert np.isnan(E.cluster_size_auc([], [1])["auc_raw"])


def test_solo_rate_is_given_on_both_denominators_and_clustered_by_funder():
    rows = [{"address": f"s{i}", "operator": f"op{i}", "first_funder": "0xinfra"}
            for i in range(30)]
    rows += [{"address": f"t{i}", "operator": f"opt{i}", "first_funder": f"0xf{i}"}
             for i in range(60)]
    rows += [{"address": f"u{i}", "operator": f"opu{i}", "first_funder": None}
             for i in range(10)]
    solo = pd.DataFrame(rows)
    table = E.solo_rate_table(lambda a: a.startswith("s"), solo, n_boot=2000).set_index("basis")
    everyone, resolved = table.loc["all single-agent addresses"], table.loc["resolved funder only"]
    assert (everyone.n, everyone.flagged, resolved.n, resolved.flagged) == (100, 30, 90, 30)
    assert resolved.rate == pytest.approx(30 / 90)
    assert everyone.n_funder_clusters == 71 and everyone.n_operator_clusters == 100
    # Thirty flags from one funder are one observation, not thirty.
    assert everyone.ci_lo_by_funder == 0.0
    assert everyone.ci_lo_by_operator > 0.15


def test_seed_sensitivity_reports_one_interval_per_seed():
    benign, _, b_flag, _ = _populations()
    table = E.seed_sensitivity(b_flag, {"x": benign}, seeds=(0, 1, 42), n_boot=500)
    assert list(table.seed) == [0, 1, 42]
    assert table.fpr.nunique() == 1 and table.ci_lo.nunique() > 1
    again = E.bootstrap_from_frame(b_flag, benign, n_boot=500, seed=1)
    assert table.set_index("seed").loc[1, "ci_lo"] == again["lo"]


class _Detector:
    def __init__(self, flagged):
        self._flagged = set(flagged)

    def flag_fn(self):
        return lambda a: a in self._flagged


def test_activity_conditional_table_drops_addresses_with_no_recorded_activity():
    fleet = pd.DataFrame({"address": ["a", "b", "c", "d"], "operator": ["o1", "o1", "o2", "o2"]})
    malicious = pd.DataFrame({"address": ["m1", "m2", "m3", "m4"], "issue": [1, 1, 2, 2]})
    activity = pd.DataFrame({"address": ["a", "b", "c", "d"], "n_tx": [5, 0, 3, 2]})
    hop_activity = pd.DataFrame({"address": ["m1", "m2", "m3", "m4"], "n_tx": [0, 0, 4, 1]})
    seen = []

    def refit(act):
        seen.append(sorted(act.address))
        return _Detector(act.address)        # flags every active address

    table = E.activity_conditional_table(
        fleet, malicious, activity, hop_activity,
        {"behavioural": _Detector({"a", "b"}), "funding": _Detector(set())},
        {"behavioural": _Detector({"m1", "m2", "m3"})},
        refit={"behavioural": refit}, n_boot=200,
    ).set_index("variant")
    assert seen == [["a", "c", "d"], ["m3", "m4"]]
    existing, refitted = table.loc["existing_flags"], table.loc["refit_active"]
    assert (existing.n_benign, existing.n_malicious) == (3, 2)
    assert existing.FPR == pytest.approx(1 / 3) and existing.TPR == pytest.approx(0.5)
    assert existing.balanced_accuracy == pytest.approx((0.5 + 1 - 1 / 3) / 2)
    assert (existing.n_operators_flagged, existing.n_operators) == (1, 2)
    assert refitted.FPR == 1.0 and refitted.TPR == 1.0


# ------------------------------------------------------------- funders


def test_figure_one_operator_is_the_largest_readable_fleet():
    rows = [{"address": f"big{i}", "operator": "big", "first_funder": "f"} for i in range(60)]
    rows += [{"address": f"mid{i}", "operator": "mid", "first_funder": "g"} for i in range(20)]
    rows += [{"address": f"sm{i}", "operator": "small", "first_funder": "h"} for i in range(6)]
    rows += [{"address": f"un{i}", "operator": "unresolved", "first_funder": None} for i in range(30)]
    assert funders.representative_fleet_operator(pd.DataFrame(rows)) == "mid"


def test_funding_profile_separates_pooled_from_fully_searched_shares():
    ts_2021, ts_2022 = 1625097600, 1656633600
    table = pd.DataFrame(
        [
            {"address": "a", "first_funder": "f", "first_funded_ts": ts_2021,
             "funding_chain": 1, "chains_searched": "1"},
            {"address": "b", "first_funder": "f", "first_funded_ts": ts_2021,
             "funding_chain": 1, "chains_searched": "1"},
            {"address": "c", "first_funder": "g", "first_funded_ts": ts_2022,
             "funding_chain": 100, "chains_searched": "1,100"},
            {"address": "d", "first_funder": "g", "first_funded_ts": ts_2022,
             "funding_chain": 1, "chains_searched": "1,100"},
            {"address": "e", "first_funder": None, "first_funded_ts": None,
             "funding_chain": None, "chains_searched": "1,100"},
        ]
    )
    activity = pd.DataFrame(
        {"address": ["a", "b", "c", "d", "e", "stranger"], "n_tx": [3, 0, 1, 1, 0, 0],
         "n_tx_external": [1000, 0, 1, 1, 0, 0], "n_tx_internal": [0, 0, 0, 0, 0, 0]}
    )
    profile = funders.funding_profile(table, activity)
    assert profile["n_resolved"] == 4 and profile["coverage"] == pytest.approx(0.8)
    assert profile["funding_chain_pooled"]["1"]["share_of_resolved"] == pytest.approx(0.75)
    assert profile["n_searched_per_chain"] == {"1": 5, "100": 3}
    full = profile["searched_all_chains"]
    assert full["n_addresses"] == 3 and full["n_resolved"] == 2
    assert full["funding_chain"]["100"]["share_of_resolved"] == pytest.approx(0.5)
    assert profile["first_funded_year"]["2021"]["n"] == 2
    assert profile["n_no_recorded_transactions"] == 2 and profile["n_at_record_cap"] == 1


def test_largest_fleet_audit_also_compares_against_every_remaining_address():
    rows = [{"address": f"f{i}", "first_funder": "big", "operator": "op"} for i in range(10)]
    rows += [{"address": f"r{i}", "first_funder": f"x{i}", "operator": f"o{i}"} for i in range(6)]
    rows += [{"address": f"u{i}", "first_funder": None, "operator": f"p{i}"} for i in range(4)]
    merged = pd.DataFrame(rows)
    activity = pd.DataFrame(
        {"address": merged.address,
         "n_tx": [1000] * 10 + [100] * 6 + [0] * 4,
         "n_tx_external": [1000] * 5 + [500] * 5 + [100] * 6 + [0] * 4,
         "n_tx_internal": [0] * 20,
         "n_counterparties": 2, "lifespan_days": 10.0}
    )
    verdict = funders.verify_large_fleet(merged, activity)
    assert verdict.zero_activity_elsewhere == 0.0            # resolved remainder
    assert verdict.detail["zero_activity_all_remaining"] == pytest.approx(0.4)
    assert verdict.detail["n_all_remaining"] == 10
    assert verdict.detail["share_at_record_cap_fleet"] == pytest.approx(0.5)
    assert verdict.detail["comparison_all_remaining"]["rest"]["n_tx"] == 100


# ------------------------------------------------------------- pipeline


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    config = Config(base=tmp_path_factory.mktemp("corrections")).ensure_dirs()
    synthetic.write(config)
    pipeline.stage_benign(config)
    return config, pipeline.stage_analyze(config, n_boot=300)


def test_every_table_uses_the_full_number_of_resamples(tmp_path, monkeypatch):
    """The per-heuristic table and the control panel used to get n_boot // 5."""
    config = Config(base=tmp_path).ensure_dirs()
    synthetic.write(config)
    pipeline.stage_benign(config)

    seen: dict[str, list[int]] = {"table": [], "panel": []}
    real_table, real_panel = E.per_heuristic_table, E.control_panel

    def table(*args, **kwargs):
        seen["table"].append(kwargs.get("n_boot"))
        return real_table(*args, **kwargs)

    def panel(*args, **kwargs):
        seen["panel"].append(kwargs.get("n_boot"))
        return real_panel(*args, **kwargs)

    monkeypatch.setattr(E, "per_heuristic_table", table)
    monkeypatch.setattr(E, "control_panel", panel)
    results = pipeline.stage_analyze(config, n_boot=250)
    assert set(seen["table"]) == {250} and seen["panel"] == [250]

    # Same resamples, same seed: the table's H1 interval is the headline one.
    h1 = next(r for r in results["per_heuristic"] if r["heuristic"] == "shared_funder")
    headline = results["clustered_bootstrap_evaluable"]
    assert (h1["ci_lo"], h1["ci_hi"]) == (headline["lo"], headline["hi"])
    primary = next(r for r in results["controls"] if r["analysis"] == "fleet (primary)")
    assert (primary["ci_lo"], primary["ci_hi"]) == (
        results["clustered_bootstrap"]["lo"], results["clustered_bootstrap"]["hi"]
    )


def test_the_robustness_tables_are_written(analysed):
    config, results = analysed
    for name in ("balanced_accuracy.csv", "per_heuristic_excl_largest.csv",
                 "activity_conditional.csv", "cluster_size_auc.csv", "solo_h1.csv",
                 "h1_excl_largest_seeds.csv", "threshold_sweep_resolved.csv",
                 "regime_by_population.csv"):
        assert config.results(name).exists(), name

    ba = pd.read_csv(config.results("balanced_accuracy.csv"))
    main_table = pd.read_csv(config.results("per_heuristic.csv"))
    assert list(ba.heuristic) == list(main_table.heuristic)
    assert np.allclose(ba.balanced_accuracy, (main_table.TPR + 1 - main_table.FPR) / 2)
    assert np.allclose(ba.fpr_ci_lo, main_table.ci_lo) and np.allclose(ba.fpr_ci_hi, main_table.ci_hi)
    assert (ba.ba_ci_lo <= ba.balanced_accuracy).all() and (ba.balanced_accuracy <= ba.ba_ci_hi).all()
    assert (ba.n_boot == 300).all() and (ba.seed == 42).all()

    excl = pd.read_csv(config.results("per_heuristic_excl_largest.csv"))
    assert len(excl) == 5 and (excl.n_benign < main_table.n_benign).all()
    assert (excl.n_malicious == main_table.n_malicious).all()
    assert {"ci_lo", "ci_hi", "operator_fpr", "balanced_accuracy"} <= set(excl.columns)
    largest = results["largest_operator"]
    assert (main_table.n_benign - excl.n_benign).max() == largest["n_instances"]

    auc = pd.read_csv(config.results("cluster_size_auc.csv"))
    assert len(auc) == 3 and (auc.auc_folded >= 0.5).all()
    assert np.allclose(auc.auc_folded, np.maximum(auc.auc_raw, 1 - auc.auc_raw))

    seeds = pd.read_csv(config.results("h1_excl_largest_seeds.csv"))
    assert sorted(seeds.seed.unique()) == [0, 1, 2, 3, 42] and seeds.basis.nunique() == 2

    sweep = pd.read_csv(config.results("threshold_sweep_resolved.csv"))
    assert list(sweep.k) == list(range(2, 51))
    assert (sweep.FPR[sweep.k == 2] == 1.0).all()       # every resolved address, k=2
    assert (sweep.n_benign_excl_largest < sweep.n_benign).all()

    conditional = pd.read_csv(config.results("activity_conditional.csv"))
    assert set(conditional.variant) == {"existing_flags", "refit_active"}
    assert set(conditional.heuristic) == {"behavioural", "classic_rules"}

    levels = results["operator_level_h1"]
    assert levels["all_fleet_operators"]["n_operators"] >= (
        levels["operators_with_resolved_instance"]["n_operators"]
    )
    assert set(results["fig1_operator"]["flagged"]) == set(main_table.heuristic)
    assert results["funding_profile"]["adversarial"]["n_addresses"] > 0
    assert results["registry_facts"]["n_service_ids_queried"] > 0


def test_stale_collection_rows_do_not_leak_into_either_population(tmp_path):
    """A removed address still has funder and activity rows on disk."""
    config = Config(base=tmp_path).ensure_dirs()
    synthetic.write(config)
    pipeline.stage_benign(config)
    clean = pipeline.load_analysis_inputs(config)

    for name, key in (("hop_first_funders.parquet", "hop_first_funders"),
                      ("hop_activity.parquet", "hop_activity"),
                      ("first_funders.parquet", "first_funders"),
                      ("activity.parquet", "activity")):
        table = pd.read_parquet(config.raw(name))
        ghost = table.iloc[[0]].assign(address="0x" + "0" * 39 + "1")
        pd.concat([table, ghost], ignore_index=True).to_parquet(config.raw(name), index=False)
        assert len(pipeline.load_analysis_inputs(config)[key]) == len(clean[key])


def _write_hop_fixture(config):
    still_eligible = "0x" + "3c" * 20
    never_adjudicated = "0x" + "4d" * 20
    fragment = TX_HASH[:42]
    precompile = "0x" + "0" * 39 + "2"
    issues = [
        {"number": 1, "title": "ring one", "state": "closed", "comments": 1,
         "body": f"{ADDR_A} {ADDR_A.upper().replace('0X', '0x')} {TX_HASH} {precompile}"},
        {"number": 2, "title": "ring two", "state": "closed", "comments": 1,
         "body": f"{still_eligible}"},
    ]
    config.raw("hop_issues.json").write_text(json.dumps(issues), encoding="utf-8")
    config.raw("hop_issue_comments.json").write_text(
        json.dumps({"1": [{"body": f"{ADDR_B} {never_adjudicated}"}]}), encoding="utf-8"
    )
    old = [ADDR_A, ADDR_B, fragment, precompile]
    pd.DataFrame(
        {"address": old + [still_eligible], "issue": [1, 1, 1, 1, 2],
         "report_title": "r", "issue_state": "closed",
         "still_eligible": [False] * 4 + [True]}
    ).to_parquet(config.raw("hop_adjudicated.parquet"), index=False)
    pd.DataFrame(
        {"address": old, "issue": 1, "report_title": "r", "label": "sybil",
         "source": "hop_valid_report"}
    ).to_parquet(config.processed("malicious_set.parquet"), index=False)
    pd.DataFrame(
        {"address": old, "first_funder": ["f", None, "f", "f"],
         "first_funded_ts": [1.0, None, 2.0, 3.0],
         "funding_chain": [1, None, 1, 100], "chains_searched": ["1", "1", "1,100", "1,100"]}
    ).to_parquet(config.raw("hop_first_funders.parquet"), index=False)
    pd.DataFrame({"address": old, "n_tx": [1, 0, 5, 9]}).to_parquet(
        config.raw("hop_activity.parquet"), index=False
    )
    config.results("hop_funding_summary.json").write_text(
        json.dumps({"n_addresses": 4, "explorer_stats": {"calls": 77}})
    )


def test_offline_hop_stage_shrinks_the_set_and_never_grows_it(tmp_path, monkeypatch):
    config = Config(base=tmp_path).ensure_dirs()
    _write_hop_fixture(config)

    def no_network(*args, **kwargs):
        raise AssertionError("the offline stage must not touch the network")

    monkeypatch.setattr(hop.requests.Session, "get", no_network)
    summary = pipeline.stage_hop_offline(config)

    malicious = pd.read_parquet(config.processed("malicious_set.parquet"))
    assert sorted(malicious.address) == [ADDR_A, ADDR_B]     # fragment, precompile gone
    assert summary["n_malicious_before"] == 4 and summary["n_malicious"] == 2
    assert summary["n_malicious_found_in_a_body"] == 1
    assert summary["n_malicious_found_only_in_comments"] == 1
    # Seen in a comment, never adjudicated, no on-chain data: counted, not added.
    assert summary["n_unadjudicated_candidates_ignored"] == 1
    assert summary["reports_with_comment_thread_not_saved"] == [2]
    assert summary["n_still_eligible_dropped"] == 1

    for name in ("hop_first_funders.parquet", "hop_activity.parquet"):
        assert sorted(pd.read_parquet(config.raw(name)).address) == [ADDR_A, ADDR_B]
    assert summary["rows_pruned"] == {"hop_first_funders.parquet": 2, "hop_activity.parquet": 2}
    funding = json.loads(config.results("hop_funding_summary.json").read_text())
    assert funding["n_addresses"] == 2 and funding["n_with_funder"] == 1
    assert funding["explorer_stats"] == {"calls": 77} and "restated_offline" in funding

    # Idempotent, and reachable from the command line.
    assert main(["--base", str(tmp_path), "hop", "--offline"]) == 0
    again = pd.read_parquet(config.processed("malicious_set.parquet"))
    assert sorted(again.address) == [ADDR_A, ADDR_B]


def test_benign_stage_logs_the_reserved_addresses_it_removed(tmp_path):
    config = Config(base=tmp_path).ensure_dirs()
    synthetic.write(config)
    services = pd.read_parquet(config.raw("olas_services.parquet"))
    extra = services.iloc[[0]].assign(service_id=10**6)
    extra["instances"] = [[ZERO_ADDRESS]]
    pd.concat([services, extra], ignore_index=True).to_parquet(
        config.raw("olas_services.parquet"), index=False
    )
    funders_table = pd.read_parquet(config.raw("first_funders.parquet"))
    ghost = funders_table.iloc[[0]].assign(address=ZERO_ADDRESS)
    pd.concat([funders_table, ghost], ignore_index=True).to_parquet(
        config.raw("first_funders.parquet"), index=False
    )

    summary = pipeline.stage_benign(config)
    benign = pd.read_parquet(config.processed("benign_set.parquet"))
    assert ZERO_ADDRESS not in set(benign.address)
    log = pd.read_csv(config.results("filter_log.csv"))
    assert log.removed.iloc[0] == 1 and log.addresses_after.iloc[0] == summary["n_addresses"]
    # The funding summary is restated for the cleaned set, without collection.
    funding = json.loads(config.results("funding_summary.json").read_text())
    assert funding["n_addresses"] == summary["n_addresses"]
