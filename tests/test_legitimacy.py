"""Tests for the legitimacy features and the grouped cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sybilfpr import legitimacy as L


def test_legitimacy_features_capture_earning_versus_spending():
    """Farmers only spend to qualify; real services also get paid."""
    earner = L.legitimacy_features(
        "0xa", {"n_inbound_value_tx": 12, "total_in": 5.0, "total_out": 2.0}
    )
    spender = L.legitimacy_features(
        "0xb", {"n_inbound_value_tx": 0, "total_in": 0.0, "total_out": 2.0}
    )
    assert earner["earns_revenue"] and not spender["earns_revenue"]
    assert earner["revenue_ratio"] > 1 > spender["revenue_ratio"]


def test_bond_is_read_from_registry_info():
    features = L.legitimacy_features("0xa", {}, {"0xa": {"bond": 10**18}})
    assert features["has_bond"]
    assert features["is_registered"]


def test_unregistered_address_has_no_bond():
    features = L.legitimacy_features("0xz", {}, {"0xa": {"bond": 1}})
    assert not features["is_registered"] and not features["has_bond"]


def test_circular_features_are_named_and_kept_out_of_the_headline_set():
    """is_registered and bonding are definitional for the benign set, so the
    generalisable claim must not rest on them."""
    assert set(L.CIRCULAR_COLS) == {"is_registered", "has_bond", "bond_amount"}
    assert not set(L.CIRCULAR_COLS) & set(L.STRUCTURAL_COLS + L.LEGITIMACY_COLS)


# ------------------------------------------------------- feature matrix


def make_populations(n_ops=6, per_op=5, n_sybils=40):
    benign = pd.DataFrame(
        [
            {"address": f"0xb{op}_{i}", "operator": f"0xop{op}"}
            for op in range(n_ops)
            for i in range(per_op)
        ]
    )
    malicious = pd.DataFrame([{"address": f"0xs{i}"} for i in range(n_sybils)])

    rows = []
    for address in benign.address:
        rows.append(
            {"address": address, "n_tx": 50, "lifespan_days": 60,
             "n_counterparties": 3, "gap_cv": 0.3, "gap_median": 300.0,
             "n_inbound_value_tx": 5, "total_in": 3.0, "total_out": 1.0,
             "counterparty_growth_slope": 0.05}
        )
    for address in malicious.address:
        rows.append(
            {"address": address, "n_tx": 50, "lifespan_days": 60,
             "n_counterparties": 3, "gap_cv": 0.3, "gap_median": 300.0,
             "n_inbound_value_tx": 0, "total_in": 0.0, "total_out": 1.0,
             "counterparty_growth_slope": 0.0}
        )
    return benign, malicious, pd.DataFrame(rows)


def test_feature_matrix_uses_each_populations_own_cluster_map():
    """Merging the two funding graphs would fabricate cross-domain clusters."""
    benign, malicious, activity = make_populations()
    benign_clusters = {a: {"cluster_size": 30} for a in benign.address}
    malicious_clusters = {a: {"cluster_size": 7} for a in malicious.address}
    X, y, meta = L.build_feature_matrix(
        benign, malicious, activity, benign_clusters, malicious_clusters
    )
    assert X.loc[y == 0, "cluster_size"].unique().tolist() == [30.0]
    assert X.loc[y == 1, "cluster_size"].unique().tolist() == [7.0]


def test_feature_matrix_labels_and_shapes_line_up():
    benign, malicious, activity = make_populations()
    X, y, meta = L.build_feature_matrix(benign, malicious, activity)
    assert len(X) == len(y) == len(meta) == len(benign) + len(malicious)
    assert y.sum() == len(malicious)
    assert meta.loc[y == 0, "operator"].notna().all()
    assert meta.loc[y == 1, "operator"].isna().all()


def test_missing_activity_becomes_zero_not_nan():
    benign, malicious, activity = make_populations()
    activity = activity[activity.address != benign.address.iloc[0]]
    X, y, _ = L.build_feature_matrix(benign, malicious, activity)
    assert not X.isna().any().any()


# ------------------------------------------------------------- grouped CV


def test_folds_are_grouped_by_operator():
    """Fleet members are near-identical. A random split puts siblings in both
    train and test and inflates every score (Change 9)."""
    from sklearn.model_selection import GroupKFold

    benign, malicious, activity = make_populations()
    _, _, meta = L.build_feature_matrix(benign, malicious, activity)
    groups = L._groups_for(meta)

    assert groups.nunique() == 6 + len(malicious)  # each sybil groups alone

    cv = GroupKFold(n_splits=5)
    X = pd.DataFrame({"f": np.arange(len(meta))})
    for train, test in cv.split(X, groups=groups):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])


def test_economic_features_cut_the_fpr_that_structure_leaves():
    """The classes are structurally identical here and differ only in
    economics - the paper's premise, as an assertion."""
    benign, malicious, activity = make_populations(n_ops=8, per_op=6, n_sybils=60)
    X, y, meta = L.build_feature_matrix(benign, malicious, activity)
    comparison = L.compare_feature_sets(X, y, meta).set_index("feature_set")
    assert comparison.loc["structural only", "FPR"] > 0.3
    assert comparison.loc["structural + legitimacy", "FPR"] < 0.1


def test_ablation_reports_a_row_per_removed_feature():
    benign, malicious, activity = make_populations()
    X, y, meta = L.build_feature_matrix(benign, malicious, activity)
    table = L.ablation(X, y, meta)
    assert list(table.removed)[0] == "(none)"
    assert set(L.LEGITIMACY_COLS) <= set(table.removed)


def test_cv_needs_at_least_two_groups():
    benign = pd.DataFrame([{"address": "0xa", "operator": "0xop"}])
    malicious = pd.DataFrame([{"address": "0xs"}])
    activity = pd.DataFrame([{"address": "0xa"}, {"address": "0xs"}])
    X, y, meta = L.build_feature_matrix(benign, malicious, activity)
    meta["operator"] = "0xop"
    meta["address"] = "0xop"
    with pytest.raises(ValueError, match="at least 2"):
        L.compare_feature_sets(X, y, meta)


def test_fpr_and_tpr_helpers_agree_with_the_confusion_matrix():
    y_true = [0, 0, 0, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    assert L.fpr_of(y_true, y_pred) == pytest.approx(2 / 3)
    assert L.tpr_of(y_true, y_pred) == pytest.approx(0.5)


# ------------------------------------------------- domain confound


def confounded_populations():
    """Benign and malicious drawn from different chains and eras.

    Structurally identical on the feature that encodes the Sybil hypothesis
    (cluster_size), but trivially separable on the calendar artefacts - which
    is the situation the real data is in.
    """
    benign = pd.DataFrame(
        [{"address": f"0xb{i}", "operator": f"0xop{i % 20}"} for i in range(200)]
    )
    malicious = pd.DataFrame([{"address": f"0xs{i}"} for i in range(200)])
    rows = []
    for address in benign.address:
        rows.append(
            {"address": address, "n_tx": 900, "lifespan_days": 21,
             "n_counterparties": 2, "gap_cv": 0.3, "gap_median": 300.0,
             "n_inbound_value_tx": 4, "total_in": 2.0, "total_out": 1.0,
             "counterparty_growth_slope": 0.02}
        )
    for address in malicious.address:
        rows.append(
            {"address": address, "n_tx": 50, "lifespan_days": 600,
             "n_counterparties": 3, "gap_cv": 0.3, "gap_median": 90000.0,
             "n_inbound_value_tx": 0, "total_in": 0.0, "total_out": 1.0,
             "counterparty_growth_slope": 0.0}
        )
    # Same cluster size in both populations: structure does NOT separate them.
    clusters = {a: {"cluster_size": 30} for a in
                list(benign.address) + list(malicious.address)}
    return benign, malicious, pd.DataFrame(rows), clusters


def test_per_feature_auc_identifies_the_calendar_artefacts():
    benign, malicious, activity, clusters = confounded_populations()
    X, y, _ = L.build_feature_matrix(benign, malicious, activity, clusters, clusters)
    table = L.per_feature_auc(X, y).set_index("feature")

    # Chain-and-era features separate perfectly...
    assert table.loc["lifespan_days", "auc"] == pytest.approx(1.0)
    # ...while the structural signature the heuristics rely on does not.
    assert table.loc["cluster_size", "auc"] == pytest.approx(0.5)


def test_domain_confound_is_reported_when_calendar_features_dominate():
    """The classifier scoring 0.99 must not be read as a claim about fraud."""
    benign, malicious, activity, clusters = confounded_populations()
    X, y, _ = L.build_feature_matrix(benign, malicious, activity, clusters, clusters)
    report = L.domain_confound_report(X, y)

    assert report["confounded"] is True
    assert "CONFOUNDED" in report["verdict"]
    assert report["best_domain_driven_auc"] > 0.85
    assert report["cluster_size_auc"] == pytest.approx(0.5)


def test_no_confound_flagged_when_domains_overlap():
    """If the populations share a collection window, the comparison stands."""
    benign, malicious, activity = make_populations(n_ops=8, per_op=6, n_sybils=60)
    X, y, _ = L.build_feature_matrix(benign, malicious, activity)
    report = L.domain_confound_report(X, y)
    assert report["confounded"] is False


def test_features_are_labelled_by_family():
    benign, malicious, activity, clusters = confounded_populations()
    X, y, _ = L.build_feature_matrix(benign, malicious, activity, clusters, clusters)
    families = dict(zip(*L.per_feature_auc(X, y)[["feature", "family"]].values.T))
    assert families["lifespan_days"] == "domain-driven"
    assert families["cluster_size"] == "structure-of-interest"
    assert families["revenue_ratio"] == "economic"
    assert families["is_registered"] == "circular"
