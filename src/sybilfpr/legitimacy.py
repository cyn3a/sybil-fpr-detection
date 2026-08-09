"""The fix: economic features that structure cannot provide (Part 8).

Design principle: the existing heuristics all measure **structure** — who funded
whom, when, and how uniformly. Structure is identical for an honest fleet and a
Sybil ring, which is the whole problem. So measure **economics and outcomes**
instead, and pick signals that are cheap for honest fleets and expensive for
Sybils.

Three cautions, all of which belong in the paper rather than in a footnote:

* ``is_registered`` is close to circular — the benign set is *defined* by
  registry membership. Reported with and without.
* ``has_bond`` / ``bond_amount`` inherit that circularity, because only
  registered services can post a bond. They live in :data:`CIRCULAR_COLS`
  alongside ``is_registered`` and are excluded from the headline comparison.
* Cross-validation folds are grouped by **operator** (Change 9). Fleet members
  are near-identical; a random split puts siblings in both train and test and
  inflates every score.

The generalisable claim rests on the non-circular economic features alone:
earned revenue, counterparty growth, and persistence.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

# What the audited heuristics see. Identical in distribution for both classes -
# that is the paper's finding.
STRUCTURAL_COLS = [
    "cluster_size",
    "n_tx",
    "lifespan_days",
    "n_counterparties",
    "gap_cv",
    "gap_median",
]

# Cheap for honest fleets, expensive for Sybils.
LEGITIMACY_COLS = [
    "earns_revenue",
    "revenue_ratio",
    "counterparty_growth",
    "n_inbound_value_tx",
]

# Real signals, but partly definitional given how the benign set was built.
CIRCULAR_COLS = ["is_registered", "has_bond", "bond_amount"]


def legitimacy_features(
    address: str,
    activity: Mapping[str, Any],
    registry_info: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Economic profile of one address."""
    registry_info = registry_info or {}
    info = registry_info.get(address, {})
    bond = float(info.get("bond", 0) or 0)
    total_in = float(activity.get("total_in", 0) or 0)
    total_out = float(activity.get("total_out", 0) or 0)
    return {
        "address": address,
        "has_bond": bond > 0,
        "bond_amount": bond,
        "earns_revenue": int(activity.get("n_inbound_value_tx", 0) or 0) > 0,
        # Does it earn, or only spend? Farmers only spend to qualify.
        "revenue_ratio": total_in / max(total_out, 1e-9),
        "n_inbound_value_tx": int(activity.get("n_inbound_value_tx", 0) or 0),
        "counterparty_growth": float(activity.get("counterparty_growth_slope", 0) or 0),
        "lifespan_days": float(activity.get("lifespan_days", 0) or 0),
        "is_registered": address in registry_info,
    }


def build_feature_matrix(
    benign: pd.DataFrame,
    malicious: pd.DataFrame,
    activity: pd.DataFrame,
    benign_clusters: Mapping[str, Mapping[str, Any]] | None = None,
    malicious_clusters: Mapping[str, Mapping[str, Any]] | None = None,
    registry_info: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Assemble ``(X, y, meta)`` for the classifier.

    Cluster size is looked up in the population's **own** cluster map, never a
    merged one — see heuristics.build_detectors.

    ``meta`` carries ``address`` and ``operator`` for grouped CV; Hop addresses
    have no operator and are grouped individually.
    """
    frames = []
    for df, label in ((benign, 0), (malicious, 1)):
        if not len(df):
            continue
        part = df[["address"]].copy()
        part["y"] = label
        part["operator"] = df["operator"] if "operator" in df.columns else None
        frames.append(part)
    if not frames:
        raise ValueError("no rows to build features from")
    meta = pd.concat(frames, ignore_index=True).drop_duplicates("address")

    act = activity.drop_duplicates("address").set_index("address")
    clusters: dict[str, float] = {}
    for cmap in (benign_clusters or {}, malicious_clusters or {}):
        for addr, info in cmap.items():
            clusters[addr] = float(info.get("cluster_size", 1))

    rows = []
    for address in meta.address:
        activity_row = act.loc[address].to_dict() if address in act.index else {}
        row = {"address": address, "cluster_size": clusters.get(address, 1.0)}
        for col in ("n_tx", "lifespan_days", "n_counterparties", "gap_cv", "gap_median"):
            value = activity_row.get(col)
            row[col] = float(value) if value is not None and not pd.isna(value) else 0.0
        row.update(
            {
                k: v
                for k, v in legitimacy_features(address, activity_row, registry_info).items()
                if k != "address"
            }
        )
        rows.append(row)

    features = pd.DataFrame(rows)
    X = features.drop(columns=["address"]).astype(float)
    y = meta.y.reset_index(drop=True)
    meta = meta.reset_index(drop=True)
    return X, y, meta


def fpr_of(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = matrix[0, 0], matrix[0, 1]
    return float(fp / (fp + tn)) if (fp + tn) else float("nan")


def tpr_of(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fn, tp = matrix[1, 0], matrix[1, 1]
    return float(tp / (tp + fn)) if (tp + fn) else float("nan")


def _groups_for(meta: pd.DataFrame) -> pd.Series:
    """Operator groups, with solo agents and Hop addresses grouping alone."""
    operator = meta["operator"] if "operator" in meta.columns else pd.Series(index=meta.index, dtype=object)
    return operator.fillna(pd.Series(meta.address.values, index=meta.index)).astype(str)


def compare_feature_sets(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Structural vs structural+legitimacy, under operator-grouped CV (Change 9).

    ``GroupKFold`` keeps every one of an operator's agents inside a single fold,
    so a model cannot score well by memorising a fleet's siblings.
    """
    feature_sets = feature_sets or {
        "structural only": STRUCTURAL_COLS,
        "structural + legitimacy": STRUCTURAL_COLS + LEGITIMACY_COLS,
        "structural + legitimacy + registry (circular)": (
            STRUCTURAL_COLS + LEGITIMACY_COLS + CIRCULAR_COLS
        ),
    }

    groups = _groups_for(meta)
    n_groups = groups.nunique()
    splits = min(n_splits, n_groups)
    if splits < 2:
        raise ValueError(f"need at least 2 operator groups for CV, got {n_groups}")
    cv = GroupKFold(n_splits=splits)

    rows = []
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        model = GradientBoostingClassifier(random_state=random_state)
        pred = cross_val_predict(model, X[cols], y, cv=cv, groups=groups)
        try:
            proba = cross_val_predict(
                model, X[cols], y, cv=cv, groups=groups, method="predict_proba"
            )[:, 1]
            auc = float(roc_auc_score(y, proba))
        except Exception:  # noqa: BLE001 - AUC is a nicety, not the headline
            auc = float("nan")
        rows.append(
            {
                "feature_set": name,
                "n_features": len(cols),
                "FPR": fpr_of(y, pred),
                "TPR": tpr_of(y, pred),
                "AUC": auc,
                "n_folds": splits,
                "circular_features": any(c in CIRCULAR_COLS for c in cols),
            }
        )
    return pd.DataFrame(rows)


def ablation(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    base_cols: Sequence[str] | None = None,
    ablate_cols: Sequence[str] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Drop one legitimacy feature at a time and report the FPR change.

    Tells the reader *which* signal is doing the work.
    """
    base_cols = list(base_cols or STRUCTURAL_COLS + LEGITIMACY_COLS)
    ablate_cols = list(ablate_cols or LEGITIMACY_COLS)
    base_cols = [c for c in base_cols if c in X.columns]

    groups = _groups_for(meta)
    splits = min(n_splits, groups.nunique())
    cv = GroupKFold(n_splits=splits)

    def run(cols: Sequence[str]) -> tuple[float, float]:
        pred = cross_val_predict(
            GradientBoostingClassifier(random_state=random_state),
            X[list(cols)],
            y,
            cv=cv,
            groups=groups,
        )
        return fpr_of(y, pred), tpr_of(y, pred)

    base_fpr, base_tpr = run(base_cols)
    rows = [
        {
            "removed": "(none)",
            "FPR": base_fpr,
            "TPR": base_tpr,
            "delta_FPR": 0.0,
        }
    ]
    for col in ablate_cols:
        if col not in base_cols:
            continue
        cols = [c for c in base_cols if c != col]
        fpr, tpr = run(cols)
        rows.append(
            {"removed": col, "FPR": fpr, "TPR": tpr, "delta_FPR": fpr - base_fpr}
        )
    return pd.DataFrame(rows)

# ---------------------------------------------------------- domain confound

# Features whose value is set by *which chain and which year* an address lived
# on, not by whether its operator was honest. Olas agents are Gnosis, 2024-25,
# and often still running; Hop farmers are Ethereum, 2021-22, and long dormant.
# A model given these can separate the classes perfectly while learning nothing
# about fraud.
DOMAIN_DRIVEN_COLS = [
    "lifespan_days",
    "n_tx",
    "gap_median",
    "gap_cv",
    "n_counterparties",
]

# The only structural feature that encodes the Sybil hypothesis itself.
STRUCTURE_OF_INTEREST = ["cluster_size"]


def per_feature_auc(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """How much each feature separates the classes on its own.

    The diagnostic that makes the confound visible. In this design the class
    label and the domain label are the same partition - every benign address is
    an Olas agent on Gnosis, every malicious one a Hop farmer on Ethereum - so a
    supervised score cannot distinguish "detects Sybils" from "detects which
    chain and year this is". Nothing fixes that within this data; the honest
    move is to show *which* features carry the separation.

    A high AUC on ``lifespan_days`` is a statement about the collection window.
    A near-chance AUC on ``cluster_size`` is the paper's actual finding: the
    structural signature the heuristics rely on does not separate the classes.

    Reported as distance from chance, so direction does not matter.
    """
    rows = []
    for col in X.columns:
        values = X[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if values.nunique() <= 1:
            auc = 0.5
        else:
            try:
                auc = float(roc_auc_score(y, values))
            except ValueError:
                auc = float("nan")
        family = (
            "domain-driven"
            if col in DOMAIN_DRIVEN_COLS
            else "structure-of-interest"
            if col in STRUCTURE_OF_INTEREST
            else "economic"
            if col in LEGITIMACY_COLS
            else "circular"
            if col in CIRCULAR_COLS
            else "other"
        )
        rows.append(
            {
                "feature": col,
                "auc": max(auc, 1 - auc) if auc == auc else auc,
                "family": family,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("auc", ascending=False)
        .reset_index(drop=True)
    )


def domain_confound_report(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """State plainly whether the supervised comparison is interpretable.

    Returns the per-feature evidence plus a verdict. When calendar-and-chain
    features out-separate ``cluster_size``, the classifier's headline score is
    an artefact of the domain gap and the Part 8 comparison cannot support a
    causal claim about legitimacy features.
    """
    table = per_feature_auc(X, y)
    by_feature = dict(zip(table.feature, table.auc))

    domain_best = max(
        (by_feature[c] for c in DOMAIN_DRIVEN_COLS if c in by_feature), default=float("nan")
    )
    structure = by_feature.get("cluster_size", float("nan"))

    confounded = bool(domain_best == domain_best and domain_best > 0.85)
    return {
        "per_feature_auc": table.to_dict("records"),
        "best_domain_driven_auc": domain_best,
        "cluster_size_auc": structure,
        "confounded": confounded,
        "verdict": (
            "CONFOUNDED: calendar-and-chain features separate the classes on "
            f"their own (best AUC {domain_best:.3f}), so the supervised "
            "comparison measures the domain gap, not legitimacy. Report the "
            "heuristic audit as the result and present the economic features as "
            "a proposal this data cannot validate."
            if confounded
            else "No single domain-driven feature dominates; the supervised "
            "comparison may be interpretable, but state the domain gap anyway."
        ),
    }
