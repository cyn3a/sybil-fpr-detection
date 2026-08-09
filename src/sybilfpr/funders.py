"""Funding-graph analysis: sanity checks, funder taxonomy, fleet verification.

The methods contribution lives in :func:`build_funder_taxonomy`. Two different
mechanisms produce a large shared-funder cluster, and cluster size alone cannot
tell them apart:

``fleet``
    One operator funding its own agents. Collapsing this is the new
    false-positive mode the paper is about.
``infrastructure``
    A faucet, exchange, or deployment tool that funds many *unrelated*
    operators. Collapsing this is a long-known artefact that deployed systems
    already partially filter.

Blending them into one FPR invites the obvious objection that the result is just
an exchange-wallet artefact. So we report them separately everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .storage import collection_errors, describe_failure

# Defaults for the taxonomy. Both are reported alongside the results, because a
# threshold that is not stated is a threshold a reviewer assumes was tuned.
OP_RATIO_INFRA = 0.8
MIN_OPERATORS_INFRA = 5


def coverage_report(first_funders: pd.DataFrame) -> dict[str, Any]:
    """How much of the funding graph we actually resolved.

    A table with no ``first_funder`` column at all means every fetch raised, so
    the report is the failure summary rather than a coverage number.
    """
    n = len(first_funders)
    if n and "first_funder" not in first_funders.columns:
        return {
            "n_addresses": n,
            "n_with_funder": 0,
            "coverage": 0.0,
            "failed": True,
            "diagnosis": describe_failure(first_funders),
        }

    covered = int(first_funders.first_funder.notna().sum()) if n else 0
    out = {
        "n_addresses": n,
        "n_with_funder": covered,
        "coverage": covered / n if n else 0.0,
    }
    errors = collection_errors(first_funders)
    if len(errors):
        out["n_failed"] = int(len(errors))
        out["diagnosis"] = describe_failure(first_funders)
    if "funding_chain" in first_funders.columns:
        per_chain = (
            first_funders.dropna(subset=["funding_chain"])
            .funding_chain.value_counts()
            .to_dict()
        )
        out["per_chain"] = {int(k): int(v) for k, v in per_chain.items()}
    return out


def shared_funder_checks(merged: pd.DataFrame) -> dict[str, Any]:
    """The beating heart of the paper (guide 4.7), at both grouping levels.

    ``share_services_single_funder`` answers the guide's original question.
    ``share_operators_single_funder`` is the one that matters under the operator
    fleet definition: if an operator's agents all trace to one funder, the
    shared-funder heuristic collapses that operator into a single accused ring.

    A near-zero result here means a bug, not a finding — check that internal
    transactions were queried (explorer.first_inbound) before believing it.
    """
    funded = merged.dropna(subset=["first_funder"])
    out: dict[str, Any] = {"n_funded_addresses": int(len(funded))}

    if len(funded) and "service_id" in funded.columns:
        per_service = funded.groupby("service_id").first_funder.nunique()
        multi = per_service[funded.groupby("service_id").size() > 1]
        out["share_services_single_funder"] = float((per_service == 1).mean())
        out["share_multiagent_services_single_funder"] = (
            float((multi == 1).mean()) if len(multi) else float("nan")
        )

    if len(funded) and "operator" in funded.columns:
        by_op = funded.dropna(subset=["operator"]).groupby("operator")
        per_operator = by_op.first_funder.nunique()
        sizes = by_op.size()
        multi_op = per_operator[sizes > 1]
        out["share_operators_single_funder"] = float((per_operator == 1).mean())
        out["share_multiagent_operators_single_funder"] = (
            float((multi_op == 1).mean()) if len(multi_op) else float("nan")
        )
        out["n_multiagent_operators"] = int(len(multi_op))
    return out


# --------------------------------------------------------------- taxonomy


def build_funder_taxonomy(
    merged: pd.DataFrame,
    op_ratio_infra: float = OP_RATIO_INFRA,
    min_operators_infra: int = MIN_OPERATORS_INFRA,
) -> pd.DataFrame:
    """Profile every funder and classify the regime it represents (Change 5).

    ``op_ratio`` is distinct operators per funded address. Near 1 means the
    funder serves many unrelated parties (infrastructure); near 0 means one
    party's own agents (a fleet).
    """
    required = {"first_funder", "address", "service_id", "operator"}
    missing = required - set(merged.columns)
    if missing:
        raise ValueError(f"merged frame missing columns: {sorted(missing)}")

    profile = (
        merged.dropna(subset=["first_funder"])
        .groupby("first_funder")
        .agg(
            n_addrs=("address", "nunique"),
            n_services=("service_id", "nunique"),
            n_operators=("operator", "nunique"),
        )
        .reset_index()
    )
    profile["op_ratio"] = profile.n_operators / profile.n_addrs.clip(lower=1)

    def classify(r: pd.Series) -> str:
        if r.n_addrs < 2:
            return "singleton"
        if r.n_operators <= 1:
            return "fleet"
        if r.op_ratio > op_ratio_infra and r.n_operators >= min_operators_infra:
            return "infrastructure"
        return "mixed"

    profile["kind"] = profile.apply(classify, axis=1)
    profile.attrs["op_ratio_infra"] = op_ratio_infra
    profile.attrs["min_operators_infra"] = min_operators_infra
    return profile


def taxonomy_summary(profile: pd.DataFrame) -> pd.DataFrame:
    """Funders, addresses, and largest cluster per regime."""
    return (
        profile.groupby("kind")
        .agg(
            funders=("first_funder", "count"),
            addresses=("n_addrs", "sum"),
            max_cluster=("n_addrs", "max"),
            median_op_ratio=("op_ratio", "median"),
        )
        .reset_index()
    )


def tag_addresses(merged: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Attach each address's funding regime, so FPR can be split by it."""
    cols = ["first_funder", "kind", "op_ratio", "n_addrs", "n_operators"]
    out = merged.merge(
        profile[cols].rename(
            columns={"n_addrs": "funder_n_addrs", "n_operators": "funder_n_operators"}
        ),
        on="first_funder",
        how="left",
    )
    out["kind"] = out["kind"].fillna("unfunded")
    return out


def audit_mixed_bucket(profile: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Largest ``mixed`` funders, for the manual inspection Change 5 asks for.

    A large mixed bucket means the thresholds need tuning; inspect these by hand
    and report whatever cutoff you settle on.
    """
    return (
        profile[profile.kind == "mixed"]
        .sort_values("n_addrs", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


# ------------------------------------------------------- large-fleet audit


@dataclass
class FleetVerdict:
    """Outcome of the largest-fleet audit (Change 3)."""

    funder: str
    n_addresses: int
    verdict: str
    comparison: pd.DataFrame
    zero_activity_in_fleet: float
    zero_activity_elsewhere: float
    detail: dict[str, Any]

    def __str__(self) -> str:
        return (
            f"funder {self.funder} — {self.n_addresses} addresses — {self.verdict}\n"
            f"{self.comparison.to_string()}\n"
            f"zero-activity in fleet: {self.zero_activity_in_fleet:.1%}  "
            f"elsewhere: {self.zero_activity_elsewhere:.1%}"
        )


ACTIVITY_COLS = ("n_tx", "n_counterparties", "lifespan_days")


def verify_large_fleet(
    merged: pd.DataFrame,
    activity: pd.DataFrame,
    funder: str | None = None,
    dormant_threshold: float = 0.5,
    ratio_threshold: float = 0.25,
) -> FleetVerdict:
    """Is the biggest cluster a real deployment, or reward farming? (Change 3)

    Olas pays staking rewards *per service*, so one party holding hundreds of
    single-instance services is exactly what reward farming would look like. If
    those agents are dormant they are Sybils, they do not belong in a benign
    set, and the filter that removes them becomes a legitimacy feature.

    Decision rule
    -------------
    ``legitimate``
        Activity comparable to the rest, few dormant addresses. Keep the fleet —
        this is Figure 1.
    ``reward_farming``
        Mostly dormant. Exclude, and document the exclusion as a finding.
    ``ambiguous``
        Report both ways as a sensitivity analysis.

    ``dormant_threshold`` is inclusive: a fleet at least that dormant, and
    markedly more dormant than the rest of the population, is called farming.

    Either outcome is publishable. Headline results get reported with **and**
    without this fleet regardless of the verdict.
    """
    funded = merged.dropna(subset=["first_funder"])
    if funder is None:
        if not len(funded):
            raise ValueError("no funded addresses to audit")
        funder = funded.first_funder.value_counts().idxmax()
    funder = funder.lower()

    in_fleet = set(funded[funded.first_funder == funder].address)
    outside = set(funded[funded.first_funder != funder].address)

    act = activity.drop_duplicates("address").set_index("address")
    cols = [c for c in ACTIVITY_COLS if c in act.columns]

    fleet_act = act[act.index.isin(in_fleet)]
    other_act = act[act.index.isin(outside)]

    if not len(fleet_act) or not len(other_act):
        raise ValueError(
            "no activity data for one side of the comparison — "
            "run the activity collection over both groups first"
        )

    comparison = pd.DataFrame(
        {"big_fleet": fleet_act[cols].median(), "rest": other_act[cols].median()}
    )

    zero_fleet = float((fleet_act.n_tx == 0).mean())
    zero_other = float((other_act.n_tx == 0).mean())

    # Median activity of the fleet relative to everyone else. Guard against a
    # zero denominator when the rest of the population is itself inactive.
    ratios = {}
    for c in cols:
        rest = comparison.loc[c, "rest"]
        ratios[c] = float(comparison.loc[c, "big_fleet"] / rest) if rest else float("inf")
    tx_ratio = ratios.get("n_tx", 0.0)

    if zero_fleet >= dormant_threshold and zero_fleet > zero_other * 1.5:
        verdict = "reward_farming"
    elif tx_ratio >= ratio_threshold and zero_fleet <= zero_other + 0.10:
        verdict = "legitimate"
    else:
        verdict = "ambiguous"

    return FleetVerdict(
        funder=funder,
        n_addresses=len(in_fleet),
        verdict=verdict,
        comparison=comparison,
        zero_activity_in_fleet=zero_fleet,
        zero_activity_elsewhere=zero_other,
        detail={
            "n_sampled_fleet": int(len(fleet_act)),
            "n_sampled_other": int(len(other_act)),
            "median_ratios": ratios,
            "dormant_threshold": dormant_threshold,
            "ratio_threshold": ratio_threshold,
        },
    )


def activity_sample(
    addresses: Sequence[str],
    fetch: Callable[[str], dict],
    n: int = 30,
    seed: int = 42,
    progress: Callable[[Iterable], Iterable] | None = None,
) -> pd.DataFrame:
    """Random activity sample, for auditing a group too large to fetch whole."""
    addresses = list(dict.fromkeys(addresses))
    if not addresses:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    take = min(n, len(addresses))
    picked = rng.choice(np.array(addresses, dtype=object), size=take, replace=False)
    iterator = progress(picked) if progress else picked
    return pd.DataFrame([fetch(a) for a in iterator])
