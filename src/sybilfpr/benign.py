"""Build the benign control set from the registry.

The important design decision lives in :func:`define_fleets`.

A "fleet" is **one operator's agents, across however many services** — not one
service's agents. Defining it per service throws away almost everything: on the
Gnosis deployment the service-level filter (``n_instances >= 2``) keeps only 32
of 1,862 addresses, because Olas services are typically single-instance while a
single operator runs many of them. The operator is the economic actor whose
agents share a treasury, a deployment moment, and a codebase, so the operator is
the unit a shared-funder heuristic actually collapses.

Nothing is discarded. Addresses whose operator runs exactly one agent become the
``solo`` set — the negative control that tells you whether it is fleet structure
being flagged, or just infrastructure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .addresses import is_reserved

MIN_FLEET_SIZE = 2


@dataclass
class FilterLog:
    """Records what each filter removed, for the paper's filtering table.

    Reviewers ask for this. Guide 3.8: "Document every filter you apply and how
    many addresses each removed."
    """

    steps: list[dict[str, Any]] = field(default_factory=list)

    def record(self, name: str, before: int, after: int, note: str = "") -> None:
        self.steps.append(
            {
                "filter": name,
                "addresses_before": before,
                "addresses_after": after,
                "removed": before - after,
                "note": note,
            }
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)

    def __str__(self) -> str:
        if not self.steps:
            return "(no filters applied)"
        return self.to_frame().to_string(index=False)


def flatten_services(
    services: pd.DataFrame, drop_reserved: bool = True
) -> pd.DataFrame:
    """One row per agent address (guide 3.6).

    ``service_size`` is the number of instances in the registering service.
    ``fleet_size`` is deliberately *not* set here — it is an operator-level
    quantity assigned by :func:`define_fleets`.

    The zero address and the precompiles are not agents, although the registry
    lists the zero address as the "instance" of some services. They are
    dropped here, where the set is built, and do not count towards
    ``service_size``. ``drop_reserved=False`` keeps them, which exists only so
    the filter log can count what was removed.
    """
    if "instances" not in services.columns:
        raise ValueError("services frame has no 'instances' column")

    rows = []
    for r in services.dropna(subset=["instances"]).itertuples():
        instances = list(r.instances) if r.instances is not None else []
        if drop_reserved:
            instances = [a for a in instances if not is_reserved(a)]
        for addr in instances:
            rows.append(
                {
                    "address": str(addr).lower(),
                    "service_id": int(r.service_id),
                    "service_size": len(instances),
                    "service_state": getattr(r, "state_name", None),
                    "multisig": getattr(r, "multisig", None),
                    "security_deposit": getattr(r, "security_deposit", None),
                    "label": "benign",
                    "source": "olas_registry",
                }
            )
    benign = pd.DataFrame(rows)
    if len(benign):
        benign = benign.drop_duplicates("address").reset_index(drop=True)
    return benign


def attach_operators(
    benign: pd.DataFrame,
    operators: pd.DataFrame | None = None,
    owners: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add the ``operator`` and ``service_owner`` columns (Change 1)."""
    out = benign.copy()
    if operators is not None and len(operators):
        cols = [c for c in ("address", "operator") if c in operators.columns]
        out = out.merge(operators[cols].drop_duplicates("address"), on="address", how="left")
    if "operator" not in out.columns:
        out["operator"] = None

    if owners is not None and len(owners):
        cols = [c for c in ("service_id", "service_owner") if c in owners.columns]
        out = out.merge(
            owners[cols].drop_duplicates("service_id"), on="service_id", how="left"
        )
    if "service_owner" not in out.columns:
        out["service_owner"] = None

    # An instance with no recorded operator still has an owning service; fall
    # back to the owner so it is not silently dropped from every group-by.
    out["operator"] = out["operator"].fillna(out["service_owner"])
    return out


def define_fleets(
    benign: pd.DataFrame, min_fleet_size: int = MIN_FLEET_SIZE
) -> pd.DataFrame:
    """Assign operator-level fleet membership (Change 2).

    Adds ``fleet_size`` (how many agents this operator runs, chain-wide) and
    ``is_fleet``. Every input row survives.
    """
    out = benign.copy()
    if "operator" not in out.columns:
        raise ValueError("call attach_operators() before define_fleets()")

    sizes = out.groupby("operator").size()
    out["fleet_size"] = out["operator"].map(sizes).fillna(1).astype(int)
    # An address with no operator at all cannot be shown to share one, so it is
    # solo by construction rather than by fleet size.
    out["is_fleet"] = out["fleet_size"].ge(min_fleet_size) & out["operator"].notna()
    return out


def split_fleet_solo(benign: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary analysis set and negative control.

    If the heuristics flag ``fleet`` heavily and spare ``solo``, fleet structure
    is the cause — the clean result. If ``solo`` is flagged just as hard, the
    driver is infrastructure merge and the paper should lead with that.
    """
    fleet = benign[benign.is_fleet].copy()
    solo = benign[~benign.is_fleet].copy()
    return fleet, solo


def apply_quality_filters(
    benign: pd.DataFrame,
    require_live_state: bool = False,
    min_service_id: int | None = None,
    activity: pd.DataFrame | None = None,
    require_activity: bool = False,
    log: FilterLog | None = None,
) -> tuple[pd.DataFrame, FilterLog]:
    """Optional credibility filters (guide 3.8), each one counted.

    All default to off. Every filter narrows the benign set and so *raises* the
    burden of proof on what remains; run the headline numbers unfiltered and use
    these for sensitivity analysis.
    """
    log = log or FilterLog()
    out = benign.copy()

    if require_live_state and "service_state" in out.columns:
        before = len(out)
        out = out[out.service_state.isin({"Deployed"})]
        log.record("service_state == Deployed", before, len(out))

    if min_service_id is not None:
        before = len(out)
        out = out[out.service_id >= min_service_id]
        log.record(
            f"service_id >= {min_service_id}", before, len(out), "drops early test deployments"
        )

    if require_activity and activity is not None and len(activity):
        before = len(out)
        active = set(activity[activity.n_tx > 0].address)
        out = out[out.address.isin(active)]
        log.record("has >=1 on-chain transaction", before, len(out))

    return out.reset_index(drop=True), log


def fleet_summary(benign: pd.DataFrame) -> dict[str, Any]:
    """Headline counts for the ground-truth section of the paper."""
    fleet, solo = split_fleet_solo(benign)
    sizes = fleet.groupby("operator").size() if len(fleet) else pd.Series(dtype=int)
    return {
        "n_addresses": int(len(benign)),
        "n_services": int(benign.service_id.nunique()) if len(benign) else 0,
        "n_operators": int(benign.operator.nunique()) if len(benign) else 0,
        "n_fleet_addresses": int(len(fleet)),
        "n_fleet_operators": int(fleet.operator.nunique()) if len(fleet) else 0,
        "n_solo_addresses": int(len(solo)),
        "fleet_size_mean": float(sizes.mean()) if len(sizes) else 0.0,
        "fleet_size_median": float(sizes.median()) if len(sizes) else 0.0,
        "fleet_size_max": int(sizes.max()) if len(sizes) else 0,
    }


def check_overlap(benign: pd.DataFrame, malicious: pd.DataFrame) -> set[str]:
    """Benign and malicious sets must be disjoint (guide 5.4)."""
    return set(benign.address) & set(malicious.address)


def registry_facts(
    services: pd.DataFrame,
    bonds: pd.DataFrame,
    benign: pd.DataFrame,
    operators_of_interest: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Plain counts about the registry inputs, for the paper's data section.

    Bonds are counted for the (operator, service) pairs of the cleaned control
    set only. ``operators_of_interest`` maps a label to an operator address
    and adds the same bond counts for that operator alone.
    """
    out: dict[str, Any] = {"n_service_ids_queried": int(len(services))}
    if "instances" in services.columns:
        sizes = services.instances.map(lambda x: len(x) if x is not None else 0)
        agents = services.instances.map(
            lambda x: sum(1 for a in x if not is_reserved(a)) if x is not None else 0
        )
        out["n_services_zero_instances"] = int((sizes == 0).sum())
        out["n_services_only_reserved_instances"] = int(((sizes > 0) & (agents == 0)).sum())
        out["n_services_with_agent_instance"] = int((agents > 0).sum())
        out["n_services_two_or_more_instances"] = int((agents >= 2).sum())
    out["n_services_state_name_populated"] = (
        int(services.state_name.notna().sum()) if "state_name" in services.columns else 0
    )
    if len(benign) and "service_size" in benign.columns:
        out["n_addresses_in_multi_instance_services"] = int((benign.service_size >= 2).sum())

    def bond_counts(table: pd.DataFrame) -> dict[str, Any]:
        n = int(len(table))
        ok = table[table.bond.notna()] if n else table
        one = int((ok.bond.astype("float64") == 1).sum()) if n else 0
        return {
            "n_bonds": n,
            "n_bond_errors_or_missing": int(n - len(ok)),
            "n_bond_zero": int((ok.bond.astype("float64") == 0).sum()) if n else 0,
            "n_bond_exactly_one_base_unit": one,
            "share_exactly_one_base_unit": one / n if n else float("nan"),
        }

    if len(bonds) and {"operator", "service_id", "bond"} <= set(bonds.columns):
        table = bonds.copy()
        table["operator"] = table.operator.astype(str).str.lower()
        pairs = set(zip(benign.operator.astype(str).str.lower(), benign.service_id))
        table = table[[pair in pairs for pair in zip(table.operator, table.service_id)]]
        table = table.drop_duplicates(["operator", "service_id"])
        out["bonds"] = {"n_bond_rows_collected": int(len(bonds)), **bond_counts(table)}
        for label, operator in (operators_of_interest or {}).items():
            out["bonds"][label] = {
                "operator": operator,
                **bond_counts(table[table.operator == str(operator).lower()]),
            }
    return out
