"""Synthetic fixtures with the same schema as the real collectors.

**These are not results.** Nothing produced here may appear in the paper. The
generator exists so that:

* the whole pipeline can be exercised end to end without API keys,
* the tests assert on behaviour rather than on mocks,
* a reader can reproduce the analysis code path in seconds before spending a day
  of API budget on the real thing.

The generative model mirrors the structural collision the paper is about: honest
fleets and Sybil rings are drawn from the *same* structural distribution — one
funder, one deployment window, uniform robotic behaviour — and differ only in
the economic signals (earned revenue, counterparty growth, persistence).

Every file it writes is stamped ``synthetic=True`` in ``manifest.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .storage import save_progress, write_json

DAY = 86400
T0 = 1_700_000_000  # arbitrary recent epoch


@dataclass
class SyntheticSpec:
    """Shape of the generated world. Defaults echo the real Gnosis deployment."""

    n_solo_operators: int = 120
    n_small_fleet_operators: int = 60
    small_fleet_range: tuple[int, int] = (2, 12)
    n_large_fleet_instances: int = 293  # the reward-farming candidate
    large_fleet_dormant: bool = False  # flip to test the exclusion branch
    n_infrastructure_funders: int = 3
    infra_share_of_solo: float = 0.6
    n_sybil_rings: int = 60
    # Deliberately overlapping the fleet-size range. If Sybil rings were the
    # only large clusters, cluster size alone would separate the classes and
    # there would be no paper.
    sybil_ring_range: tuple[int, int] = (4, 40)
    seed: int = 42


class _AddressFactory:
    def __init__(self) -> None:
        # Start above the precompile range (0x01-0x0a): those addresses are
        # removed from both sets as non-agents, real or synthetic.
        self._n = 0x0A

    def next(self) -> str:
        self._n += 1
        return "0x" + f"{self._n:040x}"


def generate(spec: SyntheticSpec | None = None) -> dict[str, pd.DataFrame]:
    """Build a complete synthetic world.

    Returns frames keyed exactly as the pipeline stages name them:
    ``services``, ``operators``, ``owners``, ``bonds``, ``first_funders``,
    ``activity``, ``malicious``, ``hop_first_funders``, ``hop_activity``.
    """
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    factory = _AddressFactory()

    services: list[dict[str, Any]] = []
    operators: list[dict[str, Any]] = []
    owners: list[dict[str, Any]] = []
    bonds: list[dict[str, Any]] = []
    funding: list[dict[str, Any]] = []
    activity: list[dict[str, Any]] = []

    infra_funders = [factory.next() for _ in range(spec.n_infrastructure_funders)]
    service_id = 0

    def emit_service(
        operator: str,
        owner: str,
        instances: list[str],
        bond: int,
        state: str = "Deployed",
    ) -> None:
        nonlocal service_id
        service_id += 1
        services.append(
            {
                "service_id": service_id,
                "instances": instances,
                "n_instances": len(instances),
                "n_instances_declared": len(instances),
                "state": 4 if state == "Deployed" else 1,
                "state_name": state,
                "security_deposit": bond,
                "multisig": factory.next(),
                "threshold": 1,
                "raw_service": "synthetic",
            }
        )
        owners.append({"service_id": service_id, "service_owner": owner})
        bonds.append({"operator": operator, "service_id": service_id, "bond": bond})
        for address in instances:
            operators.append({"address": address, "operator": operator})

    def emit_funding(
        addresses: list[str], funder: str, start: int, window_s: int
    ) -> None:
        for address in addresses:
            funding.append(
                {
                    "address": address,
                    "first_funder": funder,
                    "first_funded_ts": int(start + rng.integers(0, max(window_s, 1))),
                }
            )

    # Benign defaults are drawn to *overlap* the Sybil distributions on every
    # structural axis - young, narrow, metronomic - because that is the paper's
    # premise. The classes differ only in the economic columns.
    def emit_activity(
        addresses: list[str],
        *,
        dormant: bool = False,
        earns: bool = True,
        lifespan_days: float = 60.0,
        n_tx_mean: float = 55.0,
        gap_cv: float = 0.30,
        n_counterparties: int = 3,
        growth: float = 0.04,
        earn_prob: float = 0.85,
    ) -> None:
        for address in addresses:
            if dormant:
                activity.append(
                    {
                        "address": address,
                        "n_tx": 0,
                        "n_tx_external": 0,
                        "n_tx_internal": 0,
                        "first_ts": None,
                        "last_ts": None,
                        "lifespan_days": 0.0,
                        "n_counterparties": 0,
                        "gap_median": None,
                        "gap_cv": None,
                        "n_inbound_value_tx": 0,
                        "total_in": 0.0,
                        "total_out": 0.0,
                        "counterparty_growth_slope": 0.0,
                    }
                )
                continue
            n_tx = max(1, int(rng.poisson(n_tx_mean)))
            span = max(0.5, float(rng.normal(lifespan_days, lifespan_days * 0.2)))
            total_out = float(abs(rng.normal(2.0, 0.6)))
            # Not every honest agent has been paid yet, so the economic signals
            # are individually noisy and the ablation has something to measure.
            earning = earns and rng.random() < earn_prob
            total_in = float(abs(rng.normal(3.0, 1.0))) if earning else 0.0
            activity.append(
                {
                    "address": address,
                    "n_tx": n_tx,
                    "n_tx_external": int(n_tx * 0.7),
                    "n_tx_internal": n_tx - int(n_tx * 0.7),
                    "first_ts": T0 - int(span * DAY),
                    "last_ts": T0,
                    "lifespan_days": span,
                    "n_counterparties": max(1, int(rng.poisson(n_counterparties))),
                    "gap_median": float(span * DAY / n_tx),
                    "gap_cv": float(max(0.01, rng.normal(gap_cv, 0.05))),
                    "n_inbound_value_tx": int(rng.poisson(20)) if earning else 0,
                    "total_in": total_in,
                    "total_out": total_out,
                    "counterparty_growth_slope": float(
                        max(0.0, rng.normal(growth, growth / 3 if growth else 0.001))
                    ),
                }
            )

    # ---- solo operators: one agent each, mostly funded by shared infrastructure
    for _ in range(spec.n_solo_operators):
        operator = factory.next()
        address = factory.next()
        emit_service(operator, operator, [address], bond=int(1e18))
        if rng.random() < spec.infra_share_of_solo:
            funder = infra_funders[int(rng.integers(len(infra_funders)))]
            emit_funding([address], funder, T0 - int(rng.integers(30, 400)) * DAY, 30 * DAY)
        else:
            emit_funding([address], factory.next(), T0 - int(rng.integers(30, 400)) * DAY, DAY)
        emit_activity([address])

    # ---- small fleets: one operator, several agents, one treasury, one window
    lo, hi = spec.small_fleet_range
    for _ in range(spec.n_small_fleet_operators):
        operator = factory.next()
        treasury = factory.next()
        size = int(rng.integers(lo, hi + 1))
        instances = [factory.next() for _ in range(size)]
        # Split across a few services, as real operators do.
        n_services = max(1, size // 4)
        for chunk in np.array_split(np.array(instances, dtype=object), n_services):
            emit_service(operator, operator, list(chunk), bond=int(1e18))
        emit_funding(instances, treasury, T0 - int(rng.integers(30, 400)) * DAY, 2 * 3600)
        emit_activity(instances)

    # ---- the large fleet: one operator, hundreds of single-instance services
    big_operator = factory.next()
    big_funder = factory.next()
    big_instances = [factory.next() for _ in range(spec.n_large_fleet_instances)]
    for address in big_instances:
        emit_service(big_operator, big_operator, [address], bond=int(1e18))
    emit_funding(big_instances, big_funder, T0 - 300 * DAY, 6 * 3600)
    emit_activity(
        big_instances,
        dormant=spec.large_fleet_dormant,
        earns=not spec.large_fleet_dormant,
        n_tx_mean=45.0,
    )

    # ---- Hop-style sybil rings: same structure, no economics
    malicious: list[dict[str, Any]] = []
    hop_funding: list[dict[str, Any]] = []
    hop_activity: list[dict[str, Any]] = []
    slo, shi = spec.sybil_ring_range
    for ring in range(spec.n_sybil_rings):
        funder = factory.next()
        size = int(rng.integers(slo, shi + 1))
        members = [factory.next() for _ in range(size)]
        start = T0 - int(rng.integers(500, 900)) * DAY
        for address in members:
            malicious.append(
                {
                    "address": address,
                    "issue": 1000 + ring,
                    "report_title": f"synthetic ring {ring}",
                    "label": "sybil",
                    "source": "synthetic",
                }
            )
            hop_funding.append(
                {
                    "address": address,
                    "first_funder": funder,
                    "first_funded_ts": int(start + rng.integers(0, 4 * 3600)),
                    "funding_chain": 1,
                    "chains_searched": "1,42161,10",
                }
            )
            n_tx = max(1, int(rng.poisson(50)))
            span = float(abs(rng.normal(55, 18)))
            # A third of farmers do receive value - they bridge funds in to
            # qualify - so `earns_revenue` alone cannot carry the separation.
            # What they never do is earn more than they spend, or accumulate
            # new counterparties.
            bridged_in = rng.random() < 0.35
            total_out_sybil = float(abs(rng.normal(1.0, 0.3)))
            hop_activity.append(
                {
                    "address": address,
                    "n_tx": n_tx,
                    "n_tx_external": n_tx,
                    "n_tx_internal": 0,
                    "first_ts": start,
                    "last_ts": start + int(span * DAY),
                    "lifespan_days": span,
                    "n_counterparties": max(1, int(rng.poisson(3))),
                    "gap_median": float(span * DAY / n_tx),
                    "gap_cv": float(max(0.01, rng.normal(0.3, 0.08))),
                    "n_inbound_value_tx": int(rng.poisson(2)) if bridged_in else 0,
                    "total_in": (
                        total_out_sybil * float(rng.uniform(0.05, 0.4))
                        if bridged_in
                        else 0.0
                    ),
                    "total_out": total_out_sybil,
                    "counterparty_growth_slope": float(
                        max(0.0, rng.normal(0.002, 0.001))
                    ),
                }
            )

    return {
        "services": pd.DataFrame(services),
        "operators": pd.DataFrame(operators),
        "owners": pd.DataFrame(owners),
        "bonds": pd.DataFrame(bonds),
        "first_funders": pd.DataFrame(funding),
        "activity": pd.DataFrame(activity),
        "malicious": pd.DataFrame(malicious),
        "hop_first_funders": pd.DataFrame(hop_funding),
        "hop_activity": pd.DataFrame(hop_activity),
        "_meta": pd.DataFrame(
            [{"big_operator": big_operator, "big_funder": big_funder,
              "infra_funders": ",".join(infra_funders)}]
        ),
    }


def write(config: Config, spec: SyntheticSpec | None = None) -> dict[str, Any]:
    """Generate a world and lay it out exactly where the real stages write."""
    config.ensure_dirs()
    frames = generate(spec)

    save_progress(frames["services"], config.raw("olas_services.parquet"))
    save_progress(frames["operators"], config.raw("operators.parquet"))
    save_progress(frames["owners"], config.raw("service_owners.parquet"))
    save_progress(frames["bonds"], config.raw("bonds.parquet"))
    save_progress(frames["first_funders"], config.raw("first_funders.parquet"))
    save_progress(frames["activity"], config.raw("activity.parquet"))
    save_progress(frames["hop_first_funders"], config.raw("hop_first_funders.parquet"))
    save_progress(frames["hop_activity"], config.raw("hop_activity.parquet"))
    save_progress(frames["malicious"], config.processed("malicious_set.parquet"))

    meta = frames["_meta"].iloc[0].to_dict()
    manifest = {
        "synthetic": True,
        "warning": "SYNTHETIC FIXTURES — never report these as results",
        "spec": vars(spec or SyntheticSpec()),
        "big_operator": meta["big_operator"],
        "big_funder": meta["big_funder"],
        "infrastructure_funders": meta["infra_funders"].split(","),
        "counts": {k: len(v) for k, v in frames.items() if not k.startswith("_")},
    }
    write_json(manifest, config.raw("synthetic_manifest.json"))
    return manifest
