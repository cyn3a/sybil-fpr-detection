"""The Olas service registry — the source of ground truth.

The registry is a public, on-chain company register for autonomous agent
services. For every service it records the operator, the exact list of agent
wallet addresses, and the bond the operator locked up. That is what makes the
benign set defensible: a public declaration, backed by money at risk.

Function names differ between registry versions (``ServiceRegistry`` vs
``ServiceRegistryL2``, and across deployments), so nothing here hard-codes a
name. :class:`ServiceRegistry` resolves each call it needs against the ABI it
actually fetched, and tells you clearly when a function is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

from .config import Config
from .explorer import Explorer
from .ratelimit import RateLimiter

# ServiceRegistry.ServiceState, from the Autonolas registries contracts.
SERVICE_STATES = {
    0: "NonExistent",
    1: "PreRegistration",
    2: "ActiveRegistration",
    3: "FinishedRegistration",
    4: "Deployed",
    5: "TerminatedBonded",
}
# States in which a service is actually operating.
LIVE_STATES = {"Deployed"}

# Candidate names per logical call, most-likely first. Resolution is
# case-insensitive and falls back to substring matching.
_CANDIDATES: dict[str, tuple[str, ...]] = {
    "total": ("totalSupply", "totalServices"),
    "service": ("getService", "mapServices"),
    "instances": ("getAgentInstances", "getServiceAgentInstances"),
    "operator": (
        "mapAgentInstanceOperators",
        "getOperator",
        "mapAgentInstanceOperator",
    ),
    "owner": ("ownerOf",),
    "bond": ("getOperatorBalance", "mapOperatorAndServiceIdOperatorBalances"),
}


class RegistryFunctionMissing(RuntimeError):
    """The deployed ABI has no function matching a call we need."""


@dataclass
class ResolvedFunction:
    name: str
    output_names: tuple[str, ...]


class ServiceRegistry:
    """Read-only view of an Olas service registry contract."""

    def __init__(
        self,
        address: str,
        abi: list[dict],
        rpc_url: str,
        limiter: RateLimiter | None = None,
    ):
        try:
            from web3 import Web3
        except ImportError as exc:  # pragma: no cover - exercised only without web3
            raise ImportError(
                "reading the registry needs web3: pip install 'sybilfpr[chain]'"
            ) from exc

        self._Web3 = Web3
        self.address = Web3.to_checksum_address(address)
        self.abi = abi
        self.limiter = limiter or RateLimiter(3.0)
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        if not self.w3.is_connected():
            raise ConnectionError(f"RPC not reachable: {rpc_url}")
        self.contract = self.w3.eth.contract(address=self.address, abi=abi)
        self._resolved: dict[str, ResolvedFunction] = {}

    # ------------------------------------------------------------ ABI wiring

    @classmethod
    def from_config(cls, config: Config, explorer: Explorer | None = None) -> "ServiceRegistry":
        config.require("registry_address", "etherscan_key", "rpc_url")
        explorer = explorer or Explorer(config)
        abi = explorer.get_abi(config.registry_address)
        return cls(config.registry_address, abi, config.rpc_url, explorer.limiter)

    def function_names(self) -> list[str]:
        return sorted(f["name"] for f in self.abi if f.get("type") == "function")

    def resolve(self, role: str) -> ResolvedFunction:
        """Find the ABI function implementing ``role`` on this deployment."""
        if role in self._resolved:
            return self._resolved[role]

        candidates = _CANDIDATES[role]
        by_name = {
            f["name"]: f for f in self.abi if f.get("type") == "function"
        }

        chosen = None
        for cand in candidates:
            for name in by_name:
                if name.lower() == cand.lower():
                    chosen = by_name[name]
                    break
            if chosen:
                break
        if chosen is None:  # last resort: substring match on the primary name
            stem = candidates[0].lower()
            for name, f in by_name.items():
                if stem in name.lower() or name.lower() in stem:
                    chosen = f
                    break
        if chosen is None:
            raise RegistryFunctionMissing(
                f"no function for {role!r} in the deployed ABI. "
                f"Tried {candidates}. Available: {self.function_names()}"
            )

        outputs = tuple(o.get("name") or "" for o in chosen.get("outputs", []))
        resolved = ResolvedFunction(chosen["name"], outputs)
        self._resolved[role] = resolved
        return resolved

    def _call(self, role: str, *args: Any) -> Any:
        fn = self.resolve(role)
        self.limiter.wait()
        return getattr(self.contract.functions, fn.name)(*args).call()

    def _call_named(self, role: str, *args: Any) -> dict[str, Any]:
        """Call and label the outputs using the ABI's own output names.

        This replaces the guide's "print the raw tuple and count positions by
        eye" step: field *order* varies between contract versions, but the ABI
        always ships the names alongside, so we read them from there.
        """
        fn = self.resolve(role)
        raw = self._call(role, *args)
        values = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        out: dict[str, Any] = {}
        for i, value in enumerate(values):
            name = fn.output_names[i] if i < len(fn.output_names) else ""
            out[name or f"field_{i}"] = value
        return out

    # -------------------------------------------------------------- queries

    def total_services(self) -> int:
        return int(self._call("total"))

    def get_service(self, service_id: int) -> dict[str, Any]:
        record = self._call_named("service", int(service_id))
        state = record.get("state")
        if isinstance(state, int):
            record["state_name"] = SERVICE_STATES.get(state, f"Unknown({state})")
        return record

    def get_agent_instances(self, service_id: int) -> list[str]:
        """Agent wallet addresses belonging to a service.

        The call returns ``(numAgentInstances, agentInstances)`` on the versions
        we have seen, but we locate the address list by type rather than
        position so a reordered ABI cannot silently produce garbage.
        """
        raw = self._call("instances", int(service_id))
        addresses = _extract_address_list(raw)
        return [a.lower() for a in addresses]

    def get_operator(self, agent_address: str) -> str | None:
        result = self._call(
            "operator", self._Web3.to_checksum_address(agent_address)
        )
        if isinstance(result, (list, tuple)):
            result = result[0]
        operator = str(result).lower()
        return None if _is_zero_address(operator) else operator

    def get_owner(self, service_id: int) -> str | None:
        """Service owner. The registry is an ERC-721; each service is a token."""
        try:
            owner = str(self._call("owner", int(service_id))).lower()
        except Exception:  # burned or nonexistent token
            return None
        return None if _is_zero_address(owner) else owner

    def get_bond(self, operator: str, service_id: int) -> int:
        """Operator's locked bond for a service, in wei.

        Bonding is the core of the "credibly benign" argument: Sybil economics
        need near-zero cost per identity, and a bond destroys that.
        """
        try:
            value = self._call(
                "bond", self._Web3.to_checksum_address(operator), int(service_id)
            )
        except Exception:
            return 0
        if isinstance(value, (list, tuple)):
            value = value[0]
        return int(value)


# ---------------------------------------------------------------- collection


def collect_services(
    registry: ServiceRegistry,
    total: int | None = None,
    progress: Callable[[Iterable], Iterable] | None = None,
) -> pd.DataFrame:
    """Pull every service and its agent addresses (guide 3.5).

    Errors are recorded per service rather than raised, so one bad id cannot
    cost you the whole sweep.
    """
    total = total if total is not None else registry.total_services()
    ids = range(1, total + 1)
    rows = []
    for sid in (progress(ids) if progress else ids):
        row: dict[str, Any] = {"service_id": sid}
        try:
            service = registry.get_service(sid)
            row["n_instances_declared"] = _first_int(
                service, ("numAgentInstances", "maxNumAgentInstances")
            )
            row["state"] = service.get("state")
            row["state_name"] = service.get("state_name")
            row["security_deposit"] = _first_int(service, ("securityDeposit",))
            row["multisig"] = _lower_or_none(service.get("multisig"))
            row["threshold"] = service.get("threshold")
            row["raw_service"] = str(service)
            row["instances"] = registry.get_agent_instances(sid)
            row["n_instances"] = len(row["instances"])
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows)


def collect_operators(
    registry: ServiceRegistry,
    addresses: Sequence[str],
    progress: Callable[[Iterable], Iterable] | None = None,
) -> pd.DataFrame:
    """Map each agent instance to the operator that registered it (Change 1)."""
    rows = []
    for addr in (progress(addresses) if progress else addresses):
        try:
            rows.append({"address": addr, "operator": registry.get_operator(addr)})
        except Exception as exc:  # noqa: BLE001
            rows.append({"address": addr, "operator": None, "error": str(exc)})
    return pd.DataFrame(rows)


def collect_owners(
    registry: ServiceRegistry,
    service_ids: Sequence[int],
    progress: Callable[[Iterable], Iterable] | None = None,
) -> pd.DataFrame:
    """Map each service to its ERC-721 owner (Change 1)."""
    rows = []
    for sid in (progress(service_ids) if progress else service_ids):
        try:
            rows.append({"service_id": int(sid), "service_owner": registry.get_owner(sid)})
        except Exception as exc:  # noqa: BLE001
            rows.append({"service_id": int(sid), "service_owner": None, "error": str(exc)})
    return pd.DataFrame(rows)


def collect_bonds(
    registry: ServiceRegistry,
    pairs: Sequence[tuple[str, int]],
    progress: Callable[[Iterable], Iterable] | None = None,
) -> pd.DataFrame:
    """Bond locked per (operator, service) pair — a legitimacy feature."""
    rows = []
    for operator, sid in (progress(pairs) if progress else pairs):
        bond = registry.get_bond(operator, sid) if operator else 0
        rows.append({"operator": operator, "service_id": int(sid), "bond": bond})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- utils


def _extract_address_list(raw: Any) -> list[str]:
    if isinstance(raw, (list, tuple)):
        for element in raw:
            if isinstance(element, (list, tuple)) and all(
                isinstance(x, str) for x in element
            ):
                return list(element)
        if all(isinstance(x, str) for x in raw):
            return list(raw)
    return []


def _is_zero_address(addr: str) -> bool:
    return addr.lower() == "0x" + "0" * 40


def _first_int(record: dict[str, Any], names: Sequence[str]) -> int | None:
    for name in names:
        value = record.get(name)
        if isinstance(value, int):
            return value
    return None


def _lower_or_none(value: Any) -> str | None:
    return str(value).lower() if isinstance(value, str) else None
