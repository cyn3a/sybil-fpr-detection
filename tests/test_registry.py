"""Tests for ABI resolution and output decoding.

Registry function names and field order vary between contract versions. The
guide's advice is to print a raw tuple and count positions by eye; this module
reads the names out of the ABI instead, so these tests pin that behaviour.
"""

from __future__ import annotations

import pytest

from sybilfpr import registry as R


def make_abi(names):
    return [{"type": "function", "name": n, "outputs": []} for n in names]


class StubRegistry(R.ServiceRegistry):
    """Bypasses web3 so resolution can be tested without a chain."""

    def __init__(self, abi, returns=None):
        self.abi = abi
        self._resolved = {}
        self._returns = returns or {}
        self.calls = []

    def _call(self, role, *args):
        self.calls.append((role, args))
        value = self._returns.get(role)
        return value(*args) if callable(value) else value


def test_resolution_prefers_the_canonical_name():
    reg = StubRegistry(make_abi(["totalSupply", "totalServices", "getService"]))
    assert reg.resolve("total").name == "totalSupply"


def test_resolution_falls_back_to_an_alternative_name():
    reg = StubRegistry(make_abi(["totalServices", "mapServices"]))
    assert reg.resolve("total").name == "totalServices"
    assert reg.resolve("service").name == "mapServices"


def test_resolution_is_case_insensitive():
    reg = StubRegistry(make_abi(["TotalSupply"]))
    assert reg.resolve("total").name == "TotalSupply"


def test_resolution_falls_back_to_a_substring_match():
    reg = StubRegistry(make_abi(["mapAgentInstanceOperatorsV2"]))
    assert reg.resolve("operator").name == "mapAgentInstanceOperatorsV2"


def test_a_missing_function_fails_loudly_and_lists_what_exists():
    reg = StubRegistry(make_abi(["somethingElse"]))
    with pytest.raises(R.RegistryFunctionMissing) as exc:
        reg.resolve("total")
    assert "somethingElse" in str(exc.value)


def test_outputs_are_labelled_from_the_abi_not_by_position():
    """Field order varies by contract version; the ABI carries the names."""
    abi = [
        {
            "type": "function",
            "name": "getService",
            "outputs": [
                {"name": "securityDeposit", "type": "uint96"},
                {"name": "multisig", "type": "address"},
                {"name": "configHash", "type": "bytes32"},
                {"name": "threshold", "type": "uint32"},
                {"name": "maxNumAgentInstances", "type": "uint32"},
                {"name": "numAgentInstances", "type": "uint32"},
                {"name": "state", "type": "uint8"},
            ],
        }
    ]
    reg = StubRegistry(abi, {"service": lambda sid: (10**18, "0xMULTI", b"h", 1, 4, 3, 4)})
    record = reg.get_service(7)
    assert record["securityDeposit"] == 10**18
    assert record["multisig"] == "0xMULTI"
    assert record["numAgentInstances"] == 3
    assert record["state_name"] == "Deployed"


def test_unnamed_outputs_get_positional_fallback_names():
    abi = [{"type": "function", "name": "getService",
            "outputs": [{"name": "", "type": "uint256"}]}]
    reg = StubRegistry(abi, {"service": lambda sid: (5,)})
    assert reg.get_service(1)["field_0"] == 5


def test_agent_instances_are_located_by_type_not_position():
    """The call returns (count, [addresses]); a reordered ABI must not yield
    garbage addresses."""
    abi = make_abi(["getAgentInstances"])
    reg = StubRegistry(abi, {"instances": lambda sid: (2, ["0xAA", "0xBB"])})
    assert reg.get_agent_instances(1) == ["0xaa", "0xbb"]


def test_agent_instances_handles_a_bare_address_list():
    abi = make_abi(["getAgentInstances"])
    reg = StubRegistry(abi, {"instances": lambda sid: ["0xAA"]})
    assert reg.get_agent_instances(1) == ["0xaa"]


def test_zero_operator_is_reported_as_missing():
    abi = make_abi(["mapAgentInstanceOperators"])
    reg = StubRegistry(abi, {"operator": lambda a: "0x" + "0" * 40})

    class NoWeb3:
        @staticmethod
        def to_checksum_address(a):
            return a

    reg._Web3 = NoWeb3
    assert reg.get_operator("0xabc") is None


def test_service_state_names_cover_the_contract_enum():
    assert R.SERVICE_STATES[4] == "Deployed"
    assert R.SERVICE_STATES[1] == "PreRegistration"


def test_collect_services_records_errors_without_aborting_the_sweep():
    abi = make_abi(["totalSupply", "getService", "getAgentInstances"])

    def service(sid):
        if sid == 2:
            raise RuntimeError("reverted")
        return (10**18, "0xM", b"", 1, 1, 1, 4)

    reg = StubRegistry(
        [
            {"type": "function", "name": "getService",
             "outputs": [{"name": "securityDeposit"}, {"name": "multisig"},
                         {"name": "configHash"}, {"name": "threshold"},
                         {"name": "maxNumAgentInstances"},
                         {"name": "numAgentInstances"}, {"name": "state"}]},
            *abi,
        ],
        {"service": service, "instances": lambda sid: (1, [f"0xa{sid}"])},
    )
    frame = R.collect_services(reg, total=3)
    assert len(frame) == 3
    assert frame.set_index("service_id").loc[2, "error"] == "reverted"
    assert frame.set_index("service_id").loc[1, "instances"] == ["0xa1"]
