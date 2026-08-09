"""Tests for the collection layer.

The first test in this file is the most important one in the repository. If
internal transactions stop being queried, the paper's central result silently
inverts and nothing else fails.
"""

from __future__ import annotations

import pytest

from sybilfpr.config import Config
from sybilfpr.explorer import (
    Explorer,
    ExplorerPermanentError,
    RateLimitedError,
    summarize_transactions,
)
from sybilfpr.ratelimit import RateLimiter

AGENT = "0x" + "a" * 40
SAFE = "0x" + "5" * 40
EOA = "0x" + "e" * 40


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200

    def json(self):
        return self.payload


class FakeSession:
    """Returns canned payloads keyed by the `action` parameter."""

    def __init__(self, by_action, fail_first: int = 0):
        self.by_action = by_action
        self.calls = []
        self.fail_first = fail_first

    def get(self, url, params=None, timeout=None):
        params = params or {}
        self.calls.append(params)
        if self.fail_first > 0:
            self.fail_first -= 1
            return FakeResponse({"status": "0", "message": "NOTOK",
                                 "result": "Max rate limit reached"})
        payload = self.by_action.get(params.get("action"))
        if payload is None:
            return FakeResponse({"status": "0", "message": "No transactions found",
                                 "result": []})
        return FakeResponse({"status": "1", "result": payload})


def make_explorer(session, per_sec=1000.0) -> Explorer:
    config = Config(etherscan_key="k", calls_per_sec=per_sec)
    return Explorer(config, limiter=RateLimiter(per_sec), session=session)


def test_first_funder_comes_from_internal_transactions():
    """Funding by a Gnosis Safe is an internal transfer and must be found.

    txlist here contains only an *outbound* call, exactly as it would for a real
    Olas agent: the agent was funded by its service Safe (a contract), so the
    inbound value appears solely in txlistinternal. Querying txlist alone would
    report this agent as unfunded, break its cluster, and invert the FPR.
    """
    session = FakeSession(
        {
            "txlist": [
                {"timeStamp": "2000", "from": AGENT, "to": EOA, "value": "5"},
            ],
            "txlistinternal": [
                {"timeStamp": "1000", "from": SAFE, "to": AGENT, "value": "10"},
            ],
        }
    )
    funder, ts = make_explorer(session).first_inbound(AGENT)
    assert funder == SAFE
    assert ts == 1000


def test_first_funder_takes_the_earliest_across_both_endpoints():
    session = FakeSession(
        {
            "txlist": [{"timeStamp": "500", "from": EOA, "to": AGENT, "value": "3"}],
            "txlistinternal": [
                {"timeStamp": "900", "from": SAFE, "to": AGENT, "value": "10"}
            ],
        }
    )
    funder, ts = make_explorer(session).first_inbound(AGENT)
    assert (funder, ts) == (EOA, 500)


def test_zero_value_and_failed_transfers_are_not_funding():
    """A zero-value call and a reverted internal call both deliver nothing."""
    session = FakeSession(
        {
            "txlist": [{"timeStamp": "100", "from": EOA, "to": AGENT, "value": "0"}],
            "txlistinternal": [
                {"timeStamp": "200", "from": SAFE, "to": AGENT, "value": "10",
                 "isError": "1"},
                {"timeStamp": "300", "from": SAFE, "to": AGENT, "value": "7"},
            ],
        }
    )
    funder, ts = make_explorer(session).first_inbound(AGENT)
    assert (funder, ts) == (SAFE, 300)


def test_unfunded_address_returns_none():
    funder, ts = make_explorer(FakeSession({})).first_inbound(AGENT)
    assert (funder, ts) == (None, None)


def test_rate_limit_is_retried_not_recorded_as_unfunded():
    """A throttled response must never be mistaken for 'no transactions'.

    Both come back as status "0". Conflating them records live addresses as
    unfunded, shrinking every cluster and biasing the FPR down.
    """
    session = FakeSession(
        {"txlist": [{"timeStamp": "10", "from": EOA, "to": AGENT, "value": "1"}]},
        fail_first=2,
    )
    explorer = make_explorer(session)
    explorer.max_retries = 4
    funder, ts = explorer.first_inbound(AGENT)
    assert funder == EOA
    assert explorer.stats.throttles == 2


def test_persistent_rate_limit_raises_rather_than_lying():
    session = FakeSession({"txlist": []}, fail_first=99)
    explorer = make_explorer(session)
    explorer.max_retries = 2
    with pytest.raises(RateLimitedError):
        explorer.first_inbound(AGENT)


def test_multichain_search_keeps_the_globally_earliest_funding():
    class PerChainSession(FakeSession):
        def get(self, url, params=None, timeout=None):
            params = params or {}
            self.calls.append(params)
            chain = int(params.get("chainid"))
            if chain == 1 and params["action"] == "txlist":
                return FakeResponse(
                    {"status": "1",
                     "result": [{"timeStamp": "900", "from": EOA, "to": AGENT,
                                 "value": "1"}]}
                )
            if chain == 42161 and params["action"] == "txlist":
                return FakeResponse(
                    {"status": "1",
                     "result": [{"timeStamp": "100", "from": SAFE, "to": AGENT,
                                 "value": "1"}]}
                )
            return FakeResponse({"status": "0", "message": "No transactions found"})

    row = make_explorer(PerChainSession({})).first_inbound_multichain(
        AGENT, [1, 42161, 10]
    )
    assert row["first_funder"] == SAFE
    assert row["funding_chain"] == 42161
    assert row["chains_searched"] == "1,42161,10"


def test_summarize_transactions_counts_inbound_value_and_growth():
    txs = [
        {"timeStamp": "0", "from": EOA, "to": AGENT, "value": str(2 * 10**18)},
        {"timeStamp": str(86400), "from": AGENT, "to": "0x" + "1" * 40,
         "value": str(10**18)},
        {"timeStamp": str(2 * 86400), "from": AGENT, "to": "0x" + "2" * 40,
         "value": str(10**18)},
    ]
    summary = summarize_transactions(AGENT, txs)
    assert summary["n_tx"] == 3
    assert summary["n_inbound_value_tx"] == 1
    assert summary["total_in"] == pytest.approx(2.0)
    assert summary["total_out"] == pytest.approx(2.0)
    assert summary["n_counterparties"] == 3
    assert summary["lifespan_days"] == pytest.approx(2.0)
    assert summary["counterparty_growth_slope"] > 0


def test_gap_cv_is_near_zero_for_metronomic_activity():
    """Low CV is the 'this is a bot' signal - and agents are bots."""
    txs = [
        {"timeStamp": str(i * 300), "from": AGENT, "to": EOA, "value": "1"}
        for i in range(20)
    ]
    assert summarize_transactions(AGENT, txs)["gap_cv"] == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------- plan-blocked chains


class PermanentSession(FakeSession):
    """Etherscan's answer when the key's plan does not cover a chain."""

    def __init__(self, blocked_chains, ok_payload=None):
        super().__init__({})
        self.blocked = set(blocked_chains)
        self.ok_payload = ok_payload or []

    def get(self, url, params=None, timeout=None):
        params = params or {}
        self.calls.append(params)
        if int(params.get("chainid")) in self.blocked:
            return FakeResponse(
                {
                    "status": "0",
                    "message": "NOTOK",
                    "result": "Free API access is not supported for this chain. "
                    "Please upgrade your API plan for full chain coverage.",
                }
            )
        return FakeResponse({"status": "1", "result": self.ok_payload})


def test_a_plan_blocked_chain_fails_immediately_without_retrying():
    """Retrying an unsupported chain costs ~31s per address and never works.

    This is what turned one bad configuration into 24 hours of wall-clock.
    """
    session = PermanentSession(blocked_chains={1})
    explorer = make_explorer(session)
    with pytest.raises(ExplorerPermanentError):
        explorer.first_inbound(AGENT, chain_id=1)
    assert len(session.calls) == 1  # one call, not five
    assert explorer.stats.permanent == 1


def test_an_unavailable_chain_does_not_discard_the_chains_that_worked():
    """L1 answered; a rollup the plan excludes must not throw that away."""
    session = PermanentSession(
        blocked_chains={42161, 10},
        ok_payload=[{"timeStamp": "500", "from": SAFE, "to": AGENT, "value": "9"}],
    )
    row = make_explorer(session).first_inbound_multichain(AGENT, [1, 42161, 10])
    assert row["first_funder"] == SAFE
    assert row["funding_chain"] == 1
    assert row["chains_searched"] == "1"
    assert row["chains_unavailable"] == "42161,10"


def test_every_chain_blocked_raises_with_an_actionable_message():
    session = PermanentSession(blocked_chains={1, 42161, 10})
    with pytest.raises(ExplorerPermanentError) as exc:
        make_explorer(session).first_inbound_multichain(AGENT, [1, 42161, 10])
    assert "are available on this API plan" in str(exc.value)


def test_check_chain_reports_availability_per_chain():
    explorer = make_explorer(PermanentSession(blocked_chains={42161}))
    assert explorer.check_chain(1)["available"] is True
    blocked = explorer.check_chain(42161)
    assert blocked["available"] is False
    assert "not supported for this chain" in blocked["reason"].lower()


def test_an_invalid_api_key_is_also_permanent():
    class BadKeySession(FakeSession):
        def get(self, url, params=None, timeout=None):
            self.calls.append(params or {})
            return FakeResponse(
                {"status": "0", "message": "NOTOK", "result": "Invalid API Key"}
            )

    session = BadKeySession({})
    with pytest.raises(ExplorerPermanentError):
        make_explorer(session).first_inbound(AGENT)
    assert len(session.calls) == 1
