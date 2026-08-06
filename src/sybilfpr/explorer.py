"""Etherscan V2 multichain client.

One API key, many chains, selected with the ``chainid`` parameter.

Two things in here are load-bearing for the whole paper:

1. :meth:`Explorer.first_inbound` queries **both** ``txlist`` and
   ``txlistinternal``. Olas services fund their agents from Gnosis Safes, which
   are smart contracts, so their funding transfers are *internal* transactions
   and are invisible to ``txlist``. Querying only ``txlist`` silently inverts the
   paper's central result (guide 4.3).

2. A rate-limited response and an empty result are both ``status == "0"``. The
   guide's version treats them alike, which quietly records throttled addresses
   as unfunded and biases every cluster downward. :meth:`Explorer._get`
   distinguishes them and retries the throttle.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import requests

from .config import Config
from .ratelimit import RateLimiter

# Substrings Etherscan uses in `result`/`message` when it is throttling us,
# as opposed to legitimately reporting that an address has no transactions.
_THROTTLE_MARKERS = (
    "max rate limit reached",
    "max calls per sec",
    "rate limit",
    "too many requests",
)
_EMPTY_MARKERS = ("no transactions found", "no records found")


class RateLimitedError(RuntimeError):
    """The explorer throttled us and retries were exhausted."""


@dataclass
class ExplorerStats:
    """Call accounting, so the paper can report its real API budget."""

    calls: int = 0
    throttles: int = 0
    errors: int = 0
    empty: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "throttles": self.throttles,
            "errors": self.errors,
            "empty": self.empty,
        }


class Explorer:
    """Thin, rate-limited, retrying wrapper over the Etherscan V2 account API."""

    def __init__(
        self,
        config: Config,
        limiter: RateLimiter | None = None,
        session: requests.Session | None = None,
        max_retries: int = 5,
    ):
        self.config = config
        self.limiter = limiter or RateLimiter(config.calls_per_sec)
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.stats = ExplorerStats()

    # ------------------------------------------------------------------ core

    def _get(self, params: dict[str, Any]) -> list[dict] | str | None:
        """Perform one API call.

        Returns the ``result`` payload on success, ``None`` when the explorer
        says there is genuinely nothing there. Raises on exhausted retries.
        """
        params = dict(params)
        params.setdefault("chainid", self.config.chain_id)
        params["apikey"] = self.config.etherscan_key

        delay = 1.0
        last_message = ""
        for attempt in range(self.max_retries):
            self.limiter.wait()
            self.stats.calls += 1
            try:
                resp = self.session.get(
                    self.config.v2_api,
                    params=params,
                    timeout=self.config.request_timeout,
                )
                payload = resp.json()
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_message = str(exc)
                self.stats.errors += 1
                time.sleep(delay)
                delay *= 2
                continue

            if str(payload.get("status")) == "1":
                return payload.get("result")

            blob = f"{payload.get('message', '')} {payload.get('result', '')}".lower()
            last_message = blob.strip()

            if any(m in blob for m in _EMPTY_MARKERS):
                self.stats.empty += 1
                return None

            if any(m in blob for m in _THROTTLE_MARKERS):
                self.stats.throttles += 1
                time.sleep(delay)
                delay *= 2
                continue

            # Some other explorer-side error (bad key, unsupported chain, ...).
            self.stats.errors += 1
            time.sleep(delay)
            delay *= 2

        raise RateLimitedError(
            f"giving up after {self.max_retries} attempts: {last_message}"
        )

    def _account(self, action: str, address: str, **extra: Any) -> list[dict]:
        result = self._get(
            {
                "module": "account",
                "action": action,
                "address": address,
                "startblock": 0,
                "endblock": 99999999,
                "sort": "asc",
                **extra,
            }
        )
        return result if isinstance(result, list) else []

    # ------------------------------------------------------------------- ABI

    def get_abi(self, address: str, chain_id: int | None = None) -> list[dict]:
        """Fetch a verified contract's ABI straight from the explorer.

        Fetching rather than pasting guarantees the ABI matches deployed code.
        """
        result = self._get(
            {
                "module": "contract",
                "action": "getabi",
                "address": address,
                "chainid": chain_id or self.config.chain_id,
            }
        )
        if not isinstance(result, str):
            raise RuntimeError(f"could not fetch ABI for {address}: {result!r}")
        return json.loads(result)

    # --------------------------------------------------------- first funder

    def first_inbound(
        self, address: str, chain_id: int | None = None
    ) -> tuple[str | None, int | None]:
        """First address to send this address native tokens, and when.

        Checks normal **and** internal transfers and takes whichever came first.
        Returns ``(None, None)`` when the address was never funded on this chain.
        """
        address = address.lower()
        chain_id = chain_id or self.config.chain_id
        candidates: list[tuple[int, str]] = []

        for action in ("txlist", "txlistinternal"):
            try:
                txs = self._account(action, address, chainid=chain_id)
            except RateLimitedError:
                raise
            for tx in txs:
                if not _is_inbound_value_transfer(tx, address):
                    continue
                candidates.append((int(tx["timeStamp"]), (tx.get("from") or "").lower()))
                break  # sorted ascending, so the first hit is the earliest

        if not candidates:
            return None, None
        ts, funder = min(candidates)
        return funder, ts

    def first_inbound_multichain(
        self, address: str, chain_ids: Iterable[int]
    ) -> dict[str, Any]:
        """Earliest funding across several chains (Change 7).

        Hop sybils operated on Ethereum and its rollups; an address unfunded on
        L1 may well have been funded on Arbitrum or Optimism. We search in order
        and keep the globally earliest event, recording which chain it came from
        so coverage can be reported per chain.
        """
        best: tuple[int, str, int] | None = None
        searched: list[int] = []
        for chain_id in chain_ids:
            searched.append(chain_id)
            funder, ts = self.first_inbound(address, chain_id=chain_id)
            if funder is not None and ts is not None:
                if best is None or ts < best[0]:
                    best = (ts, funder, chain_id)
        if best is None:
            return {
                "address": address,
                "first_funder": None,
                "first_funded_ts": None,
                "funding_chain": None,
                "chains_searched": ",".join(str(c) for c in searched),
            }
        ts, funder, chain_id = best
        return {
            "address": address,
            "first_funder": funder,
            "first_funded_ts": ts,
            "funding_chain": chain_id,
            "chains_searched": ",".join(str(c) for c in searched),
        }

    # ------------------------------------------------------------- behaviour

    def activity_summary(
        self, address: str, chain_id: int | None = None, max_tx: int = 1000
    ) -> dict[str, Any]:
        """Behavioural profile of one address.

        Includes inbound value flow, which the structural heuristics ignore but
        the legitimacy features in Part 8 depend on: a farmer only ever spends,
        a real service also gets paid.
        """
        address = address.lower()
        chain_id = chain_id or self.config.chain_id
        txs = self._account(
            "txlist", address, chainid=chain_id, page=1, offset=max_tx
        )
        internal = self._account(
            "txlistinternal", address, chainid=chain_id, page=1, offset=max_tx
        )

        combined = txs + internal
        if not combined:
            return {
                "address": address,
                "n_tx": 0,
                "n_tx_external": 0,
                "n_tx_internal": 0,
                "n_counterparties": 0,
                "n_inbound_value_tx": 0,
                "total_in": 0.0,
                "total_out": 0.0,
                "counterparty_growth_slope": 0.0,
                "lifespan_days": 0.0,
                "gap_cv": None,
                "gap_median": None,
                "first_ts": None,
                "last_ts": None,
            }

        return summarize_transactions(address, txs, internal)


def _is_inbound_value_transfer(tx: dict, address: str) -> bool:
    """True when ``tx`` moved a non-zero native amount *to* ``address``.

    Failed internal transfers carry ``isError == "1"`` and move nothing; counting
    them would attribute funding to a call that never delivered value.
    """
    if (tx.get("to") or "").lower() != address.lower():
        return False
    if str(tx.get("isError", "0")) == "1":
        return False
    try:
        return int(tx.get("value", 0)) > 0
    except (TypeError, ValueError):
        return False


def summarize_transactions(
    address: str, txs: list[dict], internal: list[dict] | None = None
) -> dict[str, Any]:
    """Turn raw transaction lists into the behavioural feature row.

    Split out from :class:`Explorer` so it can be unit-tested and reused on
    cached raw responses without touching the network.
    """
    address = address.lower()
    internal = internal or []
    combined = list(txs) + list(internal)

    timestamps = sorted(int(t["timeStamp"]) for t in combined if t.get("timeStamp"))
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]

    counterparties = set()
    total_in = 0.0
    total_out = 0.0
    n_inbound_value = 0
    for t in combined:
        to_addr = (t.get("to") or "").lower()
        from_addr = (t.get("from") or "").lower()
        other = to_addr if from_addr == address else from_addr
        if other:
            counterparties.add(other)
        try:
            value = int(t.get("value", 0)) / 1e18
        except (TypeError, ValueError):
            value = 0.0
        if to_addr == address and value > 0:
            total_in += value
            n_inbound_value += 1
        elif from_addr == address and value > 0:
            total_out += value

    # Counterparty growth: do new partners keep appearing, or was there a fixed
    # target list? Slope of the distinct-counterparty curve against time, in
    # new counterparties per day.
    growth = _counterparty_growth_slope(address, combined)

    gap_mean = float(np.mean(gaps)) if gaps else 0.0
    return {
        "address": address,
        "n_tx": len(combined),
        "n_tx_external": len(txs),
        "n_tx_internal": len(internal),
        "first_ts": timestamps[0] if timestamps else None,
        "last_ts": timestamps[-1] if timestamps else None,
        "lifespan_days": (timestamps[-1] - timestamps[0]) / 86400 if timestamps else 0.0,
        "n_counterparties": len(counterparties),
        "gap_median": float(np.median(gaps)) if gaps else None,
        # Coefficient of variation of inter-transaction gaps.
        # LOW = metronomic = bot-like. Legitimate agents score low too - that is
        # precisely the false-positive source this paper documents.
        "gap_cv": float(np.std(gaps) / gap_mean) if gaps and gap_mean > 0 else None,
        "n_inbound_value_tx": n_inbound_value,
        "total_in": total_in,
        "total_out": total_out,
        "counterparty_growth_slope": growth,
    }


def _counterparty_growth_slope(address: str, txs: list[dict]) -> float:
    """New distinct counterparties per day, by least squares."""
    events = []
    for t in txs:
        if not t.get("timeStamp"):
            continue
        to_addr = (t.get("to") or "").lower()
        from_addr = (t.get("from") or "").lower()
        other = to_addr if from_addr == address else from_addr
        if other:
            events.append((int(t["timeStamp"]), other))
    if len(events) < 3:
        return 0.0

    events.sort()
    seen: set[str] = set()
    xs, ys = [], []
    t0 = events[0][0]
    for ts, other in events:
        seen.add(other)
        xs.append((ts - t0) / 86400)
        ys.append(len(seen))
    if max(xs) <= 0:
        return 0.0
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)
