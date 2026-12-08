"""Addresses that can never be a member of either population.

The zero address and the Ethereum precompiles (``0x…01`` to ``0x…0a``) are not
accounts anybody operates. They turn up in the raw inputs anyway - the Olas
registry lists the zero address as an "instance" of some services, and Sybil
reports quote precompiles and null addresses in passing - and each one has a
long on-chain history that is nothing to do with an agent or a farmer. They are
removed from **both** sets at the point where each set is built.
"""

from __future__ import annotations

from typing import Any

ZERO_ADDRESS = "0x" + "0" * 40

# 0x01 (ecrecover) .. 0x0a (KZG point evaluation).
PRECOMPILES = frozenset("0x" + format(i, "040x") for i in range(1, 0x0A + 1))

RESERVED_ADDRESSES = frozenset({ZERO_ADDRESS}) | PRECOMPILES


def is_reserved(address: Any) -> bool:
    """True for the zero address and the precompiles, in any letter case."""
    return str(address).lower() in RESERVED_ADDRESSES
