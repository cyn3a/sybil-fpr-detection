"""sybilfpr — measuring how often Sybil detectors accuse legitimate agent fleets.

The claim the code exists to test:

    The heuristic that flags a Sybil ring — many addresses funded from one
    source — is the defining structural signature of a legitimate agent fleet.

Ground truth is the Olas service registry: a public, on-chain, bonded
declaration that a set of wallets shares one operator and performs declared
work. Run the deployed heuristics against it and every flagged address is a
provable false positive.
"""

from .config import Config
from .ratelimit import RateLimiter
from .storage import load_progress, resumable_map, save_progress

__version__ = "0.1.0"

__all__ = [
    "Config",
    "RateLimiter",
    "load_progress",
    "save_progress",
    "resumable_map",
    "__version__",
]
