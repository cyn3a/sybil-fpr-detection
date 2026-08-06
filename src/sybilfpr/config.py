"""Configuration: paths, chain ids, API credentials.

Everything the pipeline needs to know about *where* data lives and *how* to reach
the chain lives here. Nothing else in the package reads ``os.environ`` directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

# Chain ids used by the Etherscan V2 multichain API.
GNOSIS = 100
BASE_CHAIN = 8453
ETHEREUM = 1
ARBITRUM = 42161
OPTIMISM = 10

CHAIN_NAMES = {
    ETHEREUM: "ethereum",
    OPTIMISM: "optimism",
    GNOSIS: "gnosis",
    BASE_CHAIN: "base",
    ARBITRUM: "arbitrum",
}

DEFAULT_RPCS = {
    GNOSIS: "https://rpc.gnosischain.com",
    BASE_CHAIN: "https://mainnet.base.org",
    ETHEREUM: "https://eth.llamarpc.com",
}

# Subdirectories created under ``base``. ``raw`` holds unprocessed API responses,
# ``processed`` holds the analysis-ready tables, the rest are outputs.
SUBDIRS = ("raw", "processed", "features", "results", "figures")


@dataclass
class Config:
    """Runtime configuration.

    Resolution order for every field: explicit argument > environment variable >
    ``config.yaml`` > the default below.
    """

    base: Path = Path("data")
    chain_id: int = GNOSIS
    rpc_url: str = DEFAULT_RPCS[GNOSIS]
    etherscan_key: str = ""
    github_token: str = ""
    registry_address: str = ""
    v2_api: str = "https://api.etherscan.io/v2/api"
    # Deliberately below the documented free-tier limit; see docs/METHODS.md.
    calls_per_sec: float = 3.0
    request_timeout: int = 30
    # Chains searched, in order, when an address has no funding on the primary
    # chain (Change 7 — Hop sybils were funded on L1 *or* a rollup).
    hop_chains: tuple[int, ...] = (ETHEREUM, ARBITRUM, OPTIMISM)
    extra: dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------- loading

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "Config":
        """Build a Config from a YAML file, the environment, and overrides."""
        data: dict[str, Any] = {}

        path = Path(path) if path else Path("config.yaml")
        if path.exists():
            loaded = yaml.safe_load(path.read_text()) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"{path} must contain a YAML mapping")
            data.update(loaded)

        env_map = {
            "base": "SYBILFPR_BASE",
            "chain_id": "SYBILFPR_CHAIN_ID",
            "rpc_url": "SYBILFPR_RPC_URL",
            "etherscan_key": "ETHERSCAN_KEY",
            "github_token": "GITHUB_TOKEN",
            "registry_address": "SYBILFPR_REGISTRY",
        }
        for field_name, env_name in env_map.items():
            value = os.environ.get(env_name)
            if value:
                data[field_name] = value

        data.update({k: v for k, v in overrides.items() if v is not None})

        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        extra = {k: v for k, v in data.items() if k not in known}
        kwargs = {k: v for k, v in data.items() if k in known}

        if "base" in kwargs:
            kwargs["base"] = Path(kwargs["base"]).expanduser()
        if "chain_id" in kwargs:
            kwargs["chain_id"] = int(kwargs["chain_id"])
        if "calls_per_sec" in kwargs:
            kwargs["calls_per_sec"] = float(kwargs["calls_per_sec"])
        if "hop_chains" in kwargs:
            kwargs["hop_chains"] = tuple(int(c) for c in kwargs["hop_chains"])
        if "registry_address" in kwargs and kwargs["registry_address"]:
            kwargs["registry_address"] = str(kwargs["registry_address"]).lower()

        cfg = cls(**kwargs)
        cfg.extra = extra
        return cfg

    # ------------------------------------------------------------------ paths

    def ensure_dirs(self) -> "Config":
        for d in SUBDIRS:
            (self.base / d).mkdir(parents=True, exist_ok=True)
        return self

    def path(self, subdir: str, name: str) -> Path:
        if subdir not in SUBDIRS:
            raise ValueError(f"unknown subdir {subdir!r}; expected one of {SUBDIRS}")
        (self.base / subdir).mkdir(parents=True, exist_ok=True)
        return self.base / subdir / name

    def raw(self, name: str) -> Path:
        return self.path("raw", name)

    def processed(self, name: str) -> Path:
        return self.path("processed", name)

    def features(self, name: str) -> Path:
        return self.path("features", name)

    def results(self, name: str) -> Path:
        return self.path("results", name)

    def figures(self, name: str) -> Path:
        return self.path("figures", name)

    # ----------------------------------------------------------------- checks

    def require(self, *fields: str) -> None:
        """Fail loudly and early when a credential the stage needs is absent."""
        missing = [f for f in fields if not getattr(self, f, None)]
        if missing:
            raise RuntimeError(
                "missing required configuration: "
                + ", ".join(missing)
                + ". Set them in config.yaml or the environment "
                "(see config.example.yaml)."
            )

    @property
    def chain_name(self) -> str:
        return CHAIN_NAMES.get(self.chain_id, str(self.chain_id))

    def redacted(self) -> dict[str, Any]:
        """Config as a dict, safe to print or write into a results manifest."""
        d = asdict(self)
        d["base"] = str(self.base)
        for secret in ("etherscan_key", "github_token"):
            d[secret] = f"<set:{len(d[secret])} chars>" if d[secret] else "<unset>"
        return d
