from __future__ import annotations

import pytest

from sybilfpr.config import Config
from sybilfpr.synthetic import SyntheticSpec, generate


@pytest.fixture(scope="session")
def world():
    """One synthetic world, shared across tests that only read it."""
    return generate(SyntheticSpec(seed=7))


@pytest.fixture
def config(tmp_path) -> Config:
    return Config(base=tmp_path, etherscan_key="test-key").ensure_dirs()
