from pathlib import Path

import pytest

ROUTER = Path(__file__).resolve().parents[1] / "examples" / "router"


@pytest.fixture
def router():
    return ROUTER
