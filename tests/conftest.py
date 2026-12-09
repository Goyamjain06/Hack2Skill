import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_desk.config import UNIVERSE  # noqa: E402
from research_desk.data.loader import load_offline_snapshot  # noqa: E402
from research_desk.pipeline import ResearchDesk  # noqa: E402


@pytest.fixture(scope="session")
def snapshot():
    return load_offline_snapshot(list(UNIVERSE))


@pytest.fixture(scope="session")
def desk():
    return ResearchDesk()


@pytest.fixture(scope="session")
def baseline(desk, snapshot):
    return desk.run(snapshot)
