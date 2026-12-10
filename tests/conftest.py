"""Fixtures for several test folders: a news store, empty or with four stories."""

from datetime import timedelta

import pytest

from sluice.news.store import NewsStore
from tests.agents.fakes import CLOSE, article


@pytest.fixture
def store(tmp_path):
    with NewsStore(tmp_path / "news.db") as store:
        yield store


@pytest.fixture
def stocked(store):
    """Two stories before the close, one at the close, one after."""
    store.add(
        [
            article(1, CLOSE - timedelta(days=2)),
            article(2, CLOSE - timedelta(seconds=1)),
            article(3, CLOSE),
            article(4, CLOSE + timedelta(hours=1)),
        ]
    )
    return store
