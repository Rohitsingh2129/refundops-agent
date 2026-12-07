import pytest

from app.seed import fresh_db


@pytest.fixture
def conn():
    c = fresh_db(":memory:")
    yield c
    c.close()
