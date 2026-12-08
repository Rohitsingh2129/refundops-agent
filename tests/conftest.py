import os

# before anything imports the app, so a key in .env never sends test runs to langsmith
os.environ["LANGSMITH_TRACING"] = "false"

import pytest

from app.seed import fresh_db


@pytest.fixture
def conn():
    c = fresh_db(":memory:")
    yield c
    c.close()
