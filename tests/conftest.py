import os

import pytest

from data.seed import main as seed_db
from shopdesk.db import get_connection

# Settings that change how the agent behaves. Anything starting with LLM_ is cleared too (see below).
OTHER_SETTINGS = ["CONTEXT_KEEP_TURNS", "CONTEXT_COMPACT_TOKENS", "MAX_TOOL_RESULT_CHARS", "EMBEDDING_BACKEND"]


@pytest.fixture
def conn(tmp_path):
    """A fresh, fully seeded database for every test, in a temporary folder."""
    db_path = tmp_path / "test.db"
    seed_db(db_path, verbose=False)
    connection = get_connection(db_path)
    yield connection
    connection.close()


@pytest.fixture(autouse=True)
def keyword_search_for_tests(monkeypatch):
    """
    Tests must not depend on the developer's .env or on downloaded models, so every test starts with the
    plain keyword search, whatever POLICY_SEARCH says on this machine. (Tests of other searches pass their
    own index or setting explicitly.)
    """
    from shopdesk.tools import policy
    monkeypatch.setenv("POLICY_SEARCH", "bm25")
    policy._default_index.cache_clear()
    yield
    policy._default_index.cache_clear()


@pytest.fixture(autouse=True)
def no_llm_settings_leak(monkeypatch):
    """Tests must give the same answer on every machine, whatever your .env and shell say."""
    for name in [n for n in os.environ if n.startswith("LLM_")] + OTHER_SETTINGS:
        monkeypatch.delenv(name, raising=False)


def pytest_collection_modifyitems(items):
    """
    Refuse test names that are absurdly long. pytest stores the current test's name in an environment variable,
    and Windows cannot store one longer than 32,767 characters. (A test that was given a 300,000-character string
    as a parameter once broke every Windows run.) Give such cases a short id: pytest.param(..., id="short-name").
    """
    too_long = [item.nodeid[:90] + "..." for item in items if len(item.nodeid) > 500]
    if too_long:
        raise pytest.UsageError("These tests have names longer than 500 characters. Give them short ids:\n  "
                                + "\n  ".join(too_long))