"""
Session-wide test isolation for warrant_core's first-import terms gate
(warrant_core/_terms_gate.py). This must run at module level, not inside a
fixture: the very first `import warrant_core` anywhere under tests/ happens
during pytest's *collection* of that test module's top-level `from
warrant_core import ...` statement -- before any fixture has a chance to
run. conftest.py is loaded before collection starts, which is the only
point early enough.

Without this, the whole suite would either hang waiting for input() (if a
real TTY is attached) or fail every single test that imports warrant_core
(if not) the first time pytest runs in a fresh environment with no
~/.sevenbox/accepted_terms marker yet -- and even when a marker already
exists, running the suite would be writing into the real developer's home
directory as a side effect of running tests, which
tests/test_paper_version_sync.py-style discipline treats as exactly the
kind of thing a test must not do.
"""
import os
import tempfile

_TEST_SEVENBOX_CONFIG_DIR = tempfile.mkdtemp(prefix="sevenbox-test-config-")
os.environ["SEVENBOX_CONFIG_DIR"] = _TEST_SEVENBOX_CONFIG_DIR
os.environ["SEVENBOX_ACCEPT_TERMS"] = "1"

# --- PostgreSQL, for PostgresWarrantStore -----------------------------------
# A real server, never a mock: the one at SEVENBOX_TEST_POSTGRES_URL if that's
# set, otherwise one started with pgserver (pip install pgserver, which ships
# PostgreSQL binaries) in a temporary directory for the session. With neither,
# the tests that need it are skipped. Each test gets a schema of its own,
# dropped afterwards.

import uuid

import pytest


@pytest.fixture(scope="session")
def postgres_url(tmp_path_factory):
    pytest.importorskip("psycopg")
    url = os.environ.get("SEVENBOX_TEST_POSTGRES_URL")
    if url:
        return url
    try:
        import pgserver
    except ImportError:
        pytest.skip("No PostgreSQL: set SEVENBOX_TEST_POSTGRES_URL or pip install pgserver")
    server = pgserver.get_server(str(tmp_path_factory.mktemp("pgdata")), cleanup_mode="stop")
    return server.get_uri()


@pytest.fixture
def pg_conninfo(postgres_url):
    import psycopg
    from psycopg.conninfo import make_conninfo

    schema = f"sevenbox_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(postgres_url, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    yield make_conninfo(postgres_url, options=f"-csearch_path={schema}")
    with psycopg.connect(postgres_url, autocommit=True) as admin:
        admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
