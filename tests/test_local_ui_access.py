"""`sevenbox ops` listens on 127.0.0.1, which keeps other machines out but
not the web pages open in this machine's browser. These tests send the
requests such a page can cause, and check that opening a file never adds
Sevenbox tables to another program's database.
"""
import http.client
import json
import sqlite3
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import quote

import pytest

from sevenbox_demo.server import DemoHandler
from warrant_core import SqliteWarrantStore, create_warrant
from warrant_core import EpistemicClass, ReversibilityClass, SourceKind


@pytest.fixture()
def ui():
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(path, *headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        connection.putrequest("GET", path, skip_host=True)
        for name, value in headers:
            connection.putheader(name, value.replace("PORT", str(server.server_port)))
        connection.endheaders()
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    yield request
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.fixture()
def store_path(tmp_path):
    path = tmp_path / "sevenbox.db"
    with SqliteWarrantStore(str(path)) as store:
        store.add(create_warrant(content={"secret": "4471"}, source_kind=SourceKind.AXIOM,
                                 epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE))
    return path


LOCAL = ("Host", "127.0.0.1:PORT")


@pytest.mark.parametrize("host", ["127.0.0.1:PORT", "localhost:PORT", "LOCALHOST:PORT", "localhost", "[::1]:PORT", "[::1]"])
def test_local_names_can_read_a_store(ui, store_path, host):
    status, body = ui(f"/api/load?path={quote(str(store_path))}", ("Host", host))
    assert status == 200
    assert json.loads(body)["warrant_count"] == 1


@pytest.mark.parametrize("hosts", [
    ["attacker.example"],
    ["attacker.example:PORT"],
    ["127.0.0.1.attacker.example:PORT"],
    ["localhost.attacker.example"],
    ["attacker.example", "127.0.0.1:PORT"],
    ["127.0.0.1:PORT", "attacker.example"],
    [""],
    [],
])
def test_a_page_that_points_its_domain_here_gets_nothing(ui, store_path, hosts):
    headers = [("Host", host) for host in hosts]
    for path in (f"/api/load?path={quote(str(store_path))}", "/api/run", "/api/scenarios", "/", "/static/app.js"):
        status, body = ui(path, *headers)
        assert status == 403, path
        assert b"4471" not in body


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_another_page_cannot_make_the_server_open_a_file(ui, store_path, site, monkeypatch):
    opened = []
    monkeypatch.setattr(DemoHandler, "_validate_sqlite_path", staticmethod(lambda path: opened.append(path) or "seen"))
    status, _ = ui(f"/api/load?path={quote(str(store_path))}", LOCAL, ("Sec-Fetch-Site", site))
    assert (status, opened) == (403, [])


def test_the_page_itself_and_a_typed_address_still_work(ui, store_path):
    for site in ("same-origin", "none"):
        assert ui(f"/api/load?path={quote(str(store_path))}", LOCAL, ("Sec-Fetch-Site", site))[0] == 200
    # Following a link to the Operations Center from somewhere else is fine.
    assert ui("/", LOCAL, ("Sec-Fetch-Site", "cross-site"))[0] == 200


def test_another_programs_database_is_left_as_it_was(ui, tmp_path):
    path = tmp_path / "customers.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE customers (id)")
    db.commit()
    db.close()
    before = path.read_bytes()

    for route in ("/api/load?", "/api/load/explain?warrant_id=x&"):
        status, body = ui(f"{route}path={quote(str(path))}", LOCAL)
        assert status == 400
        assert "Not a Sevenbox store" in json.loads(body)["error"]
    assert path.read_bytes() == before


def test_a_file_that_is_not_a_database_gets_a_clear_error(ui, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a database, just some notes " * 50)
    status, body = ui(f"/api/load?path={quote(str(path))}", LOCAL)
    assert status == 400
    assert "as a SQLite file" in json.loads(body)["error"]
