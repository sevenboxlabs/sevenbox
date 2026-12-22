"""The README says Sevenbox sends nothing over the network. This runs the
SDK, a durable operation, a SQLite store and every page of the Operations
Center in a new process that refuses to look up or reach another machine.

PostgresWarrantStore is not here. It connects to the database it is given,
through a C library this can't see.

The README also says the examples stay offline, including the ones with a
framework that sends data on its own. Each example runs here the same way.
"""
import glob
import importlib.util
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Writes each refused request to stderr when it happens, because frameworks
# also send at exit, after anything a script could print at its end.
AUDIT = r'''
import os, sys

LOOKUPS = ("socket.getaddrinfo", "socket.gethostbyname")
outside = []

def audit(event, args):
    if event in LOOKUPS:
        host = args[0]
    elif event in ("socket.connect", "socket.sendto"):
        host = args[1][0] if isinstance(args[1], tuple) else args[1]
    else:
        return
    host = host.decode() if isinstance(host, bytes) else str(host)
    if host not in ("localhost", "::1") and not host.startswith("127."):
        outside.append((event, host))
        os.write(2, f"\nREFUSED {host}\n".encode())
        raise OSError("not allowed here")

sys.addaudithook(audit)
'''

SCRIPT = AUDIT + r'''
import json, tempfile, threading, urllib.request
from http.server import ThreadingHTTPServer

if sys.argv[1:] == ["control"]:
    try:
        urllib.request.urlopen("https://sevenbox.invalid", timeout=5)
    except OSError:
        pass
    print(outside)
    sys.exit()

from sevenbox_demo.server import DemoHandler
from sevenbox_sdk import SevenboxSession, irreversible, oracle, tool
from warrant_core import SqliteWarrantStore

@oracle
def decide(ticket):
    return {"order_id": ticket["order_id"], "amount": 50}

@irreversible
@tool(durable=True, identity=["order_id", "amount"])
def refund(order_id, amount):
    return {"refunded": amount}

path = os.path.join(tempfile.mkdtemp(), "sevenbox.db")
with SqliteWarrantStore(path) as store, SevenboxSession(store=store) as session:
    plan = decide(session.axiom({"order_id": "4471"}))
    refund(plan["order_id"], plan["amount"])
    session.recover()
    session.obligations()

server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()

def get(page):
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{page}", timeout=60) as r:
        return r.read()

names = json.loads(get("/api/scenarios"))["scenarios"]
for name in names:
    name = name["name"] if isinstance(name, dict) else name
    get(f"/api/run?scenario={name}")
    get(f"/api/replay?scenario={name}")
get(f"/api/load?path={urllib.request.quote(path)}")
for page in ("/", "/static/app.js", "/static/style.css"):
    assert b"//fonts." not in get(page) and b"cdn." not in get(page), page
server.shutdown()
print(len(names), "scenarios", outside)
'''


EXAMPLE = AUDIT + r'''
import runpy
runpy.run_path(sys.argv[1], run_name="__main__")
'''


def _start(script, *args, **variables):
    path = os.pathsep.join([REPO] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=path, PYTHONIOENCODING="utf-8")
    env.update(variables)
    proc = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, encoding="utf-8",
                          errors="replace", env=env, timeout=300, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def _run(*args):
    return _start(SCRIPT, *args).stdout.strip()


def test_sevenbox_sends_nothing_over_the_network():
    # First, that the check sees a request when there is one.
    assert "sevenbox.invalid" in _run("control")
    assert _run() == "7 scenarios []"


FRAMEWORKS = ("agents", "crewai", "langgraph", "pydantic_ai")


def _installed(name):
    # find_spec raises, instead of returning None, when a parent is missing.
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(REPO, "examples", "*.py"))), ids=os.path.basename)
def test_the_examples_stay_offline(path, tmp_path, monkeypatch):
    with open(path, encoding="utf-8") as f:
        source = f.read()
    for name in FRAMEWORKS:
        if re.search(rf"^(from|import) {name}\b", source, re.M) and not _installed(name):
            pytest.skip(f"needs {name}")
    if "langgraph.checkpoint.sqlite" in source and not _installed("langgraph.checkpoint.sqlite"):
        pytest.skip("needs langgraph-checkpoint-sqlite")
    # Off even if this machine has it off already.
    for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "OTEL_SDK_DISABLED",
                 "OPENAI_AGENTS_DISABLE_TRACING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    # OpenAI's SDK only sends traces when there is a key.
    proc = _start(EXAMPLE, path, OPENAI_API_KEY="not-a-real-key")
    assert "REFUSED" not in proc.stderr
