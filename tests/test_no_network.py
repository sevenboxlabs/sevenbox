"""The README says Sevenbox sends nothing over the network. This runs the
SDK, a durable operation, a SQLite store and every page of the Operations
Center in a new process that refuses to look up or reach another machine.

PostgresWarrantStore is not here. It connects to the database it is given,
through a C library this can't see.
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = r'''
import sys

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
        raise OSError("not allowed here")

sys.addaudithook(audit)

import json, os, tempfile, threading, urllib.request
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


def _run(*args):
    path = os.pathsep.join([REPO] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=path, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "-c", SCRIPT, *args], capture_output=True, encoding="utf-8",
                          errors="replace", env=env, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout.strip()


def test_sevenbox_sends_nothing_over_the_network():
    # First, that the check sees a request when there is one.
    assert "sevenbox.invalid" in _run("control")
    assert _run() == "7 scenarios []"
