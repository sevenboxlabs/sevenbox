"""
The shared half of the durable-crash children run by
tests/test_durable_in_agent_tools.py. Each child (durable_crash_<framework>.py)
builds that framework's agent with one tool, refund_customer, driven by a
scripted, network-free model that asks for one refund and then answers.
The tool calls refund() here, and the child hands its run function to main().

    python durable_crash_<framework>.py <run|recover> <durable 0|1> <crash 0|1> <sync|async> <workdir>

refund() pays through a durable sevenbox_sdk call (a plain function with
durable=0). With crash=1 the process dies (os._exit(17)) right after the
payment is in the ledger and before the tool returns. The ledger is its own
SQLite file, committed before the crash, standing in for the payment
provider.

The child prints one JSON line.
  run      {"tool_calls": [...], "run": "completed" | "raised"}
           tool_calls holds what each call of the tool returned or raised,
           and in which thread. "raised" means the framework let the tool's
           exception end the run; "error" then has the exception chain.
  recover  {"states": [...]}
"""
import json
import os
import sqlite3
import sys
import threading
from datetime import timedelta

from warrant_core import SqliteWarrantStore
from sevenbox_sdk import (
    Found, NotFound, SevenboxSession, current_operation_id, irreversible, reconciler, tool,
)

STEP, DURABLE, CRASH, STYLE, WORK = (
    sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1", sys.argv[4], sys.argv[5])
LEDGER = os.path.join(WORK, "payments.db")
MESSAGE = "Please refund RR-101, $50"
MAIN_THREAD = threading.get_ident()
# What the scripted model asks for in its first turn. "parallel" asks for two
# refunds in the same turn, so the framework runs them as one batch (on
# worker threads, in the frameworks that have them), and its tool is sync.
REFUNDS = [("RR-101", 50), ("RR-102", 50)] if STYLE == "parallel" else [("RR-101", 50)]


def ledger():
    conn = sqlite3.connect(LEDGER)
    conn.execute("CREATE TABLE IF NOT EXISTS paid (key TEXT, refund_request_id TEXT, amount INTEGER)")
    return conn


def send_payment(key, refund_request_id, amount):
    with ledger() as conn:
        conn.execute("INSERT INTO paid VALUES (?, ?, ?)", (key, refund_request_id, amount))
    conn.close()
    if CRASH:
        os._exit(17)
    return {"refunded": refund_request_id, "amount": amount}


if DURABLE:
    @irreversible
    @tool(durable=True, identity=["refund_request_id", "amount"])
    def issue_refund(request, refund_request_id, amount):
        return send_payment(current_operation_id(), refund_request_id, amount)

    @reconciler(issue_refund, idempotency_window=timedelta(hours=24))
    def check_refund(operation_id, request):
        conn = ledger()
        row = conn.execute("SELECT refund_request_id, amount FROM paid WHERE key = ?",
                           (operation_id,)).fetchone()
        conn.close()
        return Found({"refunded": row[0], "amount": row[1]}) if row else NotFound()
else:
    def issue_refund(request, refund_request_id, amount):
        return send_payment(None, refund_request_id, amount)


# The recorded decision the durable call descends from: the customer's
# message, recorded before the run.
_request = None
_calls = []


def refund(refund_request_id, amount):
    """The body of every framework's refund_customer tool."""
    call = {"worker_thread": threading.get_ident() != MAIN_THREAD}
    _calls.append(call)
    try:
        result = issue_refund(_request, refund_request_id, int(amount))
    except Exception as exc:
        call["error"] = f"{type(exc).__name__}: {exc}"
        raise
    call["result"] = getattr(result, "value", result)
    return json.dumps(call["result"])


def _chain(exc):
    seen, parts = set(), []
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__ or getattr(exc, "original_exception", None)
    return " <- ".join(parts)


def main(run_agent):
    global _request
    with SqliteWarrantStore(os.path.join(WORK, "sevenbox.db")) as store, \
            SevenboxSession(store=store) as session:
        if STEP == "run":
            _request = session.axiom({"customer_message": MESSAGE})
            report = {"tool_calls": _calls}
            try:
                run_agent()
                report["run"] = "completed"
            except Exception as exc:
                report["run"], report["error"] = "raised", _chain(exc)
            print(json.dumps(report))
        else:
            statuses = session.recover()   # asks check_refund whether RR-101 was paid
            print(json.dumps({"states": [s.state.value for s in statuses]}))
