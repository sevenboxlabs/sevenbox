"""
Child process for test_langgraph_adapter_durable.py: a LangGraph refund graph
with a persistent checkpointer (langgraph-checkpoint-sqlite), so a run killed
in the middle of a node can be resumed by a later process.

    python langgraph_durable_crash.py <step> <durable 0|1> <workdir>

step is one of
  start         run the graph from the start; the refund node pays and the
                process dies (os._exit) before the node returns
  resume        resume the thread with invoke(None, config)
  recover       reconcile attempted operations against the payments ledger

The payments ledger is its own SQLite file, committed before the crash, so
it stands in for the payment provider: it remembers what was paid no matter
what happens to this process.
"""
import json
import os
import sqlite3
import sys
from datetime import timedelta
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from warrant_core import OperationAttemptedError, ReversibilityClass, SqliteWarrantStore
from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run
from sevenbox_sdk import Found, NotFound, current_operation_id
from sevenbox_sdk.durable import Reconciler

step, durable, workdir = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
LEDGER = os.path.join(workdir, "payments.db")
CHECKPOINTS = os.path.join(workdir, "checkpoints.db")
SEVENBOX = os.path.join(workdir, "sevenbox.db")
CONFIG = {"configurable": {"thread_id": "RR-101"}}


def ledger():
    conn = sqlite3.connect(LEDGER)
    conn.execute("CREATE TABLE IF NOT EXISTS paid (key TEXT, order_id TEXT, amount INTEGER)")
    return conn


class State(TypedDict, total=False):
    refund_request_id: str
    order_id: str
    amount: int
    refund: dict
    notified: bool


def refund(state):
    key = current_operation_id() if durable else None
    with ledger() as conn:
        conn.execute("INSERT INTO paid VALUES (?, ?, ?)", (key, state["order_id"], state["amount"]))
    conn.close()
    if step == "start":
        os._exit(17)   # dies after paying, before the node returns
    return {"refund": {"refunded": state["order_id"], "amount": state["amount"]}}


def notify(state):
    return {"notified": True}


extra = {"durable": True, "identity": ["refund_request_id", "order_id", "amount"]} if durable else {}
g = StateGraph(State)
g.add_node("refund", sevenbox_node(
    refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE, **extra))
g.add_node("notify", sevenbox_node(notify))
g.add_edge(START, "refund")
g.add_edge("refund", "notify")
g.add_edge("notify", END)


def check(operation_id, request):
    conn = ledger()
    row = conn.execute("SELECT order_id, amount FROM paid WHERE key = ?", (operation_id,)).fetchone()
    conn.close()
    return Found({"refund": {"refunded": row[0], "amount": row[1]}}) if row else NotFound()


with SqliteSaver.from_conn_string(CHECKPOINTS) as checkpointer, \
        SqliteWarrantStore(SEVENBOX) as store, sevenbox_run(store=store) as krun:
    app = g.compile(checkpointer=checkpointer)
    if step == "start":
        app.invoke({"refund_request_id": "RR-101", "order_id": "4471", "amount": 50}, CONFIG)
    elif step == "resume":
        try:
            final = app.invoke(None, CONFIG)
        except OperationAttemptedError:
            print(json.dumps({"refused": True}))
        else:
            print(json.dumps({"final": final}))
    elif step == "recover":
        statuses = krun.session.recover(
            {"refund": Reconciler("refund", check, timedelta(hours=24), False)})
        print(json.dumps({"states": [s.state.value for s in statuses]}))
