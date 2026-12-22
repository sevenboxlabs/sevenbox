"""A LangGraph refund node that pays once, even when the process dies right
after paying.

    python examples/durable_payment_langgraph.py

Needs the langgraph extra and langgraph-checkpoint-sqlite. The install
commands are in examples/README.md.

LangGraph saves a checkpoint after each node, not inside one. If the process
dies after the node's payment went out and before the node returned, resuming
the thread runs the node again and the payment goes out a second time.

This script shows that, then fixes it. It runs the same one-node refund graph
twice, once as an ordinary node and once with `durable=True`. Each time a
child process pays and is killed before the node returns, and a new process
resumes the thread from LangGraph's SQLite checkpointer. The payments client
is a fake that writes every payment to a JSON file, so the script can count
them at the end:

    ordinary node:        2 payments for RR-101
    durable=True node:    1 payment for RR-101

The fake client does not deduplicate, like a provider called without an
idempotency key. With `durable=True` the node gets one anyway,
`current_operation_id()`, which stays the same across the crash, and the
reconciler uses it to ask the provider whether the payment went through.
Everything runs locally, with no network and no API keys.
"""
import json
import os
import subprocess
import sys
import tempfile
from datetime import timedelta
from typing import TypedDict


class FakePayments:
    """Stands in for a payment provider. Every refund is appended to a JSON
    file, so a payment made by a process that was killed is still counted."""

    def __init__(self, path):
        self.path = path

    def _all(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def refund(self, order_id, amount, idempotency_key=None):
        payments = self._all() + [{"order_id": order_id, "amount": amount,
                                   "idempotency_key": idempotency_key}]
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payments, f)
            f.flush()
            os.fsync(f.fileno())

    def find_by_idempotency_key(self, key):
        return [p for p in self._all() if p["idempotency_key"] == key]

    def count(self, order_id):
        return sum(1 for p in self._all() if p["order_id"] == order_id)


REQUEST = {"refund_request_id": "RR-101", "order_id": "4471", "amount": 50}
CONFIG = {"configurable": {"thread_id": "RR-101"}}


def child(mode, step, workdir):
    """One process. step is "crash" (pay, then die before the node returns)
    or "resume" (a new process picks the thread up from the checkpoint)."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, StateGraph
    from warrant_core import ReversibilityClass, SqliteWarrantStore
    from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run
    from sevenbox_sdk import Found, NotFound, current_operation_id, reconciler

    payments = FakePayments(os.path.join(workdir, "payments.json"))

    class Refund(TypedDict, total=False):
        refund_request_id: str
        order_id: str
        amount: int
        refunded: bool

    def refund(state):
        key = current_operation_id() if mode == "durable" else None
        payments.refund(state["order_id"], state["amount"], idempotency_key=key)
        if step == "crash":
            print(f"  [{mode}] paid, and the process dies before the node returns")
            sys.stdout.flush()
            os._exit(1)
        return {"refunded": True}

    if mode == "durable":
        node = sevenbox_node(refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE,
                             durable=True, identity=["refund_request_id", "order_id", "amount"])

        @reconciler(node, idempotency_window=timedelta(hours=24))
        def check_refund(operation_id, request):
            found = payments.find_by_idempotency_key(operation_id)
            return Found({"refunded": True}) if found else NotFound()
    else:
        node = sevenbox_node(refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE)

    g = StateGraph(Refund)
    g.add_node("refund", node)
    g.add_edge(START, "refund")
    g.add_edge("refund", END)

    with SqliteSaver.from_conn_string(os.path.join(workdir, "checkpoints.db")) as checkpointer, \
            SqliteWarrantStore(os.path.join(workdir, "sevenbox.db")) as store, \
            sevenbox_run(store=store) as krun:
        app = g.compile(checkpointer=checkpointer)
        if step == "crash":
            app.invoke(dict(REQUEST), CONFIG)
        else:
            if mode == "durable":
                krun.session.recover()   # asks check_refund whether RR-101 was paid
            result = app.invoke(None, CONFIG)
            print(f"  [{mode}] resumed in a new process, refunded={result.get('refunded')}")


def main():
    # The engine's evaluation terms are shown the first time it is imported.
    # Importing it here, in the parent, shows them in this terminal before
    # any child process starts.
    import warrant_core  # noqa: F401

    counts = {}
    for mode in ("ordinary", "durable"):
        workdir = tempfile.mkdtemp(prefix=f"sevenbox-{mode}-")
        for step in ("crash", "resume"):
            done = subprocess.run([sys.executable, os.path.abspath(__file__), "child", mode, step, workdir])
            expected = 1 if step == "crash" else 0
            if done.returncode != expected:
                sys.exit(f"[{mode}] the {step} process exited with {done.returncode}, expected {expected}")
        counts[mode] = FakePayments(os.path.join(workdir, "payments.json")).count("4471")

    print()
    for mode, label in (("ordinary", "ordinary node"), ("durable", "durable=True node")):
        n = counts[mode]
        print(f"{label + ':':<22}{n} payment{'s' if n != 1 else ''} for RR-101")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
