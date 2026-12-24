"""Two workers resume the same LangGraph refund at the same moment.

    python examples/durable_payment_two_workers.py

Needs the langgraph extra and langgraph-checkpoint-sqlite. The install
commands are in examples/README.md.

A process picks up refund RR-101 and dies before paying. Two workers then
resume the same thread from the same checkpoint. Both ask the provider
whether RR-101 was paid, and both hear "not found" before either one sends
it. The script holds them there until both have asked, so it isn't left to
luck, and then counts the payments:

    ordinary node:        2 payments for RR-101
    durable=True node:    1 payment for RR-101

What stops the second payment is a claim. Right before the call, a worker
writes a record that it is making this attempt, and the store accepts only
one per attempt. The other worker gets OperationAttemptedError and never
calls the provider.

Both workers here run on one machine and share a SQLite file, which needs
warrant-core 0.2.6 or later. Workers on several machines, or in containers,
share PostgresWarrantStore instead. To run this script on it (the driver is
in the postgres extra):

    python examples/durable_payment_two_workers.py --postgres postgresql://user:password@host/db

The fake provider ignores idempotency keys on purpose, so the claim is the
only thing being tested. Send current_operation_id() to a real one anyway.
The claim covers workers that share this record, and the key covers
everything else, for as long as the provider remembers it.

One case neither of these two lines shows. If a worker runs recover() while
another worker's call is still in flight, the provider says "not found" and
the refund can go out again. With several workers, pass older_than to
recover(), longer than your slowest call. This script doesn't, because it
wants the retry right away.
"""
import os
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import timedelta
from typing import TypedDict

REQUEST = {"refund_request_id": "RR-101", "order_id": "4471", "amount": 50}
WORKERS = ("worker-1", "worker-2")


class FakePayments:
    """Stands in for a payment provider. Each payment is a file of its own,
    so two processes paying at the same moment are both counted."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def refund(self, order_id, amount, idempotency_key=None):
        name = f"{order_id}_{idempotency_key}_{uuid.uuid4().hex}"
        open(os.path.join(self.folder, name), "w").close()
        time.sleep(1)   # the answer takes a moment, as a real provider's does

    def find_by_idempotency_key(self, key):
        return [p for p in os.listdir(self.folder) if p.split("_")[1] == key]

    def count(self, order_id):
        return sum(1 for p in os.listdir(self.folder) if p.startswith(f"{order_id}_"))


def wait_for_both(workdir, point, me):
    """Return once both workers have reached `point`."""
    open(os.path.join(workdir, f"{point}.{me}"), "w").close()
    deadline = time.monotonic() + 60
    while not all(os.path.exists(os.path.join(workdir, f"{point}.{w}")) for w in WORKERS):
        if time.monotonic() > deadline:
            sys.exit(f"{me} waited 60 s for the other worker at {point!r}")
        time.sleep(0.002)


def child(mode, who, workdir, database, thread_id):
    """One process. `who` is "first", which dies before paying, or one of the
    two workers that resume the thread."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, StateGraph
    from warrant_core import OperationAttemptedError, ReversibilityClass, SqliteWarrantStore
    from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run
    from sevenbox_sdk import (
        Found,
        NotFound,
        PostgresWarrantStore,
        current_operation_id,
        reconciler,
    )

    payments = FakePayments(os.path.join(workdir, "payments"))
    config = {"configurable": {"thread_id": thread_id}}

    class Refund(TypedDict, total=False):
        refund_request_id: str
        order_id: str
        amount: int
        refunded: bool

    def refund(state):
        if who == "first":
            print(f"  [{mode}] the first process dies before paying")
            sys.stdout.flush()
            os._exit(1)
        print(f"  [{mode}] {who} calls the provider")
        sys.stdout.flush()
        key = current_operation_id() if mode == "durable" else None
        payments.refund(state["order_id"], state["amount"], idempotency_key=key)
        return {"refunded": True}

    if mode == "durable":
        node = sevenbox_node(refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE,
                             durable=True, identity=["refund_request_id", "order_id", "amount"])

        @reconciler(node, idempotency_window=timedelta(hours=24))
        def check_refund(operation_id, request):
            found = payments.find_by_idempotency_key(operation_id)
            # Neither worker gets its answer until both have asked.
            wait_for_both(workdir, "asked", who)
            return Found({"refunded": True}) if found else NotFound()
    else:
        node = sevenbox_node(refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE)

    g = StateGraph(Refund)
    g.add_node("refund", node)
    g.add_edge(START, "refund")
    g.add_edge("refund", END)

    def open_store():
        if database:
            return PostgresWarrantStore(database)
        return SqliteWarrantStore(os.path.join(workdir, "sevenbox.db"))

    with SqliteSaver.from_conn_string(os.path.join(workdir, "checkpoints.db")) as checkpointer, \
            open_store() as store, sevenbox_run(store=store) as krun:
        app = g.compile(checkpointer=checkpointer)
        if who == "first":
            app.invoke({**REQUEST, "refund_request_id": thread_id}, config)
            return
        wait_for_both(workdir, "ready", who)
        if mode == "durable":
            krun.session.recover()   # asks check_refund whether RR-101 was paid
        try:
            app.invoke(None, config)
        except OperationAttemptedError:
            print(f"  [{mode}] {who} is refused before calling the provider")


def main(database):
    # The engine's evaluation terms are shown the first time it is imported.
    # Importing it here, in the parent, shows them in this terminal before
    # any child process starts.
    import warrant_core  # noqa: F401

    counts = {}
    for mode in ("ordinary", "durable"):
        workdir = tempfile.mkdtemp(prefix=f"sevenbox-two-workers-{mode}-")
        # A shared database remembers earlier runs of this script, where
        # RR-101 was already paid, so each run there is a refund of its own.
        thread_id = f"RR-101-{uuid.uuid4().hex[:8]}" if database else "RR-101"

        def start(who):
            return subprocess.Popen([sys.executable, os.path.abspath(__file__), "child",
                                     mode, who, workdir, database, thread_id])

        if start("first").wait() != 1:
            sys.exit(f"[{mode}] the first process should have died before paying")
        workers = [start(who) for who in WORKERS]
        if any([w.wait() for w in workers]):
            sys.exit(f"[{mode}] a worker failed")
        counts[mode] = FakePayments(os.path.join(workdir, "payments")).count("4471")

    print()
    for mode, label in (("ordinary", "ordinary node"), ("durable", "durable=True node")):
        n = counts[mode]
        print(f"{label + ':':<22}{n} payment{'s' if n != 1 else ''} for RR-101")


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "child":
        child(*sys.argv[2:])
    else:
        main(sys.argv[2] if sys.argv[1:2] == ["--postgres"] and len(sys.argv) == 3 else "")
