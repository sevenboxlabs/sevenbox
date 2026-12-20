"""
Durable LangGraph nodes (sevenbox_node(..., durable=True, identity=...)),
against the real installed langgraph with its own checkpointer. Each "run" is
a fresh sevenbox_run() on a freshly opened SqliteWarrantStore, the way a
restarted process would see it; the thread is resumed with LangGraph's own
invoke(None, config).

The failure is an exception raised inside the node after the external call,
so the node never returns and LangGraph saves no checkpoint for it, which is
what a process dying there leaves behind too. The last two tests kill a
real process right after the payment (os._exit) and resume the thread from
LangGraph's SQLite checkpointer in a new process.
"""
import json
import os
import sqlite3
import subprocess
import sys
from datetime import timedelta
from typing import TypedDict

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from warrant_core import (
    DurableOperationError,
    EffectRecord,
    EpistemicClass,
    OperationAttemptedError,
    OperationState,
    ReversibilityClass,
    SourceKind,
    SqliteWarrantStore,
    TransitiveCompensationObligation,
    UnknownOutcomeObligation,
    find_operations,
    supersede,
)
from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run
from sevenbox_sdk import Found, NotFound, current_operation_id, reconciler
from sevenbox_sdk import durable as sdk_durable
from sevenbox_sdk.durable import Reconciler


@pytest.fixture(autouse=True)
def isolated_reconcilers():
    saved = dict(sdk_durable._RECONCILERS)
    yield
    sdk_durable._RECONCILERS.clear()
    sdk_durable._RECONCILERS.update(saved)


class RefundState(TypedDict, total=False):
    refund_request_id: str
    order_id: str
    amount: int
    approved: bool
    refund: dict
    notified: bool


REQUEST = {"refund_request_id": "RR-101", "order_id": "4471", "amount": 50}
IDENTITY = ["refund_request_id", "order_id", "amount"]


class Payments:
    """Stands in for the payment provider: what was sent, and a switch to make
    the node fail before or after sending."""

    def __init__(self):
        self.sent = []
        self.fail_before = False
        self.fail_after = False

    def find(self, key):
        return next((p for p in self.sent if p["key"] == key), None)


def build_graph(payments, *, durable=True, identity=IDENTITY, checkpointer=None):
    def approve(state):
        return {"approved": True}

    def refund(state):
        if payments.fail_before:
            raise ConnectionError("timed out before the request was sent")
        key = current_operation_id() if durable else None
        payments.sent.append({"order_id": state["order_id"], "amount": state["amount"], "key": key})
        if payments.fail_after:
            raise ConnectionError("process died before the result was saved")
        return {"refund": {"refunded": state["order_id"], "amount": state["amount"]}}

    def notify(state):
        return {"notified": True}

    extra = {"durable": True, "identity": identity} if durable else {}
    refund_node = sevenbox_node(
        refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE, **extra
    )
    g = StateGraph(RefundState)
    g.add_node("approve", sevenbox_node(approve, source_kind=SourceKind.DERIVED))
    g.add_node("refund", refund_node)
    g.add_node("notify", sevenbox_node(notify, source_kind=SourceKind.DERIVED))
    g.add_edge(START, "approve")
    g.add_edge("approve", "refund")
    g.add_edge("refund", "notify")
    g.add_edge("notify", END)
    return g.compile(checkpointer=checkpointer), refund_node


def thread(name="t1"):
    return {"configurable": {"thread_id": name}}


def run(db, app, state, config=None):
    """One run, as a restarted process would do it: open the store, invoke."""
    with SqliteWarrantStore(db) as store, sevenbox_run(store=store):
        return app.invoke(state, config)


def recover(db, reconcilers=None):
    with SqliteWarrantStore(db) as store, sevenbox_run(store=store) as krun:
        return krun.session.recover(reconcilers)


def states(db):
    with SqliteWarrantStore(db) as store:
        return [(o.operation, o.state) for o in find_operations(store)]


def reconciler_from(payments, *, window=timedelta(hours=24)):
    def check(operation_id, request):
        sent = payments.find(operation_id)
        if sent is None:
            return NotFound()
        return Found({"refund": {"refunded": sent["order_id"], "amount": sent["amount"]}})
    return {"refund": Reconciler("refund", check, window, False)}


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "sevenbox.db")


def test_without_durable_resuming_after_a_crash_pays_twice(db):
    """The problem, reproduced: LangGraph has no checkpoint inside a node, so
    resuming runs the refund node again."""
    payments = Payments()
    app, _ = build_graph(payments, durable=False, checkpointer=InMemorySaver())
    payments.fail_after = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    payments.fail_after = False
    final = run(db, app, None, thread())
    assert final["notified"] is True
    assert len(payments.sent) == 2


def test_after_a_crash_the_node_is_refused_until_recover_then_answered_from_the_record(db):
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    payments.fail_after = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    payments.fail_after = False
    assert states(db) == [("refund", OperationState.ATTEMPTED)]

    with pytest.raises(OperationAttemptedError, match="Reconcile it before trying again"):
        run(db, app, None, thread())
    assert len(payments.sent) == 1

    (status,) = recover(db, reconciler_from(payments))
    assert status.state == OperationState.CONFIRMED

    final = run(db, app, None, thread())
    assert final["refund"] == {"refunded": "4471", "amount": 50}
    assert final["notified"] is True
    assert len(payments.sent) == 1


def test_a_crash_before_the_call_is_retried_after_recover(db):
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    payments.fail_before = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    payments.fail_before = False
    assert payments.sent == []

    (status,) = recover(db, reconciler_from(payments))
    assert status.state == OperationState.CONFIRMED_ABSENT

    final = run(db, app, None, thread())
    assert final["notified"] is True
    assert len(payments.sent) == 1
    assert states(db) == [("refund", OperationState.CONFIRMED)]


def test_a_retry_sends_the_same_idempotency_key(db):
    """If the target says it has no record (inside its window) and the node
    runs again, the key it sends is the same, so a target that deduplicates
    by key still refunds once."""
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    payments.fail_after = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    payments.fail_after = False
    lost = {"refund": Reconciler("refund", lambda op, req: NotFound(), timedelta(hours=24), False)}
    recover(db, lost)
    run(db, app, None, thread())
    first, second = payments.sent
    assert first["key"] == second["key"]


def test_the_same_refund_in_a_new_thread_is_answered_from_the_record(db):
    """A duplicate trigger (a webhook delivered twice) starts a second thread
    for the same refund request. The node doesn't run again; the second thread
    gets the recorded result."""
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    first = run(db, app, REQUEST, thread("t1"))
    second = run(db, app, REQUEST, thread("t2"))
    assert len(payments.sent) == 1
    assert second["refund"] == first["refund"]
    assert second["notified"] is True


def notify_parents(db):
    with SqliteWarrantStore(db) as store:
        (outcome,) = [o.outcome.id for o in find_operations(store)]
        notified = [w for w in store.all() if w.content == {"notified": True}]
        return outcome, [tuple(w.parent_ids) for w in notified]


def test_the_next_node_descends_from_the_recorded_outcome_when_resumed(db):
    """When the durable node is answered from the record, the node after it
    still has the recorded outcome as its causal parent."""
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    payments.fail_after = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    payments.fail_after = False
    recover(db, reconciler_from(payments))
    run(db, app, None, thread())
    outcome, parents = notify_parents(db)
    assert parents == [(outcome,)]


def test_the_next_node_descends_from_the_recorded_outcome_in_a_new_thread(db):
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    run(db, app, REQUEST, thread("t1"))
    run(db, app, REQUEST, thread("t2"))
    outcome, parents = notify_parents(db)
    assert set(parents) == {(outcome,)}


def test_correcting_the_approval_of_an_attempted_refund_is_an_obligation(db):
    """If the approval a crashed refund depended on is corrected while the
    refund's outcome is unknown, the run's obligations say so, and recover()
    settles it."""
    payments = Payments()
    app, _ = build_graph(payments, checkpointer=InMemorySaver())
    payments.fail_after = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    with SqliteWarrantStore(db) as store, sevenbox_run(store=store) as krun:
        assert krun.session.obligations() == []
        (approval,) = [w for w in store.all() if w.content == {"approved": True}]
        supersede(
            store, target_id=approval.id, content={"approved": False},
            source_kind=SourceKind.HUMAN, epistemic=EpistemicClass.ASSUMED,
            reversibility=ReversibilityClass.PURE,
            effect_record=EffectRecord(request="re-review", response="denied", source_name="review"),
        )
        (obligation,) = krun.session.obligations()
        assert isinstance(obligation, UnknownOutcomeObligation)
        assert obligation.superseded_ancestor_id == approval.id
        krun.session.recover(reconciler_from(payments))
        # The refund happened, so what's owed now is an ordinary compensation.
        (owed,) = krun.session.obligations()
        assert isinstance(owed, TransitiveCompensationObligation)
        assert owed.irreversible.id == krun.session.operations()[0].outcome.id
        assert owed.superseded_ancestor_id == approval.id


def test_two_refund_requests_are_two_operations(db):
    payments = Payments()
    app, _ = build_graph(payments)
    run(db, app, REQUEST)
    run(db, app, {**REQUEST, "refund_request_id": "RR-102"})
    assert len(payments.sent) == 2
    assert [s for _, s in states(db)] == [OperationState.CONFIRMED] * 2


def test_a_reconciler_can_be_registered_on_the_node(db):
    payments = Payments()
    app, refund_node = build_graph(payments, checkpointer=InMemorySaver())

    @reconciler(refund_node, idempotency_window=timedelta(hours=24))
    def check_refund(operation_id, request):
        assert request["refund_request_id"] == "RR-101"   # the node's input state
        sent = payments.find(operation_id)
        return Found({"refund": {"refunded": sent["order_id"]}}) if sent else NotFound()

    payments.fail_after = True
    with pytest.raises(ConnectionError):
        run(db, app, REQUEST, thread())
    payments.fail_after = False
    (status,) = recover(db)
    assert status.state == OperationState.CONFIRMED
    assert run(db, app, None, thread())["refund"] == {"refunded": "4471"}


def test_identity_can_be_a_function_of_the_state(db):
    payments = Payments()
    app, _ = build_graph(payments, identity=lambda s: {"request": s["refund_request_id"]})
    run(db, app, REQUEST)
    run(db, app, {**REQUEST, "amount": 51})   # same request id: same operation
    assert len(payments.sent) == 1


def test_a_durable_node_in_a_parallel_branch(db):
    """LangGraph runs parallel branches on worker threads. With warrant-core
    0.2.0 a SqliteWarrantStore created on the main thread raised
    sqlite3.ProgrammingError there; 0.2.1 makes the store usable from them."""
    import operator
    import threading
    from typing import Annotated

    class State(TypedDict, total=False):
        refund_request_id: str
        order_id: str
        amount: int
        refund: dict
        log: Annotated[list, operator.add]

    payments = Payments()
    main = threading.get_ident()
    ran_on = []

    def refund(state):
        ran_on.append(threading.get_ident())
        payments.sent.append({"order_id": state["order_id"], "key": current_operation_id()})
        return {"refund": {"refunded": state["order_id"]}}

    def notify_crm(state):
        return {"log": ["crm notified"]}

    g = StateGraph(State)
    g.add_node("refund", sevenbox_node(
        refund, name="refund", reversibility=ReversibilityClass.IRREVERSIBLE,
        durable=True, identity=IDENTITY))
    g.add_node("notify_crm", sevenbox_node(notify_crm, source_kind=SourceKind.DERIVED))
    g.add_edge(START, "refund")
    g.add_edge(START, "notify_crm")
    g.add_edge("refund", END)
    g.add_edge("notify_crm", END)
    app = g.compile()

    first = run(db, app, REQUEST)
    second = run(db, app, REQUEST)   # a duplicate trigger, answered from the record
    assert first["refund"] == second["refund"] == {"refunded": "4471"}
    assert first["log"] == ["crm notified"]
    assert len(payments.sent) == 1
    assert ran_on and ran_on[0] != main   # it really ran on a worker thread
    assert states(db) == [("refund", OperationState.CONFIRMED)]


def test_replay_never_runs_a_durable_node(db):
    payments = Payments()
    app, _ = build_graph(payments)
    live = run(db, app, REQUEST)
    with SqliteWarrantStore(db) as reference, sevenbox_run(replay_from=reference):
        replayed = app.invoke(REQUEST)
    assert replayed == live
    assert len(payments.sent) == 1


def test_a_durable_node_needs_a_persistent_store():
    payments = Payments()
    app, _ = build_graph(payments)
    with sevenbox_run(), pytest.raises(DurableOperationError, match="persistent store"):
        app.invoke(REQUEST)
    assert payments.sent == []


def test_identity_names_a_key_the_state_does_not_have(db):
    payments = Payments()
    app, _ = build_graph(payments, identity=["refund_request_id", "customer_id"])
    with pytest.raises(ValueError, match="'customer_id', which isn't in the node's input state"):
        run(db, app, REQUEST)
    assert payments.sent == []


@pytest.mark.parametrize("kwargs, message", [
    ({"durable": True}, "needs identity="),
    ({"identity": ["order_id"]}, "only applies to durable nodes"),
    ({"durable": True, "identity": "order_id"}, "non-empty list of state keys"),
    ({"durable": True, "identity": []}, "non-empty list of state keys"),
    ({"durable": True, "identity": ["order_id"], "source_kind": SourceKind.DERIVED},
     "can't be durable"),
])
def test_durable_settings_are_checked_when_the_node_is_wrapped(kwargs, message):
    with pytest.raises(ValueError, match=message):
        sevenbox_node(lambda state: {}, name="refund", **kwargs)


# --- A real process death, resumed from a persistent checkpointer ---------

CRASH_CHILD = os.path.join(os.path.dirname(__file__), "fixtures", "langgraph_durable_crash.py")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def child(step, durable, workdir):
    # UTF-8 both ways; see child() in test_durable_in_agent_tools.py.
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=REPO, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, CRASH_CHILD, step, "1" if durable else "0", str(workdir)],
        capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=120,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    return proc.returncode, (json.loads(lines[-1]) if lines else None), proc.stderr


def paid(workdir):
    conn = sqlite3.connect(os.path.join(workdir, "payments.db"))
    rows = conn.execute("SELECT key, order_id, amount FROM paid").fetchall()
    conn.close()
    return rows


@pytest.fixture
def sqlite_checkpointer():
    pytest.importorskip("langgraph.checkpoint.sqlite")


def test_process_killed_after_paying_without_durable_pays_twice_on_resume(tmp_path, sqlite_checkpointer):
    rc, _, err = child("start", False, tmp_path)
    assert rc == 17, err
    rc, report, err = child("resume", False, tmp_path)
    assert rc == 0, err
    assert report["final"]["notified"] is True
    assert len(paid(tmp_path)) == 2


def test_process_killed_after_paying_with_durable_pays_once_on_resume(tmp_path, sqlite_checkpointer):
    rc, _, err = child("start", True, tmp_path)
    assert rc == 17, err
    assert len(paid(tmp_path)) == 1

    rc, report, err = child("resume", True, tmp_path)
    assert rc == 0, err
    assert report == {"refused": True}

    rc, report, err = child("recover", True, tmp_path)
    assert rc == 0, err
    assert report == {"states": ["confirmed"]}

    rc, report, err = child("resume", True, tmp_path)
    assert rc == 0, err
    assert report["final"]["refund"] == {"refunded": "4471", "amount": 50}
    assert report["final"]["notified"] is True
    assert len(paid(tmp_path)) == 1
