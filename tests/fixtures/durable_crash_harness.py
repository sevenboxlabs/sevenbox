"""
Crash harness for tests/test_durable_crash_recovery.py (issue #8). Each phase
runs in its own process against the same SQLite store, so "the process died"
is a real process death (os._exit, no cleanup), not an exception the same
process could catch.

The "external system" is a JSON-lines ledger file the tools append to. It's
the ground truth for how many real-world actions happened, and it remembers
each action's idempotency key (the operation_id) so the reconcilers below can
look it up the way a real target system would.

With SEVENBOX_TEST_STORE_CONNINFO set, every phase uses a PostgresWarrantStore
on that connection instead of the SQLite file, so the record survives
whatever happens to the workdir (case b, which copies the SQLite file, stays
SQLite-only).

Usage: python durable_crash_harness.py <case> <phase> <workdir>
"""
import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone

from warrant_core import (
    EffectRecord,
    EpistemicClass,
    OperationAttemptedError,
    ReversibilityClass,
    SourceKind,
    SqliteWarrantStore,
    find_operations,
    find_transitive_obligations,
    find_unknown_outcome_obligations,
    supersede,
)
from sevenbox_sdk import (
    Found, NotFound, PostgresWarrantStore, SevenboxSession, current_operation_id, derive,
    irreversible, reconciler, tool,
)
from sevenbox_sdk.traced import Traced

CASE, PHASE, WORKDIR = sys.argv[1], sys.argv[2], sys.argv[3]
DB = os.path.join(WORKDIR, "store.db")
LEDGER = os.path.join(WORKDIR, "external_ledger.jsonl")
CONNINFO = os.environ.get("SEVENBOX_TEST_STORE_CONNINFO")
BaseStore = PostgresWarrantStore if CONNINFO else SqliteWarrantStore


def open_store(path):
    return PostgresWarrantStore(CONNINFO) if CONNINFO else SqliteWarrantStore(path)


def ledger_append(entry):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(entry) + "\n")


def ledger_read():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


class CrashingStore(BaseStore):
    """Dies the moment it's asked to persist a record whose source_name is
    `crash_on` -- everything added before that is already committed."""

    def __init__(self, path, crash_on):
        super().__init__(CONNINFO or path)
        self.crash_on = crash_on

    def add(self, warrant):
        er = warrant.effect_record
        if er is not None and er.source_name == self.crash_on:
            os._exit(17)
        return super().add(warrant)


@derive
def eligibility(order):
    return {"eligible": order["status"] == "shipped"}


@irreversible
@tool(durable=True, identity=["elig"])
def issue_refund(elig, requested_at=None):
    if os.environ.get("CRASH_BEFORE_EXTERNAL_CALL") == "1":
        os._exit(18)  # intent and attempt clock are committed; nothing went out
    response = {"refunded": "4471"}
    ledger_append({"action": "refund", "key": current_operation_id(), "response": response})
    return response


@tool(durable=True, identity=["refund"])
def reverse_refund(refund):
    response = {"reversed": "4471"}
    ledger_append({"action": "reversal", "key": current_operation_id(), "response": response})
    return response


def _lookup(operation_id):
    hits = [e for e in ledger_read() if e["key"] == operation_id]
    return Found(hits[0]["response"]) if hits else NotFound()


@reconciler(issue_refund, idempotency_window=timedelta(hours=24))
def check_refund(operation_id, request):
    return _lookup(operation_id)


@reconciler(reverse_refund, idempotency_window=timedelta(hours=24))
def check_reversal(operation_id, request):
    return _lookup(operation_id)


# Case (d): the identity values are Traced -- projections of an order the
# agent reads with a tool. Every read is a new Warrant (it carries the time
# it was read), so a restarted agent re-reading the same order gets the same
# order_id and amount from a different Warrant.

@tool
def read_order(ticket):
    return {"order_id": "4471", "amount": 50,
            "read_at": datetime.now(timezone.utc).isoformat()}


@irreversible
@tool(durable=True, identity=["order_id", "amount"])
def refund_order(order_id, amount):
    if os.environ.get("CRASH_BEFORE_EXTERNAL_CALL") == "1":
        os._exit(18)
    response = {"refunded": order_id, "amount": amount}
    ledger_append({"action": "refund", "key": current_operation_id(), "response": response})
    return response


@reconciler(refund_order, idempotency_window=timedelta(hours=24))
def check_order_refund(operation_id, request):
    return _lookup(operation_id)


def run_traced_flow(session):
    ticket = session.axiom({"ticket": "T-91"})
    order = read_order(ticket)
    return refund_order(order["order_id"], order["amount"])


def order_reads(store):
    return [w for w in find_by_source(store, "read_order")]


def find_by_source(store, name):
    return [w for w in store.all() if w.effect_record and w.effect_record.source_name == name]


def report(label, store, **extra):
    out = {
        "label": label,
        "pending_obligations": len(find_transitive_obligations(store)),
        "unknown_outcome_obligations": len(find_unknown_outcome_obligations(store)),
        "refund_records": len(find_by_source(store, "issue_refund")),
        "reversal_records": len(find_by_source(store, "reverse_refund")),
        "discharge_records": sum(
            1 for w in store.all() if isinstance(w.content, dict) and "discharge" in w.content
        ),
        "operations": [[o.operation, o.state.value] for o in find_operations(store)],
        "external_refunds": sum(1 for e in ledger_read() if e["action"] == "refund"),
        "external_reversals": sum(1 for e in ledger_read() if e["action"] == "reversal"),
    }
    out.update(extra)
    print(json.dumps(out))


def correct_eligibility(store):
    elig = next(w for w in store.all() if w.content == {"eligible": True})
    supersede(
        store, target_id=elig.id,
        content={"eligible": False, "reason": "already refunded once"},
        source_kind=SourceKind.TOOL, epistemic=EpistemicClass.VERIFIED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="re-check order", response="already refunded",
                                   source_name="recheck_order"),
    )


def run_flow(session, requested_at="2026-10-25T10:00:00Z"):
    order = session.axiom({"order_id": "4471", "status": "shipped"})
    return issue_refund(eligibility(order), requested_at=requested_at)


def refused(fn):
    try:
        fn()
    except OperationAttemptedError as e:
        return str(e)
    return None


def compensate_refund(session):
    obligation = next(o for o in session.obligations() if hasattr(o, "irreversible"))
    session.compensate(obligation, reverse_refund, reason="reversed the refund")


# --- Case (a): the compensating action succeeds, the process dies before
# its record and the discharge are saved. ---

if CASE == "a" and PHASE == "setup":
    store = open_store(DB)
    with SevenboxSession(store=store) as session:
        run_flow(session)
    correct_eligibility(store)
    report("a/setup", store)
    store.close()

elif CASE == "a" and PHASE == "crash":
    store = CrashingStore(DB, crash_on="reverse_refund")
    with SevenboxSession(store=store) as session:
        compensate_refund(session)  # dies writing the reversal's outcome
    print("UNREACHABLE")

elif CASE == "a" and PHASE == "restart":
    store = open_store(DB)
    report("a/restart", store)
    with SevenboxSession(store=store) as session:
        # The obvious recovery -- compensate again -- is refused, not repeated.
        refusal = refused(lambda: compensate_refund(session))
        report("a/naive retry", store, refusal=refusal)
        session.recover()
        report("a/after recover", store)
        compensate_refund(session)  # answered from the record, then discharged
        # Calling the compensating action yet again still doesn't act twice.
        (refund,) = find_by_source(store, "issue_refund")
        again = reverse_refund(Traced(refund.content, refund.id))
    report("a/after compensate", store, second_call_result=again.value)
    store.close()

# --- Case (b): an ordinary irreversible action succeeds, the process dies
# before its record is saved. ---

elif CASE == "b" and PHASE == "crash":
    store = CrashingStore(DB, crash_on="issue_refund")
    with SevenboxSession(store=store) as session:
        run_flow(session)  # dies writing the refund's outcome
    print("UNREACHABLE")

elif CASE == "b" and PHASE == "restart":
    store = open_store(DB)
    report("b/restart", store)

    copy_path = os.path.join(WORKDIR, "store_copy.db")
    shutil.copy(DB, copy_path)
    copy_store = SqliteWarrantStore(copy_path)
    correct_eligibility(copy_store)
    report("b/copy: eligibility corrected before recovery", copy_store)
    copy_store.close()

    with SevenboxSession(store=store) as session:
        # A re-run with a different timestamp is still the same operation.
        refusal = refused(lambda: run_flow(session, requested_at="2026-10-25T10:07:00Z"))
        report("b/naive re-run", store, refusal=refusal)
        session.recover()
        report("b/after recover", store)
        result = run_flow(session, requested_at="2026-10-25T10:09:00Z")
        report("b/re-run after recover", store, result=result.value)
    correct_eligibility(store)
    report("b/eligibility corrected after recovery", store)
    store.close()

# --- Case (c): the process dies right after the intent is saved, before the
# external call. c1 dies writing the attempt clock (the very next write after
# the intent); c2 dies inside the tool, after both are committed, before the
# external action. ---

elif CASE in ("c1", "c2") and PHASE == "crash":
    if CASE == "c1":
        store = CrashingStore(DB, crash_on="attempt:issue_refund")
    else:
        os.environ["CRASH_BEFORE_EXTERNAL_CALL"] = "1"
        store = open_store(DB)
    with SevenboxSession(store=store) as session:
        run_flow(session)
    print("UNREACHABLE")

elif CASE in ("c1", "c2") and PHASE == "restart":
    store = open_store(DB)
    (status,) = find_operations(store)
    report(
        f"{CASE}/restart", store,
        has_attempt_clock=status.attempt_clock is not None,
        reconciler_says=type(check_refund(status.operation_id, None)).__name__,
    )
    with SevenboxSession(store=store) as session:
        refusal = refused(lambda: run_flow(session))
        session.recover()
        report(f"{CASE}/after recover", store, refusal=refusal)
        run_flow(session)
        (status,) = find_operations(store)
        report(f"{CASE}/after retry", store, attempts=len(status.attempts),
               keys=[e["key"] for e in ledger_read()], operation_id=status.operation_id)
    store.close()

# --- Case (d): Traced identity values; the restarted agent re-reads the
# order (new Warrant, new timestamp). d1 dies after the refund went out,
# writing its outcome; d2 dies after the intent is saved, before the call. ---

elif CASE in ("d1", "d2") and PHASE == "crash":
    if CASE == "d1":
        store = CrashingStore(DB, crash_on="refund_order")
    else:
        os.environ["CRASH_BEFORE_EXTERNAL_CALL"] = "1"
        store = open_store(DB)
    with SevenboxSession(store=store) as session:
        run_traced_flow(session)
    print("UNREACHABLE")

elif CASE in ("d1", "d2") and PHASE == "restart":
    store = open_store(DB)
    report(f"{CASE}/restart", store)
    with SevenboxSession(store=store) as session:
        refusal = refused(lambda: run_traced_flow(session))   # re-reads the order
        report(f"{CASE}/re-run before recover", store, refusal=refusal)
        session.recover()
        report(f"{CASE}/after recover", store)
        result = run_traced_flow(session)                     # re-reads it again
    reads = order_reads(store)
    report(
        f"{CASE}/final", store,
        result=result.value,
        operation_ids=sorted({o.operation_id for o in find_operations(store)}),
        ledger_keys=[e["key"] for e in ledger_read()],
        order_read_warrants=len({w.id for w in reads}),
        order_read_times=len({w.content["read_at"] for w in reads}),
    )
    store.close()

else:
    raise SystemExit(f"unknown case/phase: {CASE} {PHASE}")
