"""
Durable operations (warrant_core.durable, sevenbox_sdk.durable): operation_id
properties, identity rules, the rejection messages, derived states,
reconciliation windows, human resolution, obligations and replay. The
crash-and-restart cases from issue #8 live in test_durable_crash_recovery.py.
"""
import random
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from warrant_core import (
    DischargeError,
    DischargeOutcome,
    DurableOperationError,
    EffectRecord,
    EpistemicClass,
    OperationAttempt,
    OperationAttemptedError,
    OperationState,
    ReversibilityClass,
    SourceKind,
    SqliteWarrantStore,
    UnknownOutcomeObligation,
    WarrantStore,
    compute_operation_id,
    discharge_obligation,
    find_operations,
    find_transitive_obligations,
    find_unknown_outcome_obligations,
    operation_status,
    record_outcome,
    supersede,
)
from sevenbox_sdk import (
    Found, NotFound, PostgresWarrantStore, RecoverError, ResolutionOutcome, SevenboxSession,
    Unknown, current_operation_id, derive, irreversible, reconciler, tool,
)
from sevenbox_sdk import durable as sdk_durable
from sevenbox_sdk.durable import Reconciler
from sevenbox_sdk.traced import Traced

REFUND = "make_refund.<locals>.issue_refund"  # the decorated function's qualname


@pytest.fixture(autouse=True)
def isolated_reconcilers():
    saved = dict(sdk_durable._RECONCILERS)
    yield
    sdk_durable._RECONCILERS.clear()
    sdk_durable._RECONCILERS.update(saved)


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    """Every test that takes `store` runs against both persistent stores; the
    postgres run is skipped when there's no server (tests/conftest.py)."""
    if request.param == "postgres":
        s = PostgresWarrantStore(request.getfixturevalue("pg_conninfo"))
    else:
        s = SqliteWarrantStore(str(tmp_path / "store.db"))
    yield s
    _assert_reads_agree_with_the_whole_store(s)
    s.close()


def _fields(status):
    return (status.operation_id, status.operation, status.state, status.intent.id,
            status.reversibility, [a.id for a in status.attempts], status.current_attempt_id,
            status.attempt_clock and status.attempt_clock.id, status.started_at,
            status.outcome and status.outcome.id, status.unresolved and status.unresolved.id,
            status.absence and status.absence.id, status.evidence_ids, status.reason)


def _assert_reads_agree_with_the_whole_store(store):
    """Since warrant-core 0.2.4 both stores read only an operation's records
    (durable_operation_records) to derive its state. At the end of every
    test that uses `store`, that has to give the same state for every
    operation as reading the whole store."""
    from warrant_core import durable as engine_durable
    whole = engine_durable._Snapshot(store.all())
    expected = engine_durable._operations(whole)
    assert [_fields(o) for o in find_operations(store)] == [_fields(o) for o in expected]
    for status in expected:
        assert _fields(operation_status(store, status.operation_id)) == _fields(status)


def make_refund(calls, *, identity=("order_id", "amount"), fail=False, returns=True):
    @irreversible
    @tool(durable=True, identity=list(identity))
    def issue_refund(decision, order_id, amount, requested_at=None):
        calls.append(current_operation_id())
        if fail:
            raise ConnectionError("timed out after sending")
        return {"refunded": order_id, "amount": amount} if returns else None
    return issue_refund


@derive
def approve(ticket):
    return {"approved": True, "order_id": ticket["order_id"]}


def start(session, order_id="4471"):
    return approve(session.axiom({"order_id": order_id}))


def checker(result, *, window=timedelta(hours=24), authoritative=False, name=REFUND):
    return {name: Reconciler(name, lambda op, req: result, window, authoritative)}


def operations(store):
    return [(o.operation.rsplit(".", 1)[-1], o.state) for o in find_operations(store)]


# --- operation_id properties -------------------------------------------------

def _random_value(rng):
    kind = rng.randrange(4)
    if kind == 0:
        return rng.randrange(10**6)
    if kind == 1:
        return "".join(rng.choice("abcdefxyz0123") for _ in range(rng.randrange(1, 8)))
    if kind == 2:
        return [rng.randrange(100) for _ in range(rng.randrange(3))]
    return {"k": rng.randrange(100), "nested": [rng.random() > 0.5]}


def _random_case(rng):
    fields = {f"f{i}": _random_value(rng) for i in range(rng.randrange(1, 5))}
    parents = [f"{rng.getrandbits(64):016x}" for _ in range(rng.randrange(1, 4))]
    return fields, parents


def _op_id(fields, provenance=(), operation="issue_refund",
           reversibility=ReversibilityClass.IRREVERSIBLE):
    return compute_operation_id(
        operation=operation, identity=fields, source_kind=SourceKind.TOOL,
        reversibility=reversibility, provenance_ids=provenance,
    )


def test_operation_id_is_stable_for_the_same_identity():
    rng = random.Random(8)
    for _ in range(300):
        fields, parents = _random_case(rng)
        reordered = dict(reversed(list(fields.items())))
        assert _op_id(fields) == _op_id(reordered)
        assert _op_id(fields) == _op_id(dict(fields))
        # Opted-in provenance is order-independent too.
        assert _op_id(fields, parents) == _op_id(reordered, list(reversed(parents)))


def test_operation_id_changes_when_any_identity_field_changes():
    rng = random.Random(88)
    for _ in range(300):
        fields, parents = _random_case(rng)
        base = _op_id(fields)
        for name in fields:
            changed = dict(fields)
            changed[name] = {"changed": changed[name]}
            assert _op_id(changed) != base, name
            dropped = {k: v for k, v in fields.items() if k != name}
            if dropped:
                assert _op_id(dropped) != base
        assert _op_id({**fields, "extra": 1}) != base
        assert _op_id(fields, operation="other") != base
        assert _op_id(fields, reversibility=ReversibilityClass.COMPENSABLE) != base
        # Provenance changes it only when it's counted.
        with_provenance = _op_id(fields, parents)
        assert with_provenance != base
        assert _op_id(fields, parents + ["f" * 16]) != with_provenance


def test_decorated_call_gets_the_same_operation_id_for_the_same_identity(tmp_path):
    seen = []
    for run in range(2):
        calls = []
        issue_refund = make_refund(calls)
        with SqliteWarrantStore(str(tmp_path / f"run{run}.db")) as s:
            with SevenboxSession(store=s) as session:
                issue_refund(start(session), "4471", 50)
        seen.append(calls[0])
    assert seen[0] == seen[1]


def test_decorated_call_operation_id_changes_with_each_identity_field(store):
    calls = []
    issue_refund = make_refund(calls)
    with SevenboxSession(store=store) as session:
        decision = start(session)
        issue_refund(decision, "4471", 50)
        issue_refund(decision, "4472", 50)
        issue_refund(decision, "4471", 51)
        # A different decision with the same identity fields is the same
        # operation: the decision isn't part of the declared identity.
        issue_refund(start(session, "other-ticket"), "4471", 50)
    assert len(calls) == 3 and len(set(calls)) == 3


# --- volatile fields -----------------------------------------------------------

def test_plain_timestamp_outside_identity_keeps_the_operation_id(store):
    calls = []
    issue_refund = make_refund(calls)
    with SevenboxSession(store=store) as session:
        decision = start(session)
        first = issue_refund(decision, "4471", 50, requested_at="2026-10-25T10:00:00Z")
        second = issue_refund(decision, "4471", 50, requested_at="2026-10-25T10:05:00Z")
    assert len(calls) == 1  # the second call was answered from the record
    assert first.warrant_id == second.warrant_id
    (status,) = find_operations(store)
    assert status.operation_id == calls[0]


def test_traced_timestamp_outside_identity_keeps_the_operation_id(store):
    calls = []
    issue_refund = make_refund(calls)
    with SevenboxSession(store=store) as session:
        decision = start(session)
        t1 = session.axiom({"now": "2026-10-25T10:00:00Z"})
        t2 = session.axiom({"now": "2026-10-25T10:05:00Z"})
        issue_refund(decision, "4471", 50, requested_at=t1)
        issue_refund(decision, "4471", 50, requested_at=t2)
    assert len(calls) == 1
    (status,) = find_operations(store)
    assert status.operation_id == calls[0]
    # Every identity value is plain, so the intent cites the call's inputs as
    # its reason -- the timestamp included -- without that touching the id.
    assert set(status.intent.parent_ids) == {decision.warrant_id, t1.warrant_id}


def test_traced_identity_value_counts_by_value_by_default(store):
    """A Warrant-backed identity value counts by its value: the same order_id
    read twice (two Warrants, two timestamps) is the same operation. See
    test_durable_crash_recovery.py case d for why this is the default."""
    calls = []

    @tool(durable=True, identity=["order_id"])
    def charge(order_id):
        calls.append(current_operation_id())
        return {"charged": True}

    with SevenboxSession(store=store) as session:
        t1 = session.axiom({"order_id": "4471", "received_at": "10:00"})
        t2 = session.axiom({"order_id": "4471", "received_at": "10:05"})
        charge(t1["order_id"])
        charge(t2["order_id"])          # different Warrant, same value
    assert len(calls) == 1
    (status,) = find_operations(store)
    assert status.intent.parent_ids == (t1.warrant_id,)  # still cites where it came from
    assert status.intent.content["durable_intent"]["counts_provenance"] is False


def test_identity_provenance_is_an_explicit_option(store):
    """With identity_provenance=True the Warrant behind each identity value
    counts too: the same value from a different Warrant is a different
    operation."""
    calls = []

    @tool(durable=True, identity=["order_id"], identity_provenance=True)
    def charge(order_id):
        calls.append(current_operation_id())
        return {"charged": True}

    with SevenboxSession(store=store) as session:
        t1 = session.axiom({"order_id": "4471", "received_at": "10:00"})
        t2 = session.axiom({"order_id": "4471", "received_at": "10:05"})
        charge(t1["order_id"])
        charge(t2["order_id"])
        charge(t1["order_id"])          # same Warrant again: same operation
    assert len(calls) == 2 and len(set(calls)) == 2


def test_identity_provenance_without_durable_is_rejected():
    with pytest.raises(ValueError, match="only apply to durable"):
        @tool(identity_provenance=True)
        def charge(order_id):
            pass


def test_timestamp_inside_identity_does_change_the_operation_id(store):
    """Control for the two tests above: they'd pass vacuously if timestamps
    never reached the operation_id at all."""
    calls = []
    issue_refund = make_refund(calls, identity=("order_id", "amount", "requested_at"))
    with SevenboxSession(store=store) as session:
        decision = start(session)
        issue_refund(decision, "4471", 50, requested_at="2026-10-25T10:00:00Z")
        issue_refund(decision, "4471", 50, requested_at="2026-10-25T10:05:00Z")
    assert len(calls) == 2 and calls[0] != calls[1]


def test_identity_callable(store):
    calls = []

    @tool(durable=True, identity=lambda order, **_: {"order_id": order["order_id"]})
    def charge(order, attempt_note=None):
        calls.append(current_operation_id())
        return {"charged": order["order_id"]}

    with SevenboxSession(store=store) as session:
        order = session.axiom({"order_id": "4471"})
        charge(order, attempt_note="first")
        charge(order, attempt_note="second")
    assert len(calls) == 1


# --- rejections -------------------------------------------------------------------

def test_durable_without_identity_is_rejected_with_guidance():
    with pytest.raises(ValueError) as err:
        @tool(durable=True)
        def issue_refund(order_id, amount):
            pass
    message = str(err.value)
    assert "identity=" in message
    assert "order_id" in message
    assert "block" in message  # explains why: two legitimate operations would collide


def test_identity_without_durable_is_rejected():
    with pytest.raises(ValueError, match="only apply to durable"):
        @tool(identity=["order_id"])
        def issue_refund(order_id):
            pass


def test_identity_naming_an_unknown_argument_is_rejected():
    with pytest.raises(ValueError, match="aren't arguments"):
        @tool(durable=True, identity=["order"])
        def issue_refund(order_id):
            pass


def test_derive_cannot_be_durable():
    with pytest.raises(ValueError, match="pure function"):
        @derive(durable=True, identity=["x"])
        def f(x):
            return x


def test_in_memory_store_is_rejected():
    calls = []
    issue_refund = make_refund(calls)
    for in_memory in (WarrantStore(), SqliteWarrantStore(":memory:")):
        with SevenboxSession(store=in_memory) as session:
            with pytest.raises(DurableOperationError) as err:
                issue_refund(start(session), "4471", 50)
        assert str(err.value) == (
            "Durable operations need a persistent store: the record of an attempt has "
            "to survive the process. Use SqliteWarrantStore."
        )
    assert calls == []


def test_identity_of_plain_values_cites_the_call_inputs(store):
    @tool(durable=True, identity=["order_id"])
    def issue_refund(decision, order_id):
        return {}

    with SevenboxSession(store=store) as session:
        decision = start(session)
        issue_refund(decision, "4471")
    (status,) = find_operations(store)
    assert status.intent.parent_ids == (decision.warrant_id,)


def test_non_authoritative_reconciler_needs_a_window():
    calls = []
    issue_refund = make_refund(calls)
    with pytest.raises(ValueError, match="idempotency_window"):
        @reconciler(issue_refund)
        def check(operation_id, request):
            return NotFound()

    @reconciler(issue_refund, authoritative=True)
    def check_ledger(operation_id, request):
        return NotFound()
    assert check_ledger.authoritative


def test_current_operation_id_outside_a_durable_call():
    with pytest.raises(RuntimeError, match="only available inside a durable call"):
        current_operation_id()


# --- the intent is committed before the call -----------------------------------------

def test_intent_and_attempt_clock_are_on_disk_before_the_call(tmp_path):
    path = str(tmp_path / "store.db")
    seen_from_another_connection = {}

    @irreversible
    @tool(durable=True, identity=["decision"])
    def issue_refund(decision):
        other = sqlite3.connect(path)
        rows = [r[0] for r in other.execute("SELECT content FROM warrants")]
        other.close()
        seen_from_another_connection["intent"] = any("durable_intent" in r for r in rows)
        seen_from_another_connection["clock"] = any("durable_attempt" in r for r in rows)
        return {"refunded": True}

    with SqliteWarrantStore(path) as s, SevenboxSession(store=s) as session:
        issue_refund(start(session))
    assert seen_from_another_connection == {"intent": True, "clock": True}


# --- states, reconciliation, resolution ----------------------------------------------

def _attempt_and_fail(store, calls):
    issue_refund = make_refund(calls, fail=True)
    with SevenboxSession(store=store) as session:
        decision = start(session)
        with pytest.raises(ConnectionError):
            issue_refund(decision, "4471", 50)
    return decision


def test_a_call_that_raises_stays_attempted_and_is_not_repeated(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    assert operations(store) == [("issue_refund", OperationState.ATTEMPTED)]
    issue_refund = make_refund(calls)
    with SevenboxSession(store=store) as session:
        with pytest.raises(OperationAttemptedError, match="Reconcile it before trying again"):
            issue_refund(decision, "4471", 50)
    assert len(calls) == 1


def test_reconcile_found_confirms_with_the_actions_reversibility(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(Found({"refunded": "4471", "amount": 50})))
        assert status.state == OperationState.CONFIRMED
        assert status.outcome.reversibility == ReversibilityClass.IRREVERSIBLE
        assert status.outcome.effect_record.request["reconciled_by"] == REFUND
        again = make_refund(calls)(decision, "4471", 50)
    assert again.value == {"refunded": "4471", "amount": 50}
    assert len(calls) == 1


def test_reconcile_not_found_within_window_allows_a_retry_with_the_same_id(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(NotFound()))
        assert status.state == OperationState.CONFIRMED_ABSENT
        make_refund(calls)(decision, "4471", 50)
    (status,) = find_operations(store)
    assert status.state == OperationState.CONFIRMED
    assert len(status.attempts) == 2
    assert calls[0] == calls[1] == status.operation_id


def test_not_found_outside_window_from_non_authoritative_reconciler_is_unresolved(store):
    calls = []
    _attempt_and_fail(store, calls)
    later = datetime.now(timezone.utc) + timedelta(hours=25)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(NotFound()), now=later)
    assert status.state == OperationState.UNRESOLVED
    assert "expired key" in status.unresolved.content["durable_unresolved"]["reason"]


def test_not_found_outside_window_from_authoritative_reconciler_is_absent(store):
    calls = []
    _attempt_and_fail(store, calls)
    later = datetime.now(timezone.utc) + timedelta(days=30)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(NotFound(), authoritative=True), now=later)
    assert status.state == OperationState.CONFIRMED_ABSENT


def test_unknown_leaves_it_for_a_person_and_blocks_retries(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(Unknown("payments API returned 503")))
        assert status.state == OperationState.UNRESOLVED
        with pytest.raises(OperationAttemptedError, match="A person has to resolve it"):
            make_refund(calls)(decision, "4471", 50)
        # recover() doesn't touch an unresolved operation again.
        (status,) = session.recover(checker(Found({"refunded": "4471"})))
        assert status.state == OperationState.UNRESOLVED
    assert len(calls) == 1


def test_human_resolution_occurred_supersedes_and_confirms(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(Unknown("ambiguous")))
        unresolved_id = status.unresolved.id
        resolved = session.resolve_operation(
            status.operation_id, ResolutionOutcome.OCCURRED,
            reason="refund visible in the payments dashboard",
            result={"refunded": "4471", "amount": 50},
        )
        assert resolved.state == OperationState.CONFIRMED
        assert resolved.outcome.supersedes_id == unresolved_id
        assert resolved.outcome.reversibility == ReversibilityClass.IRREVERSIBLE
        again = make_refund(calls)(decision, "4471", 50)
        # Idempotent with the same outcome, refused with a different one.
        session.resolve_operation(status.operation_id, ResolutionOutcome.OCCURRED, reason="again")
        with pytest.raises(DurableOperationError, match="already resolved differently"):
            session.resolve_operation(
                status.operation_id, ResolutionOutcome.DID_NOT_OCCUR, reason="no"
            )
    assert again.value == {"refunded": "4471", "amount": 50}
    assert len(calls) == 1
    # The resolution owes nothing on its own account (it supersedes the
    # Unresolved record it descends from) ...
    assert find_transitive_obligations(store) == []
    # ... but does owe once the decision behind the refund is corrected.
    supersede(
        store, target_id=decision.warrant_id, content={"approved": False},
        source_kind=SourceKind.HUMAN, epistemic=EpistemicClass.ASSUMED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="re-review", response="denied", source_name="review"),
    )
    (obligation,) = find_transitive_obligations(store)
    assert obligation.irreversible.id == resolved.outcome.id


def test_human_resolution_did_not_occur_allows_a_retry(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(Unknown("ambiguous")))
        resolved = session.resolve_operation(
            status.operation_id, ResolutionOutcome.DID_NOT_OCCUR,
            reason="nothing in the payments dashboard",
        )
        assert resolved.state == OperationState.CONFIRMED_ABSENT
        make_refund(calls)(decision, "4471", 50)
    (status,) = find_operations(store)
    assert status.state == OperationState.CONFIRMED and len(calls) == 2


def test_resolving_an_attempted_operation_is_refused(store):
    calls = []
    _attempt_and_fail(store, calls)
    (status,) = find_operations(store)
    with SevenboxSession(store=store) as session:
        with pytest.raises(DurableOperationError, match="Reconcile it first"):
            session.resolve_operation(status.operation_id, ResolutionOutcome.OCCURRED, reason="x")


def test_contradicting_records_are_conflicting_and_never_auto_resolved(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(NotFound()))
        # Something later records an outcome for the same attempt anyway.
        record_outcome(
            store, OperationAttempt(status.operation_id, status.current_attempt_id, ()),
            operation=REFUND, content={"refunded": "4471"}, request=None,
            response={"refunded": "4471"}, source_kind=SourceKind.TOOL,
            epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.IRREVERSIBLE,
        )
        assert operations(store) == [("issue_refund", OperationState.CONFLICTING)]
        with pytest.raises(OperationAttemptedError, match="contradict each other"):
            make_refund(calls)(decision, "4471", 50)
    assert len(calls) == 1


def _conflict(store, calls, *, retried=False):
    """The reconciler confirms the first attempt never happened, then a result
    for that same attempt is recorded anyway (issue #10). With `retried`, a
    second attempt was already made, and failed, in between."""
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(NotFound()))
        if retried:
            with pytest.raises(ConnectionError):
                make_refund(calls, fail=True)(decision, "4471", 50)
    late = record_outcome(
        store, OperationAttempt(status.operation_id, status.current_attempt_id, ()),
        operation=REFUND, content={"refunded": "4471", "amount": 50}, request=None,
        response={"refunded": "4471", "amount": 50}, source_kind=SourceKind.TOOL,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.IRREVERSIBLE,
    )
    assert operations(store) == [("issue_refund", OperationState.CONFLICTING)]
    return decision, status.operation_id, status.current_attempt_id, late


@pytest.mark.parametrize("retried", [False, True], ids=["same-attempt", "after-a-retry"])
def test_a_conflicting_operation_resolved_as_occurred_keeps_the_recorded_result(store, retried):
    calls = []
    decision, operation_id, first, late = _conflict(store, calls, retried=retried)
    with SevenboxSession(store=store) as session:
        settled = session.resolve_operation(
            operation_id, ResolutionOutcome.OCCURRED, reason="refund is in the dashboard")
        assert settled.state == OperationState.CONFIRMED
        assert settled.outcome.id == late.id and settled.current_attempt_id == first
        again = make_refund(calls)(decision, "4471", 50)
        with pytest.raises(DurableOperationError, match="already resolved differently"):
            session.resolve_operation(operation_id, ResolutionOutcome.DID_NOT_OCCUR, reason="x")
    assert again.value == {"refunded": "4471", "amount": 50}
    assert len(calls) == (2 if retried else 1)
    assert find_unknown_outcome_obligations(store) == []


def test_a_conflicting_operation_resolved_as_did_not_occur_can_be_retried(store):
    from warrant_core import compensation_for
    calls = []
    decision, operation_id, _, late = _conflict(store, calls)
    with SevenboxSession(store=store) as session:
        settled = session.resolve_operation(
            operation_id, ResolutionOutcome.DID_NOT_OCCUR, reason="no refund in the dashboard")
        assert settled.state == OperationState.CONFIRMED_ABSENT
        # The wrong result is superseded, not deleted, and owes no
        # compensation: nothing happened to undo.
        assert store.is_superseded(late.id)
        assert not compensation_for(store, late.id).action_required
        make_refund(calls)(decision, "4471", 50)
    assert operations(store) == [("issue_refund", OperationState.CONFIRMED)]
    assert len(calls) == 2


class _CountingStore:
    def __init__(self, inner):
        self._inner = inner
        self.all_calls = 0

    def all(self):
        self.all_calls += 1
        return self._inner.all()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_a_durable_call_does_not_read_the_whole_store(store):
    """Both persistent stores find an operation's Intent without reading every
    record (find_durable_intent), so a first call costs the same however big
    the store is. Since warrant-core 0.2.4 a call for an operation that
    already happened reads only that operation's records
    (durable_operation_records). Listing and recovering operations still
    read the whole store, once each."""
    calls = []
    counted = _CountingStore(store)
    with SevenboxSession(store=counted) as session:
        decision = start(session)
        make_refund(calls)(decision, "4471", 50)
        assert counted.all_calls == 0
        make_refund(calls)(decision, "4471", 50)
        assert counted.all_calls == 0
        assert [o.state.value for o in session.operations()] == ["confirmed"]
        assert counted.all_calls == 1
        assert session.recover() == []
        assert counted.all_calls == 2
    assert len(calls) == 1
    (op,) = find_operations(store)
    records = store.durable_operation_records(op.operation_id)
    assert {w.id for w in records} < {w.id for w in store.all()}
    assert store.durable_operation_records("not-an-operation") == []


def test_find_durable_intent_agrees_with_reading_every_record(store):
    from warrant_core.durable import find_intent
    calls = []
    with SevenboxSession(store=store) as session:
        for order in ("1", "2", "3"):
            make_refund(calls)(start(session, order), order, 50)
    in_memory = WarrantStore()
    for w in store.all():
        in_memory.add(w)
    for status in find_operations(store):
        assert store.find_durable_intent(status.operation_id).id == status.intent.id
        assert find_intent(in_memory, status.operation_id).id == status.intent.id
    assert store.find_durable_intent("not-an-operation") is None


def test_none_result_is_recorded_and_not_repeated(store):
    calls = []
    issue_refund = make_refund(calls, returns=False)
    with SevenboxSession(store=store) as session:
        decision = start(session)
        assert issue_refund(decision, "4471", 50) is None
        assert issue_refund(decision, "4471", 50) is None
    assert len(calls) == 1
    assert operations(store) == [("issue_refund", OperationState.CONFIRMED)]


def test_recover_older_than_leaves_a_younger_attempt_alone(tmp_path):
    """With a store that keeps no clock of its own (SqliteWarrantStore), an
    attempt's age is `now` minus its recorded start. PostgresWarrantStore
    measures it with the database's clock instead (test_postgres_store.py)."""
    calls = []
    with SqliteWarrantStore(str(tmp_path / "store.db")) as s:
        _attempt_and_fail(s, calls)
        with SevenboxSession(store=s) as session:
            (attempted,) = session.operations()
            started = attempted.started_at
            (young,) = session.recover(
                checker(NotFound()), older_than=timedelta(hours=1),
                now=started + timedelta(minutes=30),
            )
            assert young.state == OperationState.ATTEMPTED
            (old,) = session.recover(
                checker(NotFound()), older_than=timedelta(hours=1),
                now=started + timedelta(hours=2),
            )
            assert old.state == OperationState.CONFIRMED_ABSENT
    assert len(calls) == 1


def test_recover_without_a_reconciler_or_with_one_that_raises_leaves_it_attempted(store):
    calls = []
    _attempt_and_fail(store, calls)

    def unreachable(operation_id, request):
        raise ConnectionError("payments API unreachable")

    with SevenboxSession(store=store) as session:
        (status,) = session.recover({})
        assert status.state == OperationState.ATTEMPTED
        with pytest.raises(RecoverError) as raised:
            session.recover({REFUND: Reconciler(REFUND, unreachable, timedelta(hours=24), False)})
    (status,) = raised.value.results
    assert status.state == OperationState.ATTEMPTED
    assert isinstance(raised.value.__cause__, ConnectionError)
    assert operations(store) == [("issue_refund", OperationState.ATTEMPTED)]


def test_recover_keeps_going_past_a_reconciler_that_raises(store):
    """One reconciler that can't reach its target doesn't stop the pass: the
    operations after it are still reconciled, and the error that comes at
    the end says which ones couldn't be checked."""
    calls = []
    issue_refund = make_refund(calls, fail=True)
    with SevenboxSession(store=store) as session:
        for order_id in ("4471", "9000"):
            with pytest.raises(ConnectionError):
                issue_refund(start(session, order_id), order_id, 50)
    unreachable, reachable = calls

    def check(operation_id, request):
        if request["args"][1] == "4471":
            raise ConnectionError("payments API unreachable")
        return NotFound()

    with SevenboxSession(store=store) as session:
        with pytest.raises(RecoverError) as raised:
            session.recover({REFUND: Reconciler(REFUND, check, timedelta(hours=24), False)})
    error = raised.value
    assert list(error.failed) == [unreachable]
    assert isinstance(error.failed[unreachable], ConnectionError)
    assert error.__cause__ is error.failed[unreachable]
    assert [(s.operation_id, s.state) for s in error.results] == [
        (unreachable, OperationState.ATTEMPTED),
        (reachable, OperationState.CONFIRMED_ABSENT),
    ]
    assert f"issue_refund {unreachable[:12]}: ConnectionError" in str(error)
    assert operations(store) == [
        ("issue_refund", OperationState.ATTEMPTED),
        ("issue_refund", OperationState.CONFIRMED_ABSENT),
    ]


def test_reconciler_receives_the_recorded_request(store):
    calls = []
    _attempt_and_fail(store, calls)
    received = {}

    def check(operation_id, request):
        received["operation_id"], received["request"] = operation_id, request
        return NotFound()

    with SevenboxSession(store=store) as session:
        session.recover({REFUND: Reconciler(REFUND, check, timedelta(hours=24), False)})
    assert received["operation_id"] == calls[0]
    assert received["request"]["args"][1:] == ["4471", 50]


# --- obligations ---------------------------------------------------------------------

def test_unknown_outcome_obligation_after_a_correction(store):
    calls = []
    decision = _attempt_and_fail(store, calls)
    assert find_unknown_outcome_obligations(store) == []
    supersede(
        store, target_id=decision.warrant_id, content={"approved": False},
        source_kind=SourceKind.HUMAN, epistemic=EpistemicClass.ASSUMED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="re-review", response="denied", source_name="review"),
    )
    (obligation,) = find_unknown_outcome_obligations(store)
    assert isinstance(obligation, UnknownOutcomeObligation)
    assert obligation.superseded_ancestor_id == decision.warrant_id
    with SevenboxSession(store=store) as session:
        assert obligation in session.obligations()
        with pytest.raises(DischargeError, match="Reconcile the operation first"):
            discharge_obligation(store, obligation, DischargeOutcome.NOT_NEEDED, reason="x")
        # Confirming it never happened settles it: nothing is owed.
        session.recover(checker(NotFound()))
    assert find_unknown_outcome_obligations(store) == []
    assert find_transitive_obligations(store) == []


def test_pure_intended_operation_raises_no_unknown_outcome_obligation(store):
    @tool(durable=True, identity=["decision"])
    def lookup(decision):
        raise ConnectionError("timed out")

    with SevenboxSession(store=store) as session:
        decision = start(session)
        with pytest.raises(ConnectionError):
            lookup(decision)
    supersede(
        store, target_id=decision.warrant_id, content={"approved": False},
        source_kind=SourceKind.HUMAN, epistemic=EpistemicClass.ASSUMED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="r", response="d", source_name="review"),
    )
    assert find_unknown_outcome_obligations(store) == []


def test_compensate_needs_a_durable_action(store):
    @tool
    def reverse(refund):
        return {"reversed": True}

    with SevenboxSession(store=store) as session:
        with pytest.raises(TypeError, match="needs a durable action"):
            session.compensate(object(), reverse, reason="x")


# --- replay ------------------------------------------------------------------------

def test_replay_of_a_confirmed_operation_never_calls(store):
    calls = []
    issue_refund = make_refund(calls)
    with SevenboxSession(store=store) as session:
        live = issue_refund(start(session), "4471", 50)
    with SevenboxSession(replay_from=store) as replay:
        replayed = issue_refund(start(replay), "4471", 50)
    assert len(calls) == 1
    assert replayed.value == live.value and replayed.warrant_id == live.warrant_id


def test_replay_of_an_unresolved_operation_errors_clearly(store):
    calls = []
    _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        session.recover(checker(Unknown("ambiguous")))
    with SevenboxSession(replay_from=store) as replay:
        with pytest.raises(DurableOperationError, match="never confirmed"):
            make_refund(calls)(start(replay), "4471", 50)
    assert len(calls) == 1


# --- opt-in ------------------------------------------------------------------------

def test_non_durable_calls_write_no_durable_records(store):
    @irreversible
    @tool
    def issue_refund(decision):
        return {"refunded": True}

    with SevenboxSession(store=store) as session:
        issue_refund(start(session))
    assert find_operations(store) == []
    assert len(store) == 3  # axiom, derived approval, refund -- as before


# --- Operations Center read model -------------------------------------------------

def test_decision_graph_metrics_and_health_surface_unconfirmed_operations(store):
    from warrant_core import HealthStatus, compute_health, compute_metrics, inspect

    calls = []
    _attempt_and_fail(store, calls)
    graph = inspect(store)
    assert [o.state for o in graph.operations] == [OperationState.ATTEMPTED]
    metrics = compute_metrics(graph)
    assert metrics.attempted_operation_count == 1
    signal = next(s for s in compute_health(metrics).signals if s.name == "operations_unconfirmed")
    assert signal.status == HealthStatus.DEGRADED

    with SevenboxSession(store=store) as session:
        session.recover(checker(Unknown("ambiguous")))
    metrics = compute_metrics(inspect(store))
    assert (metrics.attempted_operation_count, metrics.unresolved_operation_count) == (0, 1)
    assert compute_health(metrics).overall == HealthStatus.CRITICAL


def test_intent_node_carries_its_operation_for_the_browser_filter(store):
    """The Decision Browser's "Outcome unknown" preset and the
    operations_unconfirmed alert read `operation.outcome_unknown` off the
    Intent's node -- computed in warrant_core, passed through by the renderer."""
    from sevenbox_demo.visualize import render_decision_graph
    from test_api_contract import _assert_warrant_shape
    from warrant_core import inspect

    calls = []
    _attempt_and_fail(store, calls)
    payload = render_decision_graph(inspect(store))
    for i, w in enumerate(payload["warrants"]):
        _assert_warrant_shape(w, f"warrants[{i}]")
    flagged = [w for w in payload["warrants"] if w["operation"] and w["operation"]["outcome_unknown"]]
    (intent,) = flagged
    assert "durable_intent" in intent["content"]
    assert intent["operation"]["state"] == "attempted"
    assert intent["operation"]["operation_id"] == calls[0]

    with SevenboxSession(store=store) as session:
        session.recover(checker(Found({"refunded": "4471", "amount": 50})))
    payload = render_decision_graph(inspect(store))
    assert [w for w in payload["warrants"] if w["operation"] and w["operation"]["outcome_unknown"]] == []
    (confirmed,) = [w for w in payload["warrants"] if w["operation"]]
    assert confirmed["operation"]["state"] == "confirmed"


# --- scope of the unknown-outcome exemption -------------------------------------
# find_unknown_outcome_obligations() skips a correction the operation itself
# depends on (it was decided knowing the correction). These pin that the skip
# is per (ancestor, correction) pair: any other correction still counts.

def _review(store, target_id, content):
    return supersede(
        store, target_id=target_id, content=content,
        source_kind=SourceKind.HUMAN, epistemic=EpistemicClass.ASSUMED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="review", response=content, source_name="review"),
    )


@derive
def account_status(account):
    return {"status": "open"}


@derive
def account_tier(account):
    return {"tier": "gold"}


def test_operation_decided_from_a_correction_still_owes_for_another_correction(store):
    @irreversible
    @tool(durable=True, identity=["account"])
    def close_account(account, tier):
        raise ConnectionError("timed out after sending")

    with SevenboxSession(store=store) as session:
        root = session.axiom({"account": "A-1"})
        status = account_status(root)
        to_close = _review(store, status.warrant_id, {"status": "to_close"})
        tier = account_tier(root)
        with pytest.raises(ConnectionError):
            close_account(Traced(to_close.content, to_close.id), tier)
    assert operations(store) == [("close_account", OperationState.ATTEMPTED)]
    # Decided from the correction to_close: that correction isn't owed for.
    assert find_unknown_outcome_obligations(store) == []

    tier_fixed = _review(store, tier.warrant_id, {"tier": "silver"})
    (owed,) = find_unknown_outcome_obligations(store)
    assert owed.superseded_ancestor_id == tier.warrant_id
    assert owed.corrector_id == tier_fixed.id


def test_retry_after_a_did_not_occur_resolution_still_owes_for_another_correction(store):
    """The case the exemption exists for: a retry after a person resolved the
    first attempt as "did not occur" descends from the Unresolved record that
    resolution superseded. That supersession is not a correction anyone owes
    for; a correction to the decision behind the refund still is."""
    calls = []
    decision = _attempt_and_fail(store, calls)
    with SevenboxSession(store=store) as session:
        (status,) = session.recover(checker(Unknown("ambiguous")))
        session.resolve_operation(status.operation_id, ResolutionOutcome.DID_NOT_OCCUR,
                                  reason="nothing in the payments dashboard")
        with pytest.raises(ConnectionError):
            make_refund(calls, fail=True)(decision, "4471", 50)
    (status,) = find_operations(store)
    assert status.state == OperationState.ATTEMPTED and len(status.attempts) == 2
    assert find_unknown_outcome_obligations(store) == []

    fixed = _review(store, decision.warrant_id, {"approved": False})
    (owed,) = find_unknown_outcome_obligations(store)
    assert owed.superseded_ancestor_id == decision.warrant_id
    assert owed.corrector_id == fixed.id
