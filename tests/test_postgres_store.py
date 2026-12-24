"""
PostgresWarrantStore (sevenbox_sdk/postgres_store.py), against a real
PostgreSQL server (tests/conftest.py: postgres_url, pg_conninfo). Skipped when
there's no server and pgserver isn't installed.

Three parts:
  1. The store conformance tests, run against WarrantStore, SqliteWarrantStore
     and PostgresWarrantStore alike, so "same interface, same checks" is
     checked rather than claimed.
  2. A rescheduled pod: the crash harness from test_durable_crash_recovery.py,
     with the pod's local files deleted between the crash and the restart.
  3. Workers sharing one store: each case in the module docstring of
     postgres_store.py, reproduced with the store's protection switched off
     (the double call happens) and on (it doesn't).
"""
import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone

import pytest

from warrant_core import (
    EffectRecord,
    EpistemicClass,
    IncoherentSupersessionError,
    OperationAttemptedError,
    OperationState,
    Origin,
    ReversibilityClass,
    SourceKind,
    SqliteWarrantStore,
    UnknownParentError,
    ValidationError,
    WarrantStore,
    compute_frontier,
    create_warrant,
    find_operations,
    find_transitive_obligations,
    supersede,
)
from warrant_core.durable import ATTEMPT_KEY
from sevenbox_sdk import (
    NotFound, PostgresWarrantStore, SevenboxSession, current_operation_id, derive,
    irreversible, oracle, tool,
)
from sevenbox_sdk import postgres_store
from sevenbox_sdk.durable import Reconciler


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        yield WarrantStore()
    elif request.param == "sqlite":
        s = SqliteWarrantStore(str(tmp_path / "store.db"))
        yield s
        s.close()
    else:
        s = PostgresWarrantStore(request.getfixturevalue("pg_conninfo"))
        yield s
        s.close()


def make_axiom(store, claim: str) -> str:
    w = create_warrant(
        content={"claim": claim},
        source_kind=SourceKind.AXIOM,
        epistemic=EpistemicClass.VERIFIED,
        reversibility=ReversibilityClass.PURE,
    )
    store.add(w)
    return w.id


def derived(claim, *parents):
    return create_warrant(
        content={"claim": claim}, source_kind=SourceKind.DERIVED,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        parent_ids=tuple(parents),
    )


# --- 1. Conformance: the same tests against all three stores -----------------

def test_add_rejects_unknown_parent(store):
    with pytest.raises(UnknownParentError):
        store.add(derived("x", "does-not-exist"))


def test_add_rejects_a_tampered_id(store):
    w = create_warrant(
        content={"claim": "x"}, source_kind=SourceKind.AXIOM,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
    )
    with pytest.raises(ValidationError):
        store.add(dataclasses.replace(w, id="0" * 64))
    assert len(store) == 0


def test_add_is_idempotent(store):
    w = create_warrant(
        content={"claim": "x"}, source_kind=SourceKind.AXIOM,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
    )
    first = store.add(w)
    second = store.add(w)
    assert first.id == second.id
    assert len(store) == 1


def _verify_identity_pair(root_id, *, redacted_first_request, unredacted_request):
    response = {"verified": True}
    unredacted = create_warrant(
        content=response, source_kind=SourceKind.TOOL,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        parent_ids=(root_id,),
        effect_record=EffectRecord(
            request=unredacted_request, response=response, source_name="verify_identity",
            redacted=False,
        ),
    )
    redacted = create_warrant(
        content=response, source_kind=SourceKind.TOOL,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        parent_ids=(root_id,),
        effect_record=EffectRecord(
            request=redacted_first_request, response=response, source_name="verify_identity",
            redacted=True,
        ),
    )
    assert unredacted.id == redacted.id, "sanity check: A1 excludes effect_record from id"
    return unredacted, redacted


def test_redaction_is_sticky_regardless_of_insertion_order(store):
    root_id = make_axiom(store, "root")
    unredacted, redacted = _verify_identity_pair(
        root_id,
        redacted_first_request={"ssn": "[REDACTED]", "applicant_id": "A-1"},
        unredacted_request={"ssn": "123-45-6789", "applicant_id": "A-1"},
    )
    store.add(unredacted)   # the unsafe order: unredacted arrives first
    store.add(redacted)     # must not be silently discarded
    stored = store.get(unredacted.id)
    assert stored.effect_record.redacted is True
    assert "123-45-6789" not in str(stored.effect_record.request)


def test_redaction_stickiness_is_order_independent_the_other_way_too(store):
    root_id = make_axiom(store, "root")
    unredacted, redacted = _verify_identity_pair(
        root_id,
        redacted_first_request={"ssn": "[REDACTED]", "applicant_id": "A-1"},
        unredacted_request={"ssn": "123-45-6789", "applicant_id": "A-1"},
    )
    store.add(redacted)
    store.add(unredacted)   # must not downgrade the stored, safer version
    stored = store.get(redacted.id)
    assert stored.effect_record.redacted is True
    assert "123-45-6789" not in str(stored.effect_record.request)


def test_redaction_upgrade_does_not_corrupt_children_index(store):
    root_id = make_axiom(store, "root")
    unredacted, redacted = _verify_identity_pair(
        root_id, redacted_first_request={"ssn": "[REDACTED]"}, unredacted_request={"ssn": "raw"},
    )
    store.add(unredacted)
    store.add(redacted)
    assert store.children(root_id) == [unredacted.id]


def test_redaction_upgrade_skipped_when_supersedes_id_also_differs(store):
    root_id = make_axiom(store, "root")
    make_axiom(store, "other-root")
    response = {"verified": True}
    unredacted = create_warrant(
        content=response, source_kind=SourceKind.TOOL,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        parent_ids=(root_id,),
        effect_record=EffectRecord(request={"x": "raw"}, response=response, source_name="t",
                                   redacted=False),
    )
    store.add(unredacted)
    redacted_with_supersession = dataclasses.replace(
        create_warrant(
            content=response, source_kind=SourceKind.TOOL,
            epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
            parent_ids=(root_id,),
            effect_record=EffectRecord(request={"x": "[REDACTED]"}, response=response,
                                       source_name="t", redacted=True),
        ),
        supersedes_id=root_id,
    )
    assert redacted_with_supersession.id == unredacted.id
    result = store.add(redacted_with_supersession)
    assert result.effect_record.redacted is False
    assert len(store) == 3


def test_supersede_helper_satisfies_coherence_automatically(store):
    root_id = make_axiom(store, "root")
    claim = derived("order eligible", root_id)
    store.add(claim)
    correction = supersede(
        store, target_id=claim.id, content={"claim": "order already refunded"},
        source_kind=SourceKind.TOOL, epistemic=EpistemicClass.VERIFIED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="check status", response="already refunded"),
    )
    assert correction.supersedes_id == claim.id
    assert store.is_superseded(claim.id)
    assert store.direct_superseders(claim.id) == [correction.id]


def test_incoherent_supersession_is_rejected(store):
    a_id = make_axiom(store, "branch A root")
    b_id = make_axiom(store, "branch B root")
    unrelated = create_warrant(
        content={"claim": "supersedes an unrelated branch"}, source_kind=SourceKind.DERIVED,
        epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        parent_ids=(a_id,), supersedes_id=b_id,
    )
    with pytest.raises(IncoherentSupersessionError):
        store.add(unrelated)


def test_ancestors_transitive_closure(store):
    root_id = make_axiom(store, "root")
    mid = store.add(derived("mid", root_id))
    leaf = store.add(derived("leaf", mid.id))
    assert store.ancestors(leaf.id) == {mid.id, root_id}
    assert store.ancestors("not-stored") == set()


def test_get_missing_id_raises_key_error(store):
    with pytest.raises(KeyError):
        store.get("does-not-exist")


def test_all_preserves_insertion_order(store):
    ids = [make_axiom(store, f"claim-{i}") for i in range(5)]
    assert [w.id for w in store.all()] == ids


def test_a_warrant_comes_back_exactly_as_it_went_in(store):
    root_id = make_axiom(store, "root")
    w = create_warrant(
        content={"status": "shipped", "items": [1, 2.5, None, {"sku": "A"}], "note": "naïve – ok"},
        source_kind=SourceKind.TOOL, epistemic=EpistemicClass.INFERRED,
        reversibility=ReversibilityClass.COMPENSABLE, parent_ids=(root_id,),
        effect_record=EffectRecord(request={"order_id": "4471"}, response={"status": "shipped"},
                                   source_name="lookup_order", redacted=True),
        origin=Origin(org_id="acme", role_id="refunds", agent_id="agent-7", run_id="r1"),
    )
    store.add(w)
    assert store.get(w.id) == w


def test_children_is_the_inverse_of_parent_ids(store):
    root_id = make_axiom(store, "root")
    child_a = store.add(derived("a", root_id))
    child_b = store.add(derived("b", root_id))
    assert store.children(root_id) == [child_a.id, child_b.id]
    assert store.children(child_a.id) == []


def test_descendants_transitive_closure_matches_ancestors_in_reverse(store):
    root_id = make_axiom(store, "root")
    mid = store.add(derived("mid", root_id))
    leaf = store.add(derived("leaf", mid.id))
    assert store.descendants(root_id) == {mid.id, leaf.id}
    assert root_id in store.ancestors(leaf.id)


def test_diamond_dependency_children_and_descendants(store):
    root_id = make_axiom(store, "root")
    left = store.add(derived("left", root_id))
    right = store.add(derived("right", root_id))
    joined = store.add(derived("joined", left.id, right.id))
    assert set(store.children(root_id)) == {left.id, right.id}
    assert store.descendants(root_id) == {left.id, right.id, joined.id}
    assert store.ancestors(joined.id) == {left.id, right.id, root_id}


def test_frontier_obligations_and_sessions_work_on_it_unmodified(store):
    @oracle
    def infer_intent(ticket):
        return {"intent": "refund_request", "order_id": ticket["order_id"]}

    @tool
    def lookup_order(order_id):
        return {"status": "shipped"}

    @derive
    def eligibility(order):
        return {"eligible": order["status"] == "shipped"}

    @irreversible
    @derive
    def refund_action(elig):
        return {"action": "refund"} if elig["eligible"] else None

    with SevenboxSession(store=store) as session:
        ticket = session.axiom({"order_id": "4471"})
        elig = eligibility(lookup_order(infer_intent(ticket)["order_id"]))
        action = refund_action(elig)
    assert action.value == {"action": "refund"}
    assert len(compute_frontier(store).live) == 5

    correction = supersede(
        store, target_id=elig.warrant_id, content={"eligible": False},
        source_kind=SourceKind.TOOL, epistemic=EpistemicClass.VERIFIED,
        reversibility=ReversibilityClass.PURE,
        effect_record=EffectRecord(request="re-check", response="already refunded"),
    )
    assert correction.id in {w.id for w in compute_frontier(store).live}
    (obligation,) = find_transitive_obligations(store)
    assert obligation.irreversible.id == action.warrant_id


# --- Postgres-only basics -------------------------------------------------------

def test_records_survive_a_new_connection(pg_conninfo):
    with PostgresWarrantStore(pg_conninfo) as first:
        assert first.is_persistent is True
        root_id = make_axiom(first, "root")
        child = first.add(derived("child", root_id))
    with PostgresWarrantStore(pg_conninfo) as second:
        assert len(second) == 2
        assert second.get(child.id) == child
        assert second.children(root_id) == [child.id]


def test_age_of_is_measured_by_the_database(pg_conninfo):
    with PostgresWarrantStore(pg_conninfo) as s:
        root_id = make_axiom(s, "root")
        age = s.age_of(root_id)
        assert timedelta(0) <= age < timedelta(seconds=30)
        assert s.age_of("not-stored") is None


def test_the_same_warrant_added_by_many_processes_at_once_is_stored_once(pg_conninfo):
    with PostgresWarrantStore(pg_conninfo) as s:
        root_id = make_axiom(s, "root")
    n = 8
    barrier = threading.Barrier(n)
    errors = []

    def writer():
        with PostgresWarrantStore(pg_conninfo) as own:
            w = derived("identical", root_id)
            barrier.wait(timeout=10)
            try:
                own.add(w)
            except Exception as exc:  # pragma: no cover -- fails the asserts below
                errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    with PostgresWarrantStore(pg_conninfo) as s:
        assert len(s) == 2
        assert len(s.children(root_id)) == 1


# --- 2. A rescheduled pod -------------------------------------------------------

HARNESS = os.path.join(os.path.dirname(__file__), "fixtures", "durable_crash_harness.py")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_phase(case, name, workdir, conninfo=None):
    # UTF-8 both ways; see child() in test_durable_in_agent_tools.py.
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=REPO, PYTHONIOENCODING="utf-8")
    env.pop("CRASH_BEFORE_EXTERNAL_CALL", None)
    env.pop("SEVENBOX_TEST_STORE_CONNINFO", None)
    if conninfo:
        env["SEVENBOX_TEST_STORE_CONNINFO"] = conninfo
    proc = subprocess.run(
        [sys.executable, HARNESS, case, name, str(workdir)],
        capture_output=True, encoding="utf-8", errors="replace", env=env,
    )
    reports = {}
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            reports[r["label"]] = r
    return proc.returncode, reports, proc.stdout, proc.stderr


def lose_the_pods_disk(workdir):
    """Everything the pod kept locally is gone. The ledger stands in for the
    external system (the payment provider), which isn't on the pod."""
    for name in os.listdir(workdir):
        if name != "external_ledger.jsonl":
            os.remove(os.path.join(workdir, name))


def test_a_rescheduled_pod_with_an_empty_disk_finds_the_attempt(tmp_path, pg_conninfo):
    rc, _, out, err = run_phase("d1", "crash", tmp_path, pg_conninfo)
    assert rc == 17 and "UNREACHABLE" not in out, err   # died after the refund went out
    lose_the_pods_disk(tmp_path)

    rc, r, _, err = run_phase("d1", "restart", tmp_path, pg_conninfo)
    assert rc == 0, err
    assert "attempted earlier and its outcome is unknown" in r["d1/re-run before recover"]["refusal"]
    final = r["d1/final"]
    assert final["external_refunds"] == 1
    assert ["refund_order", "confirmed"] in [
        [name.rsplit(".", 1)[-1], state] for name, state in final["operations"]
    ]


def test_with_sqlite_the_same_pod_loss_refunds_twice(tmp_path):
    """The gap PostgresWarrantStore closes, pinned: with the record in a local
    file, a pod that comes back without its disk refunds again. The second
    refund carries the same idempotency key as the first, which is why a
    target that deduplicates by key (inside its window) would still only
    refund once, and one that doesn't refunds twice."""
    rc, _, out, err = run_phase("d1", "crash", tmp_path)
    assert rc == 17 and "UNREACHABLE" not in out, err
    lose_the_pods_disk(tmp_path)

    rc, r, _, err = run_phase("d1", "restart", tmp_path)
    assert rc == 0, err
    assert r["d1/re-run before recover"]["refusal"] is None
    final = r["d1/final"]
    assert final["external_refunds"] == 2
    first_key, second_key = final["ledger_keys"]
    assert first_key == second_key


# --- 3. Workers sharing one store -----------------------------------------------

REFUND = "make_refund.<locals>.issue_refund"


@derive
def approve(ticket):
    return {"order_id": ticket["order_id"], "amount": 50}


def make_refund(calls, *, hold=None):
    """`hold`, if given, is called inside the call by the worker named pod-a,
    before the refund is recorded as sent: the call is in flight while it
    runs."""
    @irreversible
    @tool(durable=True, identity=["order_id", "amount"])
    def issue_refund(order_id, amount):
        if hold is not None and threading.current_thread().name == "pod-a":
            hold()
        calls.append((threading.current_thread().name, current_operation_id()))
        return {"refunded": order_id, "amount": amount}
    return issue_refund


def refund_once(store, issue_refund, ticket_extra=None):
    """One worker's attempt: returns "called" or the refusal message."""
    try:
        with SevenboxSession(store=store) as session:
            decision = approve(session.axiom({"order_id": "4471", **(ticket_extra or {})}))
            issue_refund(decision["order_id"], decision["amount"])
        return "called"
    except OperationAttemptedError as exc:
        return str(exc)


def not_found_reconciler():
    return {REFUND: Reconciler(REFUND, lambda op, req: NotFound(), timedelta(hours=24), False)}


@pytest.fixture
def without_claims(monkeypatch):
    """The store with its claims switched off: what any shared store without
    them does. Its intent lookup goes too, and so does reading one
    operation's records, since both start from the intent claim; the engine
    then finds intents and an operation's state by reading every record."""
    monkeypatch.setattr(postgres_store, "_claim", lambda warrant: None)
    monkeypatch.setattr(postgres_store, "_settled_attempt", lambda warrant: None)
    monkeypatch.delattr(PostgresWarrantStore, "find_durable_intent")
    monkeypatch.delattr(PostgresWarrantStore, "durable_operation_records")


def reads_then_waits(on_first_read):
    """A PostgresWarrantStore that calls `on_first_read` right after its first
    read, whichever read begin_operation() makes first: the intent lookup
    (find_durable_intent, warrant-core 0.2.2) or, on a store without it,
    reading every record. Holding every worker there is what makes them all
    see "not started" before any of them writes."""

    class ReadsThenWaits(PostgresWarrantStore):
        waited = False

        def _first_read(self):
            if not self.waited:
                self.waited = True
                on_first_read()

        def all(self):
            rows = super().all()
            self._first_read()
            return rows

    if hasattr(PostgresWarrantStore, "find_durable_intent"):
        def find_durable_intent(self, operation_id):
            found = PostgresWarrantStore.find_durable_intent(self, operation_id)
            self._first_read()
            return found
        ReadsThenWaits.find_durable_intent = find_durable_intent
    return ReadsThenWaits


def race(conninfo, *, workers=2, stagger=0.0, distinct_reads=False):
    """`workers` workers, each with its own store, start the same refund. Each
    one reads the store (find_intent) and then waits until all of them have
    read before writing anything; pod-b then waits `stagger` seconds more."""
    calls = []
    issue_refund = make_refund(calls)
    barrier = threading.Barrier(workers)
    outcomes = {}
    held = []

    def hold():
        held.append(threading.current_thread().name)
        barrier.wait(timeout=10)
        if threading.current_thread().name == "pod-b":
            threading.Event().wait(stagger)

    ReadsThenWaits = reads_then_waits(hold)

    def worker():
        name = threading.current_thread().name
        with ReadsThenWaits(conninfo) as s:
            extra = {"read_by": name} if distinct_reads else None
            outcomes[name] = refund_once(s, issue_refund, extra)

    names = ["pod-a", "pod-b"] + [f"pod-{i}" for i in range(2, workers)]
    threads = [threading.Thread(target=worker, name=n) for n in names[:workers]]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(held) == workers, held   # every worker read before any wrote
    return calls, outcomes


@pytest.mark.parametrize("stagger", [0.0, 0.3])
def test_without_claims_two_workers_starting_the_same_refund_both_send_it(
    pg_conninfo, without_claims, stagger
):
    calls, outcomes = race(pg_conninfo, stagger=stagger)
    assert len(calls) == 2
    assert set(outcomes.values()) == {"called"}


@pytest.mark.parametrize("stagger", [0.0, 0.3])
def test_two_workers_starting_the_same_refund_send_it_once(pg_conninfo, stagger):
    calls, outcomes = race(pg_conninfo, stagger=stagger)
    assert len(calls) == 1
    refusals = [o for o in outcomes.values() if o != "called"]
    assert len(refusals) == 1
    assert "Another process is already running this operation" in refusals[0]
    with PostgresWarrantStore(pg_conninfo) as s:
        (operation,) = find_operations(s)
        assert operation.state == OperationState.CONFIRMED
        assert len(operation.attempts) == 1


def test_without_claims_workers_that_read_the_order_separately_both_send_it(
    pg_conninfo, without_claims
):
    calls, _ = race(pg_conninfo, distinct_reads=True)
    assert len(calls) == 2
    with PostgresWarrantStore(pg_conninfo) as s:
        # Two Intents for one operation_id: the second worker's record says
        # it was never attempted before.
        assert len(find_operations(s)) == 2


def test_workers_that_read_the_order_separately_send_it_once(pg_conninfo):
    """Each worker's decision is a different Warrant (it carries who read it),
    so their Intents differ, but the identity values are the same and so is
    the operation_id. The second Intent is refused."""
    calls, outcomes = race(pg_conninfo, distinct_reads=True)
    assert len(calls) == 1
    assert sum(o == "called" for o in outcomes.values()) == 1
    with PostgresWarrantStore(pg_conninfo) as s:
        assert len(find_operations(s)) == 1


def test_six_workers_starting_the_same_refund_send_it_once(pg_conninfo):
    calls, outcomes = race(pg_conninfo, workers=6)
    assert len(calls) == 1
    assert sum(o == "called" for o in outcomes.values()) == 1


def resume_race(conninfo):
    """The race a reader asked about: a worker died before paying, two others
    resume, and both have already heard "never happened" and read that the
    refund can be tried again before either one writes its retry."""
    calls, outcomes, barrier = [], {}, threading.Barrier(2)

    def dies():
        raise KeyboardInterrupt   # not an outcome: the attempt stays unknown

    first = make_refund(calls, hold=dies)

    def die():
        with PostgresWarrantStore(conninfo) as s:
            with contextlib.suppress(KeyboardInterrupt):
                refund_once(s, first)
            with SevenboxSession(store=s) as session:
                (status,) = session.recover(reconcilers=not_found_reconciler())
                assert status.state == OperationState.CONFIRMED_ABSENT

    dead = threading.Thread(target=die, name="pod-a")
    dead.start(), dead.join()
    assert calls == []

    class HeldBeforeRetrying(PostgresWarrantStore):
        def add(self, warrant):
            if "durable_retry" in warrant.content:
                barrier.wait(timeout=20)
            return super().add(warrant)

    issue_refund = make_refund(calls)

    def worker():
        with HeldBeforeRetrying(conninfo) as s:
            outcomes[threading.current_thread().name] = refund_once(s, issue_refund)

    threads = [threading.Thread(target=worker, name=n) for n in ("pod-b", "pod-c")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return calls, outcomes


def test_without_claims_two_workers_resuming_the_same_refund_both_send_it(pg_conninfo, without_claims):
    calls, outcomes = resume_race(pg_conninfo)
    assert len(calls) == 2
    assert set(outcomes.values()) == {"called"}


def test_two_workers_resuming_the_same_refund_send_it_once(pg_conninfo):
    calls, outcomes = resume_race(pg_conninfo)
    assert len(calls) == 1
    (refusal,) = [o for o in outcomes.values() if o != "called"]
    assert "Another process is already running this operation" in refusal
    with PostgresWarrantStore(pg_conninfo) as s:
        (operation,) = find_operations(s)
        assert operation.state == OperationState.CONFIRMED
        assert len(operation.attempts) == 2   # the one that died, and one retry


def test_two_workers_whose_clocks_read_the_same_instant_send_it_once(pg_conninfo):
    """The six-worker race above failed now and then on Windows, with two or
    three refunds and a single clock record: workers released together read
    the same instant (the clock moves in steps of about a millisecond), wrote
    byte-identical clocks, so the same content-addressed Warrant, and add()
    took the second as the idempotent re-add of the first. Here both workers
    are given the same instant on purpose. warrant-core 0.2.1 makes every
    clock distinct, so the claim refuses the second."""
    from warrant_core.durable import OperationAttempt, begin_operation, build_intent

    same_instant = datetime(2026, 12, 20, 5, 51, 45, 473636, tzinfo=timezone.utc)
    with PostgresWarrantStore(pg_conninfo) as s:
        decision = s.add(create_warrant(
            content={"order_id": "4471", "amount": 50}, source_kind=SourceKind.AXIOM,
            epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        ))
    intent = build_intent(
        operation="issue_refund", identity={"order_id": "4471", "amount": 50},
        identity_parent_ids=(), call_parent_ids=(decision.id,),
        source_kind=SourceKind.TOOL, reversibility=ReversibilityClass.IRREVERSIBLE,
    )
    barrier = threading.Barrier(2)
    results = {}
    held = []

    def hold():   # both read "not started" before either writes
        held.append(threading.current_thread().name)
        barrier.wait(timeout=10)

    ReadsThenWaits = reads_then_waits(hold)

    def worker():
        with ReadsThenWaits(pg_conninfo) as s:
            try:
                results[threading.current_thread().name] = begin_operation(
                    s, intent, request={"order_id": "4471"}, call_parent_ids=(decision.id,),
                    now=same_instant,
                )
            except OperationAttemptedError as exc:
                results[threading.current_thread().name] = exc

    threads = [threading.Thread(target=worker, name=n) for n in ("pod-a", "pod-b")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(held) == 2, held
    allowed = [r for r in results.values() if isinstance(r, OperationAttempt)]
    refused = [r for r in results.values() if isinstance(r, OperationAttemptedError)]
    assert len(allowed) == 1 and len(refused) == 1, results


def in_flight_scenario(conninfo, recover_kwargs):
    """pod-a's refund is in flight (its clock is written, the call hasn't
    returned) while another worker runs recover() and then the same refund."""
    calls = []
    in_flight, release = threading.Event(), threading.Event()

    def hold():
        in_flight.set()
        release.wait(timeout=10)

    issue_refund = make_refund(calls, hold=hold)

    def pod_a():
        with PostgresWarrantStore(conninfo) as s:
            refund_once(s, issue_refund)

    a = threading.Thread(target=pod_a, name="pod-a")
    a.start()
    assert in_flight.wait(timeout=10)
    with PostgresWarrantStore(conninfo) as s:
        with SevenboxSession(store=s) as session:
            session.recover(not_found_reconciler(), **recover_kwargs)
        other = refund_once(s, issue_refund)
    release.set()
    a.join()
    with PostgresWarrantStore(conninfo) as s:
        (operation,) = find_operations(s)
    return calls, other, operation


def test_without_older_than_recover_turns_a_call_in_flight_into_a_second_refund(pg_conninfo):
    calls, other, operation = in_flight_scenario(pg_conninfo, {})
    assert other == "called"
    assert len(calls) == 2
    # The record does show it: pod-a's outcome lands on an attempt that was
    # already reconciled as absent and retried.
    assert operation.state == OperationState.CONFLICTING


def test_recover_with_older_than_leaves_a_call_in_flight_alone(pg_conninfo):
    calls, other, operation = in_flight_scenario(pg_conninfo, {"older_than": timedelta(minutes=5)})
    assert "attempted earlier and its outcome is unknown" in other
    assert len(calls) == 1
    assert operation.state == OperationState.CONFIRMED


def clock_pending_scenario(conninfo, recover_kwargs, *, release_during_reconcile=False):
    """pod-a has written its Intent and is about to write its clock when
    another worker runs recover() and then the same refund. With
    `release_during_reconcile`, pod-a writes its clock and starts its call
    while the reconciler is asking the target."""
    calls = []
    intent_written, release_clock = threading.Event(), threading.Event()
    in_flight, release_call = threading.Event(), threading.Event()
    a_outcome = {}

    class PausesBeforeTheClock(PostgresWarrantStore):
        def add(self, warrant):
            if postgres_store._durable_record(warrant, ATTEMPT_KEY) is not None:
                intent_written.set()
                release_clock.wait(timeout=10)
            return super().add(warrant)

    def hold():
        in_flight.set()
        release_call.wait(timeout=10)

    issue_refund = make_refund(calls, hold=hold)

    def pod_a():
        with PausesBeforeTheClock(conninfo) as s:
            a_outcome["pod-a"] = refund_once(s, issue_refund)

    reconcilers = not_found_reconciler()
    if release_during_reconcile:
        def target_says_not_found(op, req):
            release_clock.set()                 # pod-a writes its clock...
            assert in_flight.wait(timeout=10)   # ...and its call is now out
            return NotFound()
        reconcilers = {REFUND: Reconciler(REFUND, target_says_not_found, timedelta(hours=24), False)}

    a = threading.Thread(target=pod_a, name="pod-a")
    a.start()
    assert intent_written.wait(timeout=10)
    with PostgresWarrantStore(conninfo) as s:
        with SevenboxSession(store=s) as session:
            (after_recover,) = session.recover(reconcilers, **recover_kwargs)
        other = refund_once(s, issue_refund)
    release_clock.set()
    release_call.set()
    a.join()
    with PostgresWarrantStore(conninfo) as s:
        (operation,) = find_operations(s)
    return calls, a_outcome["pod-a"], other, after_recover, operation


def test_without_claims_or_older_than_reconciling_before_the_clock_sends_it_twice(
    pg_conninfo, without_claims
):
    calls, a, other, _, operation = clock_pending_scenario(pg_conninfo, {})
    assert (a, other) == ("called", "called")
    assert len(calls) == 2
    assert operation.state == OperationState.CONFLICTING


def test_older_than_covers_an_attempt_whose_clock_isnt_written_yet(pg_conninfo):
    """There's no clock to date this attempt by, so its age comes from when
    the store recorded the attempt itself (age_of)."""
    calls, a, other, after_recover, operation = clock_pending_scenario(
        pg_conninfo, {"older_than": timedelta(minutes=5)}
    )
    assert after_recover.state == OperationState.ATTEMPTED   # left alone
    assert "attempted earlier and its outcome is unknown" in other
    assert a == "called"
    assert len(calls) == 1
    assert operation.state == OperationState.CONFIRMED


def test_without_older_than_a_clock_after_the_reconciliation_is_refused(pg_conninfo):
    """The reconciliation recorded the attempt as never made and took its
    claim, so pod-a's clock is refused and its call doesn't go out. The other
    worker's retry is the one refund."""
    calls, a, other, after_recover, operation = clock_pending_scenario(pg_conninfo, {})
    assert after_recover.state == OperationState.CONFIRMED_ABSENT
    assert other == "called"
    assert "reconciled this attempt before its call started" in a
    assert [name for name, _ in calls] == ["MainThread"]
    assert operation.state == OperationState.CONFIRMED
    assert len(operation.attempts) == 2


def test_a_clock_written_while_the_reconciler_runs_means_nothing_is_recorded(pg_conninfo):
    calls, a, other, after_recover, operation = clock_pending_scenario(
        pg_conninfo, {}, release_during_reconcile=True
    )
    assert after_recover.state == OperationState.ATTEMPTED
    assert after_recover.attempt_clock is not None
    assert "attempted earlier and its outcome is unknown" in other
    assert a == "called"
    assert len(calls) == 1
    assert operation.state == OperationState.CONFIRMED
