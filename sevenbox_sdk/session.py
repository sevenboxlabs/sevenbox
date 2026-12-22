# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""
SevenboxSession -- an ambient context that Sevenbox-decorated functions find automatically
via a contextvar, so application code never has to thread a store/executor through
every call by hand. This is the other half of "make creating Warrants almost
invisible": no explicit store parameter anywhere in application code.

    with SevenboxSession() as session:
        ticket = session.axiom({"ticket": 91})
        ...

    with SevenboxSession(replay_from=previous_session.store) as session:
        ...  # same code, no real effects are invoked

Reuses warrant_runtime.effects.ReplayEffectExecutor for replay lookups rather than
reimplementing the parent-ids matching logic -- same semantics, same documented
limitation (matching by parent_ids only), as Phase 2.
"""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Union

from warrant_core import (
    CompensationObligation,
    DischargeOutcome,
    DurableOperationError,
    EpistemicClass,
    OperationAttemptedError,
    OperationState,
    OperationStatus,
    Origin,
    ResolutionOutcome,
    ReversibilityClass,
    SourceKind,
    TransitiveCompensationObligation,
    WarrantStore,
    compute_frontier,
    create_warrant,
    discharge_obligation,
    find_operations,
    find_transitive_obligations,
    find_unknown_outcome_obligations,
    operation_status,
    reconcile_operation,
    resolve_operation,
)
from warrant_runtime import ReplayEffectExecutor

from .durable import Reconciler, RecoverError, registered_reconciler
from .traced import Traced

_current_session: ContextVar[Optional["SevenboxSession"]] = ContextVar("sevenbox_session", default=None)


def _attempt_age(store: Any, status: OperationStatus, now: datetime) -> Optional[timedelta]:
    """How old the current attempt is: by the store's own clock when it keeps
    one (age_of), anchored on the clock record or, before one is written, on
    the attempt itself; otherwise from the attempt's recorded start."""
    age_of = getattr(store, "age_of", None)
    if age_of is not None:
        anchor = status.attempt_clock.id if status.attempt_clock is not None else status.current_attempt_id
        age = age_of(anchor)
        if age is not None:
            return age
    if status.started_at is not None:
        return now - status.started_at
    return None


def require_session() -> "SevenboxSession":
    session = _current_session.get()
    if session is None:
        raise RuntimeError(
            "No active SevenboxSession. Wrap your code in `with SevenboxSession() as session:` "
            "before calling any @derive/@oracle/@tool/@human function."
        )
    return session


class SevenboxSession:
    def __init__(
        self,
        *,
        store: Optional[WarrantStore] = None,
        replay_from: Optional[WarrantStore] = None,
        origin: Optional[Origin] = None,
    ) -> None:
        self.store = store if store is not None else WarrantStore()
        self.mode = "replay" if replay_from is not None else "live"
        self.replay_from = replay_from
        self._replay_executor = (
            ReplayEffectExecutor(reference_store=replay_from) if replay_from is not None else None
        )
        # Session-wide default Origin (org/team/agent/run) -- applied to
        # every Warrant produced through this session, including via
        # session.axiom() and every @derive/@oracle/@tool/@human call, unless
        # a decorated function overrides it per-call (see decorators.py).
        # None here means "no attribution," exactly today's behavior.
        self.origin = origin
        self._token = None

    def axiom(
        self,
        content: Any,
        *,
        epistemic: EpistemicClass = EpistemicClass.VERIFIED,
        reversibility: ReversibilityClass = ReversibilityClass.PURE,
        origin: Optional[Origin] = None,
    ) -> Traced:
        w = create_warrant(
            content=content, source_kind=SourceKind.AXIOM,
            epistemic=epistemic, reversibility=reversibility,
            origin=origin if origin is not None else self.origin,
        )
        self.store.add(w)
        return Traced(content, w.id)

    def replay_lookup(self, rule_name: str, parent_ids: list):
        assert self._replay_executor is not None, "replay_lookup() called outside replay mode"
        return self._replay_executor.invoke(rule_name, parent_ids, request=None)

    def frontier(self):
        return compute_frontier(self.store)

    def obligations(self):
        """Everything owed: compensation obligations on recorded irreversible
        actions, plus -- when durable operations are in use -- obligations on
        attempted operations whose outcome is unknown and whose justification
        has since been corrected (warrant_core.UnknownOutcomeObligation).
        Those are settled by reconciling the operation (recover()), not by
        discharging."""
        return find_transitive_obligations(self.store) + find_unknown_outcome_obligations(self.store)

    def operations(self) -> List[OperationStatus]:
        """Every durable operation in this session's store, with its derived state."""
        return find_operations(self.store)

    def recover(
        self,
        reconcilers: Optional[Dict[str, Reconciler]] = None,
        *,
        now: Optional[datetime] = None,
        older_than: Optional[timedelta] = None,
    ) -> List[OperationStatus]:
        """Reconcile every attempted durable operation with its target system,
        using the reconciler registered for it (@reconciler) -- or, when
        `reconcilers` (operation name -> Reconciler) is given, only those.
        Run this after a restart, before anything is tried again.

        Returns the status of every operation that wasn't confirmed before the
        call, after reconciling. An operation with no reconciler is left
        attempted.

        A reconciler that raises couldn't reach the target, which is not an
        answer: its operation is left attempted with nothing recorded, and
        the pass goes on to the next one. Once the pass is done, if any
        reconciler raised, recover() raises RecoverError listing those
        operations (`.failed`, operation_id -> exception), with the statuses
        it would have returned in `.results`. Run recover() again later for
        them. In sevenbox 0.2.1 and earlier the first such exception stopped
        the pass and propagated as it was.

        `older_than` leaves alone every attempt younger than that, returned
        still attempted. Use it whenever several workers share a store
        (PostgresWarrantStore): an attempt that young may be another worker's
        call still in flight, and reconciling it would get NotFound and make
        the operation retryable while it's being made. Set it longer than your
        slowest call, timeouts included. An attempt's age comes from the
        store's own clock when it has one (PostgresWarrantStore.age_of), so
        it's the same for every worker and covers an attempt whose clock
        record wasn't written yet; otherwise it's `now` minus the attempt's
        start time, and an attempt with no clock record is reconciled.

        If the attempt changes while its reconciler runs (another worker
        writes its clock, or records it), nothing is recorded for it and it's
        returned as it now stands."""
        current = now or datetime.now(timezone.utc)
        results: List[OperationStatus] = []
        failed: Dict[str, Exception] = {}
        names: Dict[str, str] = {}
        for status in find_operations(self.store):
            if status.state in (OperationState.CONFIRMED, OperationState.CONFIRMED_ABSENT):
                continue
            if status.state == OperationState.ATTEMPTED:
                checker = (
                    reconcilers.get(status.operation) if reconcilers is not None
                    else registered_reconciler(status.operation)
                )
                age = _attempt_age(self.store, status, current)
                too_recent = older_than is not None and age is not None and age < older_than
                if checker is not None and not too_recent:
                    clock = status.attempt_clock
                    request = clock.effect_record.request.get("request") if clock else None
                    try:
                        answer = checker(status.operation_id, request)
                    except Exception as exc:  # reported once the pass is done
                        failed[status.operation_id] = exc
                        names[status.operation_id] = status.operation
                        results.append(status)
                        continue
                    fresh = operation_status(self.store, status.operation_id)
                    if (
                        fresh.state != OperationState.ATTEMPTED
                        or fresh.current_attempt_id != status.current_attempt_id
                        or (fresh.attempt_clock is None) != (clock is None)
                    ):
                        results.append(fresh)
                        continue
                    try:
                        status = reconcile_operation(
                            self.store, status.operation_id, answer,
                            reconciler=checker.operation,
                            idempotency_window=checker.idempotency_window,
                            authoritative=checker.authoritative, now=now,
                        )
                    except OperationAttemptedError:
                        # A shared store refused the record: another worker
                        # started this attempt in the meantime.
                        status = operation_status(self.store, status.operation_id)
            results.append(status)
        if failed:
            raise RecoverError(failed, results, names) from next(iter(failed.values()))
        return results

    def resolve_operation(
        self,
        operation_id: str,
        outcome: ResolutionOutcome,
        reason: str,
        *,
        evidence: Optional[Traced] = None,
        result: Any = None,
        source_kind: SourceKind = SourceKind.HUMAN,
        epistemic: Optional[EpistemicClass] = None,
    ) -> OperationStatus:
        """A person's decision about an unresolved or conflicting operation --
        thin wrapper over warrant_core.resolve_operation(), which holds the
        rules. Conflicting operations need warrant-core 0.2.2 or later."""
        return resolve_operation(
            self.store, operation_id, outcome, reason,
            evidence_id=evidence.warrant_id if evidence is not None else None,
            result=result, source_kind=source_kind, epistemic=epistemic,
            origin=self.origin,
        )

    def compensate(
        self,
        obligation: Union[CompensationObligation, TransitiveCompensationObligation],
        action: Callable[..., Optional[Traced]],
        *args: Any,
        reason: str,
        **kwargs: Any,
    ) -> Traced:
        """Run a durable compensating `action` and discharge `obligation` with
        its outcome as evidence. With no arguments, `action` is called with the
        decision being compensated.

        Safe to call again after a crash: once the action is confirmed, a
        second call answers from its record instead of acting twice, then
        discharges (idempotently). If the action's outcome is still unknown,
        this raises OperationAttemptedError -- run recover() first."""
        if not getattr(action, "durable", False):
            raise TypeError(
                "compensate() needs a durable action (@tool(durable=True, identity=...)): "
                "a compensating call that isn't durable can't be told apart from one "
                "that never ran if the process dies after it."
            )
        if not args and not kwargs:
            target = (
                obligation.target if isinstance(obligation, CompensationObligation)
                else obligation.irreversible
            )
            args = (Traced(target.content, target.id),)
        evidence = action(*args, **kwargs)
        if evidence is None:
            raise DurableOperationError(
                "The compensating action returned None, so there's no recorded outcome "
                "to cite as evidence. Return a value describing what it did."
            )
        return self.discharge(obligation, DischargeOutcome.COMPENSATED, reason, evidence=evidence)

    def discharge(
        self,
        obligation: Union[CompensationObligation, TransitiveCompensationObligation],
        outcome: DischargeOutcome,
        reason: str,
        evidence: Optional[Traced] = None,
        source_kind: SourceKind = SourceKind.HUMAN,
        epistemic: Optional[EpistemicClass] = None,
    ) -> Traced:
        """Thin wrapper over warrant_core.discharge_obligation() -- unwraps `evidence`
        (a Traced, the SDK's vocabulary for "a value with a Warrant id attached")
        down to the plain id the core function works with, and wraps the result
        back into a Traced the same way every other session/decorator call does.
        All the actual discharge rules (conflict checks, idempotency, what counts
        as valid evidence) live in warrant_core -- see discharge_obligation()'s own
        docstring, not duplicated here."""
        warrant = discharge_obligation(
            self.store, obligation, outcome, reason,
            evidence_id=evidence.warrant_id if evidence is not None else None,
            source_kind=source_kind, epistemic=epistemic,
        )
        return Traced(warrant.content, warrant.id)

    def __enter__(self) -> "SevenboxSession":
        self._token = _current_session.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        _current_session.reset(self._token)
        return False
