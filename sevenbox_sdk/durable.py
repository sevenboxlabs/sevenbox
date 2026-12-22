# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""
The SDK side of durable operations -- thin on purpose. Every rule (what an
operation_id is, which states exist, when a NotFound can be trusted) lives in
warrant_core.durable; this module only adds what an application needs to
reach those rules from decorated code:

    current_operation_id()  -- inside a durable call, the id to send to the
                               target system as its idempotency key
    @reconciler(...)        -- how to ask the target system whether an
                               attempted operation happened

    @irreversible
    @tool(durable=True, identity=["order_id", "amount"])
    def issue_refund(order_id, amount, requested_at):
        return payments.refund(order_id, amount,
                               idempotency_key=current_operation_id())

    @reconciler(issue_refund, idempotency_window=timedelta(hours=24))
    def check_refund(operation_id, request):
        found = payments.find_by_idempotency_key(operation_id)
        return Found(found) if found else NotFound()

After a crash, `session.recover()` runs the registered reconciler for every
attempted operation before anything is tried again.

A reconciler returns Found(response), NotFound() or Unknown(reason) when the
target system answered. If it can't reach the target at all, it should raise:
nothing is recorded, the operation stays attempted, and recover() can run
again later. Unknown is for an answer that doesn't settle the question; it
leaves the operation for a person to resolve.

`idempotency_window` is how long the target system remembers a key (24 hours
for Stripe). Outside it, a NotFound from a reconciler that isn't
`authoritative` is treated as Unknown: the key having expired is not proof
the operation never happened. Mark a reconciler authoritative only when it
reads the target system's own record of what happened, not a key cache.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable, Dict, Optional

from warrant_core import ReconcileResult

_current_operation_id: ContextVar[Optional[str]] = ContextVar(
    "sevenbox_operation_id", default=None
)

# operation name -> Reconciler. Module-level, like the decorated functions
# themselves: a reconciler is registered once, at import time, next to the
# operation it checks.
_RECONCILERS: Dict[str, "Reconciler"] = {}


def current_operation_id() -> str:
    """The operation_id of the durable call currently running -- stable across
    retries and processes, so it's the right idempotency key for the target
    system. Only valid inside a durable call."""
    operation_id = _current_operation_id.get()
    if operation_id is None:
        raise RuntimeError(
            "current_operation_id() is only available inside a durable call "
            "(@tool(durable=True, identity=...) and friends)."
        )
    return operation_id


@dataclass(frozen=True)
class Reconciler:
    operation: str
    fn: Callable[[str, Any], ReconcileResult]
    idempotency_window: Optional[timedelta]
    authoritative: bool

    def __call__(self, operation_id: str, request: Any) -> ReconcileResult:
        return self.fn(operation_id, request)


def reconciler(
    target: Any,
    *,
    idempotency_window: Optional[timedelta] = None,
    authoritative: bool = False,
):
    """Register how to check whether an attempted durable operation happened.

    `target` is the durable function itself, or its name. The decorated
    function is called as fn(operation_id, request) -- `request` is the
    call's recorded {"args", "kwargs"} (after its redaction policy), or None
    if the attempt never got as far as recording it."""
    if isinstance(target, str):
        operation = target
    elif getattr(target, "durable", False):
        operation = target.name
    else:
        raise TypeError(
            "@reconciler takes a durable function (@tool(durable=True, identity=...)) "
            "or its name."
        )
    if not authoritative and idempotency_window is None:
        raise ValueError(
            f"@reconciler for {operation} needs idempotency_window=, e.g. "
            f"timedelta(hours=24): a NotFound only means something while the target "
            f"system still remembers the idempotency key. If this reconciler reads "
            f"the target's own record of what happened, pass authoritative=True."
        )

    def wrap(fn: Callable[[str, Any], ReconcileResult]) -> Reconciler:
        registered = Reconciler(operation, fn, idempotency_window, authoritative)
        _RECONCILERS[operation] = registered
        return registered
    return wrap


def registered_reconciler(operation: str) -> Optional[Reconciler]:
    return _RECONCILERS.get(operation)


class RecoverError(Exception):
    """Raised by recover() after the whole pass, when at least one reconciler
    raised. Those operations were left attempted, nothing recorded for them,
    and every other operation was still reconciled.

    `failed` maps operation_id to the exception its reconciler raised.
    `results` is what recover() would have returned: the status of every
    operation that wasn't confirmed before the call, the failed ones still
    attempted. The first exception is also chained as __cause__."""

    def __init__(self, failed: Dict[str, Exception], results: list, operations: Dict[str, str]) -> None:
        self.failed = dict(failed)
        self.results = list(results)
        lines = [
            f"  {operations.get(op_id, '?')} {op_id[:12]}: {type(exc).__name__}: {exc}"
            for op_id, exc in self.failed.items()
        ]
        super().__init__(
            f"recover() couldn't check {len(self.failed)} operation(s): their reconciler "
            f"raised. They're still attempted and nothing was recorded for them; the rest "
            f"of the pass went ahead. Run recover() again once the target system can be "
            f"reached.\n"
            + "\n".join(lines)
        )
