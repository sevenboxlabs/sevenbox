# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""
The decorator surface. This is the entire public vocabulary an application
developer needs:

    @derive        -- pure function of its Traced inputs
    @oracle        -- calls an LLM (or anything else non-deterministic you're
                       willing to call "the model")
    @tool          -- calls an external system (HTTP, DB, ...)
    @human         -- takes human input
    @irreversible  -- modifier: this call's effect can't be undone, only compensated
    @compensable   -- modifier: this call's effect can be undone by an explicit compensation

Every one of these returns a _SevenboxFunction, a callable that:
  - requires an active SevenboxSession (raises a clear error otherwise)
  - reads parent_ids from whichever of its arguments are Traced
  - in live mode, calls the wrapped function directly
  - in replay mode (for oracle/tool/human), never calls the wrapped function --
    looks the cached response up via session.replay_lookup() instead
  - wraps the result as a new Warrant and returns it as a new Traced
  - returns plain None (not a Traced) if the wrapped function returns None,
    which application code can use for ordinary Python control flow
    (`if action: ...`) instead of anything graph-shaped

Effectful decorators (@oracle/@tool/@human) also accept `durable=True` with
`identity=[...]`: the intent is recorded before the call, so a crash between
the call and its record can be reconciled instead of repeated -- see
sevenbox_sdk.durable and warrant_core.durable. Opt-in; without it a call
behaves exactly as before.

Every decorator also accepts `redaction=RedactionPolicy(...)` (warrant_core),
applied to the EffectRecord this call produces. Optional, defaults to None --
existing code that never passes it is byte-for-byte unaffected. Fault recovery
is deliberately NOT built into this layer -- see warrant_runtime.failures for
why that's scoped to the Runtime specifically.
"""
from __future__ import annotations

import dataclasses
import inspect
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from warrant_core import (
    EffectRecord,
    EpistemicClass,
    OperationStatus,
    Origin,
    RedactionPolicy,
    ReversibilityClass,
    SourceKind,
    apply_redaction,
    begin_operation,
    build_intent,
    create_warrant,
    outcome_value,
    record_outcome,
    replay_operation,
)
from warrant_core import PURE_SOURCE_KINDS

from .durable import _current_operation_id
from .session import require_session
from .traced import Traced, collect_parent_ids, unwrap_args, unwrap_kwargs, unwrap_one

Identity = Union[Sequence[str], Callable[..., Mapping[str, Any]]]


@dataclasses.dataclass(frozen=True)
class _SevenboxFunction:
    fn: Callable
    source_kind: SourceKind
    epistemic: EpistemicClass
    reversibility: ReversibilityClass
    name: str
    redaction: Optional[RedactionPolicy] = None
    origin: Optional[Origin] = None
    durable: bool = False
    identity: Optional[Identity] = None
    identity_provenance: bool = False

    def __call__(self, *args: Any, **kwargs: Any) -> Optional[Traced]:
        session = require_session()
        parent_ids = collect_parent_ids(args, kwargs)
        raw_args = unwrap_args(args)
        raw_kwargs = unwrap_kwargs(kwargs)
        # Per-call origin overrides the session default, which overrides None
        # -- same precedence as session.axiom()'s own origin parameter.
        effective_origin = self.origin if self.origin is not None else session.origin

        if self.durable:
            return self._call_durable(
                session, args, kwargs, parent_ids, raw_args, raw_kwargs, effective_origin
            )

        if self.source_kind in PURE_SOURCE_KINDS:
            result = self.fn(*raw_args, **raw_kwargs)
            if result is None:
                return None
            w = create_warrant(
                content=result, source_kind=self.source_kind,
                epistemic=self.epistemic, reversibility=self.reversibility,
                parent_ids=parent_ids, origin=effective_origin,
            )
        else:
            request = {"args": raw_args, "kwargs": raw_kwargs}
            if session.mode == "live":
                result = self.fn(*raw_args, **raw_kwargs)
                if result is None:
                    return None
                raw_response = result
            else:
                cached = session.replay_lookup(self.name, parent_ids)
                result = cached.content
                raw_response = cached.raw
            w = create_warrant(
                content=result, source_kind=self.source_kind,
                epistemic=self.epistemic, reversibility=self.reversibility,
                parent_ids=parent_ids, origin=effective_origin,
                effect_record=EffectRecord(
                    request=apply_redaction(request, self.redaction),
                    response=apply_redaction(raw_response, self.redaction),
                    source_name=self.name,
                    redacted=self.redaction is not None,
                ),
            )

        session.store.add(w)
        return Traced(result, w.id)

    def _identity_values(self, args: tuple, kwargs: dict) -> Mapping[str, Any]:
        # Traced values are kept as-is here: the intent cites their Warrants,
        # and with identity_provenance=True their ids also count toward the
        # operation_id. Nothing outside the identity does, by any path.
        if callable(self.identity):
            values = self.identity(*args, **kwargs)
            if not isinstance(values, Mapping):
                raise TypeError(
                    f"identity= for {self.name} must return a dict of the fields that "
                    f"make the operation unique; got {type(values).__name__}."
                )
            return values
        bound = inspect.signature(self.fn).bind(*args, **kwargs)
        bound.apply_defaults()
        return {name: bound.arguments[name] for name in self.identity}

    def _call_durable(
        self, session, args, kwargs, parent_ids, raw_args, raw_kwargs, origin,
    ) -> Optional[Traced]:
        identity_values = self._identity_values(args, kwargs)
        intent = build_intent(
            operation=self.name,
            identity={k: unwrap_one(v) for k, v in identity_values.items()},
            identity_parent_ids=[
                v.warrant_id for v in identity_values.values() if isinstance(v, Traced)
            ],
            call_parent_ids=parent_ids,
            source_kind=self.source_kind, reversibility=self.reversibility,
            count_provenance=self.identity_provenance, origin=origin,
        )
        if session.mode == "replay":
            return _traced_outcome(replay_operation(
                session.replay_from, session.store, intent.content["durable_intent"]["operation_id"]
            ))

        request = {"args": raw_args, "kwargs": raw_kwargs}
        begun = begin_operation(
            session.store, intent, request=request, call_parent_ids=parent_ids,
            redaction=self.redaction,
        )
        if isinstance(begun, OperationStatus):
            return _traced_outcome(begun)  # already confirmed: never call again

        token = _current_operation_id.set(begun.operation_id)
        try:
            result = self.fn(*raw_args, **raw_kwargs)
        finally:
            _current_operation_id.reset(token)
        w = record_outcome(
            session.store, begun, operation=self.name, content=result,
            request=request, response=result, source_kind=self.source_kind,
            epistemic=self.epistemic, reversibility=self.reversibility,
            redaction=self.redaction, origin=origin,
        )
        return None if result is None else Traced(result, w.id)

    def with_reversibility(self, reversibility: ReversibilityClass) -> "_SevenboxFunction":
        return dataclasses.replace(self, reversibility=reversibility)


def _traced_outcome(status: OperationStatus) -> Optional[Traced]:
    value = outcome_value(status)
    return None if value is None else Traced(value, status.outcome.id)


def _check_durable(
    f: Callable, source_kind: SourceKind, durable: bool, identity, identity_provenance: bool,
) -> None:
    name = f.__qualname__
    if not durable:
        if identity is not None or identity_provenance:
            raise ValueError(
                f"identity= and identity_provenance= only apply to durable calls; pass "
                f"durable=True to {name} as well, or drop them."
            )
        return
    if source_kind in PURE_SOURCE_KINDS:
        raise ValueError(
            f"{name} can't be durable: @derive is a pure function with no external "
            f"outcome to make durable. Use durable=True on @tool/@oracle/@human."
        )
    if identity is None:
        raise ValueError(
            f"durable=True on {name} needs identity=: choose the arguments that make "
            f"one operation different from another, for example identity=[\"order_id\"]. "
            f"Two calls with the same identity are treated as the same operation and "
            f"the second one won't run, so leaving out a field that tells two "
            f"legitimate operations apart would block the second one, and including "
            f"a volatile field (a timestamp, a request id) would stop real duplicates "
            f"from being caught. identity= also accepts a function of the call's "
            f"arguments that returns a dict."
        )
    if callable(identity):
        return
    if isinstance(identity, str) or not identity:
        raise ValueError(
            f"identity= on {name} must be a non-empty list of argument names, or a "
            f"function returning a dict; got {identity!r}."
        )
    params = inspect.signature(f).parameters
    unknown = [n for n in identity if n not in params]
    if unknown:
        raise ValueError(
            f"identity= on {name} names {unknown}, which aren't arguments of "
            f"{name}. Its arguments are {list(params)}."
        )


def _make_decorator(source_kind: SourceKind, default_epistemic: EpistemicClass):
    def decorator(
        fn=None, *, epistemic: EpistemicClass = default_epistemic,
        reversibility: ReversibilityClass = ReversibilityClass.PURE,
        redaction: Optional[RedactionPolicy] = None,
        origin: Optional[Origin] = None,
        durable: bool = False,
        identity: Optional[Identity] = None,
        identity_provenance: bool = False,
    ):
        def wrap(f: Callable) -> _SevenboxFunction:
            _check_durable(f, source_kind, durable, identity, identity_provenance)
            if identity is not None and not callable(identity):
                frozen_identity = tuple(identity)
            else:
                frozen_identity = identity
            return _SevenboxFunction(
                f, source_kind, epistemic, reversibility, f.__qualname__, redaction, origin,
                durable, frozen_identity, identity_provenance,
            )
        return wrap(fn) if fn is not None else wrap
    return decorator


derive = _make_decorator(SourceKind.DERIVED, EpistemicClass.VERIFIED)
oracle = _make_decorator(SourceKind.ORACLE, EpistemicClass.INFERRED)
tool = _make_decorator(SourceKind.TOOL, EpistemicClass.VERIFIED)
human = _make_decorator(SourceKind.HUMAN, EpistemicClass.ASSUMED)


def irreversible(sevenbox_fn: _SevenboxFunction) -> _SevenboxFunction:
    """Mark a call whose effect can't be undone, only compensated.

    Recommended for any irreversible action with financial effects (a refund,
    a payout, a transfer): make the call durable as well.

        @irreversible
        @tool(durable=True, identity=["order_id", "amount"])
        def issue_refund(order_id, amount): ...

    Without durable=True, if the process dies after the call succeeds and
    before its record is saved, nothing shows the action happened: a re-run
    performs it again, and a later correction reports nothing to compensate.
    With it, the intent is committed first, a re-run is refused until the
    attempt is reconciled with the target system, and the operation_id
    (current_operation_id()) can go to the target as its idempotency key.
    See sevenbox_sdk.durable.
    """
    if not isinstance(sevenbox_fn, _SevenboxFunction):
        raise TypeError(
            "@irreversible must wrap a @derive/@oracle/@tool/@human-decorated "
            "function, e.g.:\n  @irreversible\n  @derive\n  def refund(...): ..."
        )
    return sevenbox_fn.with_reversibility(ReversibilityClass.IRREVERSIBLE)


def compensable(sevenbox_fn: _SevenboxFunction) -> _SevenboxFunction:
    if not isinstance(sevenbox_fn, _SevenboxFunction):
        raise TypeError(
            "@compensable must wrap a @derive/@oracle/@tool/@human-decorated function."
        )
    return sevenbox_fn.with_reversibility(ReversibilityClass.COMPENSABLE)
