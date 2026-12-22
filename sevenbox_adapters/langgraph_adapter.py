# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""
sevenbox_adapters.langgraph_adapter -- the "sevenbox wrap" story for LangGraph.

Verified against the actual installed `langgraph==1.2.10` package, not against
training-data assumptions about its API -- LangGraph's internals move fast.

Integration surface, deliberately small:

    from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run
    from warrant_core import SourceKind, ReversibilityClass

    graph.add_node("infer_intent", sevenbox_node(infer_intent, source_kind=SourceKind.ORACLE))
    graph.add_node("lookup_order", sevenbox_node(lookup_order, source_kind=SourceKind.TOOL))
    graph.add_node("refund", sevenbox_node(refund, reversibility=ReversibilityClass.IRREVERSIBLE))

    compiled = graph.compile()

    with sevenbox_run() as krun:
        result = compiled.invoke(initial_state)
        print(krun.session.frontier().live)

Two changes to an existing LangGraph app: wrap each `add_node` call, wrap the
`.invoke()` call site in `sevenbox_run()`. Node bodies are untouched.

## Design, and its honest limitations

This is a linear-chain model: each wrapped node's output becomes a new Warrant
whose single parent is "whatever the most recently produced Warrant in this run
was." This matches the common sequential agent shape (read state -> call model ->
call tool -> update state) and is what's tested here. It does NOT correctly
attribute parallel/fan-out node execution -- if LangGraph runs two nodes
concurrently from the same state, both will be chained onto the same "latest"
pointer in whatever order they happen to execute, which is a simplification, not
a faithful causal graph of a branching run. Fixing that properly needs per-branch
state tracking, which is future work, not this slice -- flagged here rather than
silently mismodeled.

`source_kind` defaults to `SourceKind.TOOL` (effectful), not `SourceKind.DERIVED`
(pure) -- deliberately conservative. A wrapped node might secretly call an LLM
inside its body; the adapter cannot know this by inspection, and assuming "pure"
by default would silently break the confluence/replay guarantees the moment a
node does anything non-deterministic. Developers who know a node is genuinely
pure can opt in with `source_kind=SourceKind.DERIVED`.

## Durable nodes

LangGraph checkpoints after each node, not inside it. A node that dies after
its external call and before returning has no checkpoint, so resuming the
thread runs the whole node again and makes the call a second time. Verified
against langgraph 1.3.5 with langgraph-checkpoint-sqlite: a process killed
right after its refund node paid, resumed in a new process with
invoke(None, config), pays twice (tests/test_langgraph_adapter_durable.py).

    graph.add_node("refund", sevenbox_node(
        refund, reversibility=ReversibilityClass.IRREVERSIBLE,
        durable=True, identity=["refund_request_id", "order_id", "amount"],
    ))

    with sevenbox_run(store=SqliteWarrantStore("sevenbox.db")) as krun:
        compiled.invoke(None, config)

`durable=True` gives the node the same treatment as @tool(durable=True) in
sevenbox_sdk, through the same warrant_core.durable functions: the attempt is
recorded before the node body runs, current_operation_id() inside the body is
the idempotency key to send, and the result is recorded when it returns.
`identity` names the keys of the node's input state that make one operation
different from another (or is a function of the state returning a dict).
When the thread is resumed:
  - if the result was recorded, the node body doesn't run and the recorded
    result is returned to LangGraph as the node's update
  - if the outcome is unknown, the node raises OperationAttemptedError until
    `krun.session.recover()` (or SevenboxSession.recover() on the same store)
    has asked the node's @reconciler whether the call happened
  - if the target confirms it never happened, the body runs again

A durable node needs a persistent store, the same ones a durable @tool
accepts; the in-memory store is rejected. The recorded
result is what a resumed run gets back, so it has to survive a round trip
through JSON. The reconciler receives the node's input state, after
redaction, as `request`, and a Found(response) it returns is the node's
update, the dict the node would have returned.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from warrant_core import (
    EpistemicClass,
    OperationStatus,
    Origin,
    RedactionPolicy,
    ReversibilityClass,
    SourceKind,
    WarrantStore,
    apply_redaction,
    begin_operation,
    build_intent,
    compute_frontier,
    create_warrant,
    find_operations,
    find_transitive_obligations,
    find_unknown_outcome_obligations,
    outcome_value,
    record_outcome,
    replay_operation,
)
from warrant_core import PURE_SOURCE_KINDS, EffectRecord
from warrant_runtime import ReplayEffectExecutor

from sevenbox_sdk.durable import _current_operation_id
from sevenbox_sdk.session import SevenboxSession

# Reserved key a pure (DERIVED) node's returned dict can include to declare
# EXTRA causal parents beyond the session's current frontier -- see
# GraphSession.record_node()'s docstring for why this exists and why it's
# deliberately pure-node-only.
ADDITIONAL_PARENTS_KEY = "__sevenbox_additional_parents__"


def _extract_additional_parents(output: Optional[dict]) -> "tuple[Optional[dict], list]":
    if isinstance(output, dict) and ADDITIONAL_PARENTS_KEY in output:
        output = dict(output)  # never mutate the caller's returned dict
        extra = list(output.pop(ADDITIONAL_PARENTS_KEY))
        return output, extra
    return output, []


class GraphSession:
    """Tracks the causal frontier of a single graph invocation.

    Proposal E (docs/design-review-organizations.md): this used to track a
    single scalar `_latest_warrant_id`, chaining every node's output onto
    whatever the previous node produced. That's correct for a strictly
    sequential graph and silently wrong the moment two sibling nodes run
    from the same prior state -- both would chain onto whichever one
    happened to update the shared pointer first, making one sibling a
    (false) causal parent of the other.

    What changed, and what honestly didn't: `_latest_warrant_id` is now
    `_frontier`, a set. For a sequential graph -- the case every existing
    test and example here actually exercises -- the frontier is always
    exactly one element, so behavior is unchanged. What this does NOT do is
    automatically detect true LangGraph-level fan-out/fan-in: a wrapped node
    function only ever receives LangGraph's already-merged `state` dict, with
    no breadcrumb identifying which prior Warrant(s) contributed to it --
    and getting that information would mean reaching into LangGraph's
    private graph-topology internals, which `sevenbox_node`'s public-API-only
    design deliberately avoids (see the module docstring's "why not fully
    zero-touch" section for the identical trade-off made in Phase 4).

    Instead: a node can EXPLICITLY declare extra causal parents by including
    `ADDITIONAL_PARENTS_KEY` (a list of Warrant ids) in its returned dict --
    real, correct multi-parent attribution for a node that knows it's
    joining two branches, without guessing at LangGraph's topology. This
    only works for pure (DERIVED) nodes: an effectful node's real function
    body is never called during replay (that's the entire point of replay),
    so there is no way to *discover* its additional parents without
    defeating replay -- attempting this on an effectful node raises loudly
    at call time instead of silently losing the extra parents during replay.
    """

    def __init__(
        self,
        *,
        store: Optional[WarrantStore] = None,
        replay_from: Optional[WarrantStore] = None,
    ) -> None:
        self.store = store if store is not None else WarrantStore()
        self.mode = "replay" if replay_from is not None else "live"
        self._replay_from = replay_from
        self._replay_executor = (
            ReplayEffectExecutor(reference_store=replay_from) if replay_from is not None else None
        )
        self._frontier: set = set()

    def _ensure_started(self, initial_state: Any) -> None:
        if self._frontier:
            return
        w = create_warrant(
            content=initial_state, source_kind=SourceKind.AXIOM,
            epistemic=EpistemicClass.VERIFIED, reversibility=ReversibilityClass.PURE,
        )
        self.store.add(w)
        self._frontier = {w.id}

    def record_node(
        self,
        *,
        node_name: str,
        source_kind: SourceKind,
        epistemic: EpistemicClass,
        reversibility: ReversibilityClass,
        input_state: Any,
        real_fn: Callable[[Any], Optional[dict]],
        redaction: Optional[RedactionPolicy] = None,
        origin: Optional[Origin] = None,
        durable_identity: Optional[Dict[str, Any]] = None,
    ) -> Optional[dict]:
        self._ensure_started(input_state)
        parent_ids = sorted(self._frontier)

        if durable_identity is not None:
            return self._record_durable_node(
                node_name=node_name, source_kind=source_kind, epistemic=epistemic,
                reversibility=reversibility, input_state=input_state, real_fn=real_fn,
                redaction=redaction, origin=origin, identity=durable_identity,
                parent_ids=parent_ids,
            )

        if source_kind in PURE_SOURCE_KINDS:
            output = real_fn(input_state)
            if output is None:
                return None
            output, extra_parents = _extract_additional_parents(output)
            if extra_parents:
                unknown = [pid for pid in extra_parents if pid not in self.store]
                if unknown:
                    raise ValueError(
                        f"Node {node_name!r} declared additional parent id(s) not present "
                        f"in the store: {unknown}."
                    )
                parent_ids = sorted(set(parent_ids) | set(extra_parents))
            w = create_warrant(
                content=output, source_kind=source_kind,
                epistemic=epistemic, reversibility=reversibility, parent_ids=parent_ids,
                origin=origin,
            )
        else:
            if self.mode == "live":
                output = real_fn(input_state)
                if output is None:
                    return None
                if isinstance(output, dict) and ADDITIONAL_PARENTS_KEY in output:
                    raise ValueError(
                        f"Node {node_name!r} is effectful (source_kind={source_kind.value}) "
                        f"and returned {ADDITIONAL_PARENTS_KEY!r} -- additional-parent "
                        f"declaration is only supported for pure (DERIVED) nodes, because "
                        f"an effectful node's real function body is never called during "
                        f"replay, so its declared extra parents could never be recovered "
                        f"there. Restructure so the extra-parent decision happens in a "
                        f"downstream DERIVED node instead."
                    )
                raw_response = output
            else:
                assert self._replay_executor is not None
                cached = self._replay_executor.invoke(node_name, parent_ids, request=input_state)
                output = cached.content
                raw_response = cached.raw
            w = create_warrant(
                content=output, source_kind=source_kind,
                epistemic=epistemic, reversibility=reversibility,
                parent_ids=parent_ids, origin=origin,
                effect_record=EffectRecord(
                    request=apply_redaction(input_state, redaction),
                    response=apply_redaction(raw_response, redaction),
                    source_name=node_name,
                    redacted=redaction is not None,
                ),
            )

        self.store.add(w)
        self._frontier = {w.id}
        return output

    def _record_durable_node(
        self, *, node_name, source_kind, epistemic, reversibility, input_state, real_fn,
        redaction, origin, identity, parent_ids,
    ) -> Optional[dict]:
        """A durable node: the same calls, in the same order, as
        sevenbox_sdk's @tool(durable=True) (see the module docstring)."""
        intent = build_intent(
            operation=node_name, identity=identity, identity_parent_ids=(),
            call_parent_ids=parent_ids, source_kind=source_kind,
            reversibility=reversibility, origin=origin,
        )
        if self.mode == "replay":
            status = replay_operation(
                self._replay_from, self.store, intent.content["durable_intent"]["operation_id"]
            )
        else:
            begun = begin_operation(
                self.store, intent, request=input_state, call_parent_ids=parent_ids,
                redaction=redaction,
            )
            if isinstance(begun, OperationStatus):
                status = begun  # recorded already: never run the body again
            else:
                token = _current_operation_id.set(begun.operation_id)
                try:
                    output = real_fn(input_state)
                finally:
                    _current_operation_id.reset(token)
                if isinstance(output, dict) and ADDITIONAL_PARENTS_KEY in output:
                    raise ValueError(
                        f"Node {node_name!r} is durable and returned {ADDITIONAL_PARENTS_KEY!r}; "
                        f"additional-parent declaration is only supported for pure (DERIVED) "
                        f"nodes. Its call stays attempted: run recover() to reconcile it."
                    )
                w = record_outcome(
                    self.store, begun, operation=node_name, content=output,
                    request=input_state, response=output, source_kind=source_kind,
                    epistemic=epistemic, reversibility=reversibility,
                    redaction=redaction, origin=origin,
                )
                self._frontier = {w.id}
                return output
        self._frontier = {status.outcome.id}
        return outcome_value(status)

    def frontier(self):
        return compute_frontier(self.store)

    def obligations(self):
        """Compensation obligations, plus obligations on durable nodes whose
        outcome is unknown (same as SevenboxSession.obligations())."""
        return find_transitive_obligations(self.store) + find_unknown_outcome_obligations(self.store)

    def operations(self) -> List[OperationStatus]:
        """Every durable operation in this run's store, with its state."""
        return find_operations(self.store)

    def recover(self, reconcilers=None, **kwargs) -> List[OperationStatus]:
        """Reconcile every attempted durable operation in this run's store,
        durable nodes included. Same arguments and rules as
        SevenboxSession.recover(), which does the work."""
        return SevenboxSession(store=self.store).recover(reconcilers, **kwargs)


_current_graph_session: ContextVar[Optional[GraphSession]] = ContextVar(
    "sevenbox_graph_session", default=None
)


def sevenbox_run(
    *, store: Optional[WarrantStore] = None, replay_from: Optional[WarrantStore] = None
) -> "_SevenboxRunContext":
    return _SevenboxRunContext(GraphSession(store=store, replay_from=replay_from))


class _SevenboxRunContext:
    def __init__(self, session: GraphSession) -> None:
        self.session = session
        self._token = None

    def __enter__(self) -> "_SevenboxRunContext":
        self._token = _current_graph_session.set(self.session)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        _current_graph_session.reset(self._token)
        return False


def sevenbox_node(
    fn: Callable[[Any], Optional[dict]],
    *,
    source_kind: SourceKind = SourceKind.TOOL,
    epistemic: EpistemicClass = EpistemicClass.VERIFIED,
    reversibility: ReversibilityClass = ReversibilityClass.PURE,
    name: Optional[str] = None,
    redaction: Optional[RedactionPolicy] = None,
    origin: Optional[Origin] = None,
    durable: bool = False,
    identity: Union[Sequence[str], Callable[[Any], Dict[str, Any]], None] = None,
) -> Callable[[Any], Optional[dict]]:
    """Wrap a LangGraph node function. See the module docstring; `durable` and
    `identity` are described under "Durable nodes"."""
    node_name = name or getattr(fn, "__qualname__", getattr(fn, "__name__", "node"))
    _check_durable_node(node_name, source_kind, durable, identity)

    def wrapped(state: Any) -> Optional[dict]:
        session = _current_graph_session.get()
        if session is None:
            raise RuntimeError(
                f"Node {node_name!r} was called outside a `with sevenbox_run():` block. "
                f"Wrap your graph.invoke(...) call site in `with sevenbox_run() as krun:`."
            )
        return session.record_node(
            node_name=node_name, source_kind=source_kind, epistemic=epistemic,
            reversibility=reversibility, input_state=state, real_fn=fn,
            redaction=redaction, origin=origin,
            durable_identity=_identity_values(node_name, identity, state) if durable else None,
        )

    wrapped.__name__ = f"sevenbox_wrapped_{node_name}"
    wrapped.__qualname__ = wrapped.__name__
    # What @reconciler looks for, so it accepts a durable node directly.
    wrapped.durable = durable
    wrapped.name = node_name
    return wrapped


def _check_durable_node(node_name: str, source_kind: SourceKind, durable: bool, identity) -> None:
    if not durable:
        if identity is not None:
            raise ValueError(
                f"identity= only applies to durable nodes; pass durable=True to the "
                f"{node_name!r} node as well, or drop it."
            )
        return
    if source_kind in PURE_SOURCE_KINDS:
        raise ValueError(
            f"The {node_name!r} node can't be durable: source_kind={source_kind.value} is "
            f"pure and has no external outcome to make durable."
        )
    if identity is None:
        raise ValueError(
            f"durable=True on the {node_name!r} node needs identity=: the keys of its input "
            f"state that make one operation different from another, for example "
            f"identity=[\"refund_request_id\"]. Two runs with the same identity are the "
            f"same operation and the second one won't run the node, so leave out "
            f"values generated on each attempt (a timestamp, a request id) and keep any "
            f"id that tells two legitimate operations apart. identity= also accepts a "
            f"function of the state that returns a dict."
        )
    if callable(identity):
        return
    if isinstance(identity, str) or not identity:
        raise ValueError(
            f"identity= on the {node_name!r} node must be a non-empty list of state keys, "
            f"or a function of the state returning a dict; got {identity!r}."
        )


def _identity_values(node_name: str, identity, state: Any) -> Dict[str, Any]:
    if callable(identity):
        values = identity(state)
        if not isinstance(values, Mapping):
            raise TypeError(
                f"identity= on the {node_name!r} node returned {type(values).__name__}, "
                f"not a dict."
            )
        return dict(values)
    values = {}
    for key in identity:
        if isinstance(state, Mapping):
            present = key in state
            value = state.get(key)
        else:
            present = hasattr(state, key)
            value = getattr(state, key, None)
        if not present:
            raise ValueError(
                f"identity= on the {node_name!r} node names {key!r}, which isn't in the "
                f"node's input state."
            )
        values[key] = value
    return values
