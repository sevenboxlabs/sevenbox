"""
Real-google-adk integration tests for sevenbox_adapters.google_adk_adapter.

Uses a hand-rolled `BaseLlm` subclass (network-free, no API key) to drive
a real `Runner`/`LlmAgent` through real Python tool functions. Unlike
`test_letta_adapter.py` (which could only mock the HTTP transport, never
running Letta's real server code), every test here drives real ADK
orchestration code in-process -- the same verification strength as the
first ten adapters in this package, stated explicitly, the same disclosure convention used throughout this package.
"""
import logging
import threading
from importlib.metadata import version as _installed_version
from typing import Any

import pytest

google_adk = pytest.importorskip("google.adk")

from google.adk import Runner  # noqa: E402
from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.agents.run_config import RunConfig, ToolThreadPoolConfig  # noqa: E402
from google.adk.models import BaseLlm, LlmResponse  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from warrant_core import EpistemicClass, ReversibilityClass, SourceKind, create_warrant  # noqa: E402
from sevenbox_adapters.google_adk_adapter import (  # noqa: E402
    GoogleAdkSession, SevenboxEventObserver, sevenbox_google_adk_run,
)

logging.disable(logging.CRITICAL)  # ADK logs full tracebacks for tool errors -- silence for clean test output

# Framework behavior that changed between google-adk releases, each boundary
# found by running the same probe against every minor release from 2.6.3 to
# 2.17.1 (2026-12-18), not read from a changelog. The adapter's own logic is
# the same on both sides of every boundary; these only decide which framework
# fact each test pins.
ADK_VERSION = tuple(int(p) for p in _installed_version("google-adk").split(".")[:2])
RAISES_ON_TOOL_ERROR = ADK_VERSION >= (2, 8)    # runner.run() re-raises a tool's exception after its error Event
POOL_IN_REGULAR_FLOW = ADK_VERSION >= (2, 11)   # RunConfig.tool_thread_pool_config reaches the regular flow
SIBLING_SURFACED = ADK_VERSION >= (2, 13)       # a successful sibling of a failed call arrives in its own Event


def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"status for {order_id}: shipped"


def check_watchlist(applicant_id: str) -> str:
    """Check watchlist."""
    return f"watchlist result for {applicant_id}: clear"


class ScriptedLlm(BaseLlm):
    """A minimal, network-free `BaseLlm` whose responses are driven by a
    caller-supplied script function `turn(n) -> list[types.Part] | None`
    (`None` means "final answer 'done'")."""

    model: str = "scripted"
    script: Any = None

    async def generate_content_async(self, llm_request, stream: bool = False):
        parts = self.script(getattr(self, "_turn", 0) + 1)
        self._turn = getattr(self, "_turn", 0) + 1
        if parts is None:
            parts = [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts), turn_complete=True)


def _call_part(call_id, name, args):
    return types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))


def _new_runner(script, tools):
    agent = LlmAgent(name="support_agent", model=ScriptedLlm(script=script), tools=tools)
    session_service = InMemorySessionService()
    session = session_service.create_session_sync(app_name="test_app", user_id="user1")
    runner = Runner(app_name="test_app", agent=agent, session_service=session_service)
    return runner, session


def _run(runner, session, message="go", run_config=None):
    kwargs = {}
    if run_config is not None:
        kwargs["run_config"] = run_config
    return list(runner.run(
        user_id="user1", session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=message)]),
        **kwargs,
    ))


# --- Basic wiring ---

def test_event_observed_outside_sevenbox_google_adk_run_raises_clear_error():
    observer = SevenboxEventObserver()

    def script(turn):
        if turn == 1:
            return [_call_part("c1", "lookup_order", {"order_id": "4471"})]
        return None

    runner, session = _new_runner(script, [lookup_order])
    events = _run(runner, session)

    with pytest.raises(RuntimeError, match="outside a `with sevenbox_google_adk_run"):
        for e in events:
            observer.on_event(e)


def test_wrapped_run_populates_a_warrant_store():
    def script(turn):
        if turn == 1:
            return [_call_part("c1", "lookup_order", {"order_id": "4471"})]
        return None

    runner, session = _new_runner(script, [lookup_order])

    with sevenbox_google_adk_run() as krun:
        krun.session.start("check order 4471")
        for e in _run(runner, session, "check order 4471"):
            krun.observe(e)

    # axiom + 1 tool call -- the final text-only event produces no Warrant.
    assert len(krun.session.store) == 2

    axiom = next(w for w in krun.session.store.all() if w.source_kind == SourceKind.AXIOM)
    tool_w = next(w for w in krun.session.store.all() if w.source_kind == SourceKind.TOOL)

    assert axiom.content == "check order 4471"
    assert tool_w.parent_ids == (axiom.id,)
    assert tool_w.content == "status for 4471: shipped"
    assert tool_w.effect_record is not None
    assert tool_w.effect_record.source_name == "lookup_order"
    assert tool_w.effect_record.request == {"args": {"order_id": "4471"}}


def test_raw_non_string_tool_return_value_is_preserved():
    """ADK wraps a non-dict tool return in `{"result": <value>}` before
    this adapter ever sees it -- confirmed empirically, not assumed --
    so `_function_response_content` unwraps that specific convention.
    Verified here with a tool returning a real dict, which ADK leaves
    as-is (no extra wrapping, since it's already a dict)."""
    def structured_lookup(order_id: str) -> dict:
        return {"order_id": order_id, "status": "shipped", "amount": 42.5}

    def script(turn):
        if turn == 1:
            return [_call_part("c1", "structured_lookup", {"order_id": "4471"})]
        return None

    runner, session = _new_runner(script, [structured_lookup])

    with sevenbox_google_adk_run() as krun:
        krun.session.start("check order 4471")
        for e in _run(runner, session):
            krun.observe(e)

    tool_w = next(w for w in krun.session.store.all() if w.source_kind == SourceKind.TOOL)
    assert tool_w.content == {"order_id": "4471", "status": "shipped", "amount": 42.5}


# --- Genuine parallel fan-out, whole batch bundled into one Event ---

def test_two_parallel_tool_calls_get_correct_independent_parents():
    def script(turn):
        if turn == 1:
            return [
                _call_part("c1", "lookup_order", {"order_id": "4471"}),
                _call_part("c2", "check_watchlist", {"applicant_id": "A-991"}),
            ]
        return None

    runner, session = _new_runner(script, [lookup_order, check_watchlist])

    with sevenbox_google_adk_run() as krun:
        krun.session.start("run checks")
        for e in _run(runner, session, "run checks"):
            krun.observe(e)

    warrants = {w.id: w for w in krun.session.store.all()}
    axiom = next(w for w in warrants.values() if w.source_kind == SourceKind.AXIOM)
    lookup_w = next(w for w in warrants.values() if "status for" in str(w.content))
    watchlist_w = next(w for w in warrants.values() if "watchlist result" in str(w.content))

    assert lookup_w.parent_ids == (axiom.id,)
    assert watchlist_w.parent_ids == (axiom.id,)
    assert watchlist_w.parent_ids != (lookup_w.id,), "no false dependency between siblings"


def test_sequential_calls_still_chain_correctly_when_not_parallel():
    def script(turn):
        if turn == 1:
            return [_call_part("c1", "lookup_order", {"order_id": "4471"})]
        if turn == 2:
            return [_call_part("c2", "check_watchlist", {"applicant_id": "A-991"})]
        return None

    runner, session = _new_runner(script, [lookup_order, check_watchlist])

    with sevenbox_google_adk_run() as krun:
        krun.session.start("go")
        for e in _run(runner, session):
            krun.observe(e)

    warrants = {w.id: w for w in krun.session.store.all()}
    axiom = next(w for w in warrants.values() if w.source_kind == SourceKind.AXIOM)
    lookup_w = next(w for w in warrants.values() if "status for" in str(w.content))
    watchlist_w = next(w for w in warrants.values() if "watchlist result" in str(w.content))

    assert lookup_w.parent_ids == (axiom.id,)
    assert watchlist_w.parent_ids == (lookup_w.id,), "the later, sequential call must chain onto the first"


# --- Real concurrency (module docstring question 3): sync tools share one ---
# --- thread by default; tool_thread_pool_config puts them on real worker ---
# --- threads in the regular flow from 2.11 on, and only in the live flow ---
# --- before that. ---

def _two_slow_sync_tools(threads_seen):
    import time

    def slow_lookup_order(order_id: str) -> str:
        threads_seen.append(threading.current_thread().ident)
        time.sleep(0.2)
        return f"status for {order_id}: shipped"

    def fast_check_watchlist(applicant_id: str) -> str:
        threads_seen.append(threading.current_thread().ident)
        time.sleep(0.02)
        return f"watchlist result for {applicant_id}: clear"

    def script(turn):
        if turn == 1:
            return [
                _call_part("c1", "slow_lookup_order", {"order_id": "4471"}),
                _call_part("c2", "fast_check_watchlist", {"applicant_id": "A-991"}),
            ]
        return None

    return script, [slow_lookup_order, fast_check_watchlist]


def test_sync_tools_share_one_thread_by_default_and_the_thread_pool_config_reaches_the_regular_flow_from_2_11():
    default_threads, pool_threads = [], []
    script, tools = _two_slow_sync_tools(default_threads)
    runner, session = _new_runner(script, tools)
    _run(runner, session)
    assert len(set(default_threads)) == 1, f"without the config, both sync tools ran on one thread on every version probed, got {default_threads}"

    script, tools = _two_slow_sync_tools(pool_threads)
    runner, session = _new_runner(script, tools)
    _run(runner, session, run_config=RunConfig(tool_thread_pool_config=ToolThreadPoolConfig()))
    expected = 2 if POOL_IN_REGULAR_FLOW else 1
    assert len(set(pool_threads)) == expected, (
        f"google-adk {ADK_VERSION}: expected {expected} worker thread(s) with "
        f"tool_thread_pool_config, got {pool_threads} -- if this changed, "
        f"re-examine module docstring question 3"
    )


def test_parallel_siblings_get_independent_parents_when_they_run_on_real_worker_threads():
    """The adapter consumes Events on the caller's thread, so tool bodies
    running on ADK's worker threads (2.11+, with the config) never touch its
    session. Verified rather than argued: same parents as the serialized case."""
    threads_seen = []
    script, tools = _two_slow_sync_tools(threads_seen)
    runner, session = _new_runner(script, tools)

    with sevenbox_google_adk_run() as krun:
        krun.session.start("run checks")
        for e in _run(runner, session, "run checks", run_config=RunConfig(tool_thread_pool_config=ToolThreadPoolConfig())):
            krun.observe(e)

    if POOL_IN_REGULAR_FLOW:
        assert len(set(threads_seen)) == 2, "this test must really exercise worker threads on 2.11+"
    warrants = list(krun.session.store.all())
    axiom = next(w for w in warrants if w.source_kind == SourceKind.AXIOM)
    lookup_w = next(w for w in warrants if "status for" in str(w.content))
    watchlist_w = next(w for w in warrants if "watchlist result" in str(w.content))
    assert lookup_w.parent_ids == (axiom.id,)
    assert watchlist_w.parent_ids == (axiom.id,)
    assert krun.session.frontier()
    assert {w.id for w in (lookup_w, watchlist_w)} == set(krun.session._frontier)


# --- Errors (module docstring question 6). ADK yields an error Event on ---
# --- every version; from 2.8 runner.run() then re-raises the tool's own ---
# --- exception, so these tests observe Events one at a time and catch ---
# --- the raise, the way an application on a current version has to. ---

def _observe_until_done(krun, runner, session, message="go"):
    """Observes each Event as ADK yields it and returns whatever exception
    ended the run (None if it ended normally). Collecting into a list first
    would lose the Events yielded before a 2.8+ raise."""
    try:
        for e in runner.run(
            user_id="user1", session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=message)]),
        ):
            krun.observe(e)
    except Exception as e:  # noqa: BLE001
        return e
    return None


def test_a_tool_error_produces_no_warrant_and_leaves_no_pending_state():
    """Before 2.8 this may trigger a `PytestUnhandledThreadExceptionWarning`
    from ADK's own background thread re-raising the tool exception during
    its cleanup -- benign, as the assertions on the store show."""
    def erroring_tool(x: str) -> str:
        raise ValueError(f"boom: {x}")

    def script(turn):
        if turn == 1:
            return [_call_part("c1", "erroring_tool", {"x": "hi"})]
        return None

    runner, session = _new_runner(script, [erroring_tool])

    with sevenbox_google_adk_run() as krun:
        krun.session.start("go")
        raised = _observe_until_done(krun, runner, session)

    if RAISES_ON_TOOL_ERROR:
        assert isinstance(raised, ValueError) and str(raised) == "boom: hi", f"google-adk {ADK_VERSION} should re-raise the tool's exception, got {raised!r}"
    else:
        assert raised is None, f"google-adk {ADK_VERSION} should end the run normally, got {raised!r}"
    assert len(krun.session.store) == 1  # axiom only -- no Warrant for the failed call
    axiom = next(w for w in krun.session.store.all() if w.source_kind == SourceKind.AXIOM)
    assert axiom.content == "go"
    assert krun.session._pending_calls == {}
    assert krun.session._batch_parent_ids is None


def test_when_one_parallel_call_fails_the_successful_sibling_is_kept_from_adk_2_13():
    """Before 2.13, `asyncio.gather(*tasks)` without `return_exceptions=True`
    discarded the sibling that had already succeeded: its result never
    appeared in any Event, the same loss smolagents has. From 2.13, ADK
    yields that result in its own Event before the error Event, and this
    adapter records it with no change on its side."""
    def ok_tool(x: str) -> str:
        return f"ok: {x}"

    def erroring_tool(x: str) -> str:
        raise ValueError(f"boom: {x}")

    def script(turn):
        if turn == 1:
            return [
                _call_part("c1", "ok_tool", {"x": "a"}),
                _call_part("c2", "erroring_tool", {"x": "b"}),
            ]
        return None

    runner, session = _new_runner(script, [ok_tool, erroring_tool])

    with sevenbox_google_adk_run() as krun:
        krun.session.start("go")
        raised = _observe_until_done(krun, runner, session)

    assert (raised is not None) == RAISES_ON_TOOL_ERROR
    warrants = list(krun.session.store.all())
    axiom = next(w for w in warrants if w.source_kind == SourceKind.AXIOM)
    kept = [w for w in warrants if w.content == "ok: a"]
    if SIBLING_SURFACED:
        assert len(kept) == 1, f"google-adk {ADK_VERSION} surfaces the successful sibling; the adapter must record it"
        assert kept[0].parent_ids == (axiom.id,)
        assert kept[0].effect_record.source_name == "ok_tool"
    else:
        assert kept == [], f"google-adk {ADK_VERSION} discards the successful sibling; if this changed, re-examine question 6"
    assert not any("boom" in str(w.content) for w in warrants), "the failed call never becomes a Warrant"
    # Session recovered cleanly -- no leftover pending state.
    assert krun.session._pending_calls == {}
    assert krun.session._batch_parent_ids is None


def test_on_tool_error_callback_turns_a_failure_into_a_recorded_response():
    """ADK's own way to keep a run going when a tool fails: the callback's
    return value becomes the call's function_response, on every version
    probed. The adapter cannot tell that response from a normal one, so the
    failure is recorded as a Warrant holding whatever the callback returned,
    next to its sibling."""
    def ok_tool(x: str) -> str:
        return f"ok: {x}"

    def erroring_tool(x: str) -> str:
        raise ValueError(f"boom: {x}")

    def on_tool_error(tool, args, tool_context, error):
        return {"error": f"{type(error).__name__}: {error}"}

    def script(turn):
        if turn == 1:
            return [
                _call_part("c1", "ok_tool", {"x": "a"}),
                _call_part("c2", "erroring_tool", {"x": "b"}),
            ]
        return None

    agent = LlmAgent(name="support_agent", model=ScriptedLlm(script=script), tools=[ok_tool, erroring_tool], on_tool_error_callback=on_tool_error)
    session_service = InMemorySessionService()
    session = session_service.create_session_sync(app_name="test_app", user_id="user1")
    runner = Runner(app_name="test_app", agent=agent, session_service=session_service)

    with sevenbox_google_adk_run() as krun:
        krun.session.start("go")
        raised = _observe_until_done(krun, runner, session)

    assert raised is None
    warrants = list(krun.session.store.all())
    axiom = next(w for w in warrants if w.source_kind == SourceKind.AXIOM)
    by_tool = {w.effect_record.source_name: w for w in warrants if w.effect_record is not None}
    assert by_tool["ok_tool"].content == "ok: a"
    assert by_tool["erroring_tool"].content == {"error": "ValueError: boom: b"}
    assert by_tool["ok_tool"].parent_ids == by_tool["erroring_tool"].parent_ids == (axiom.id,)


# --- Known limitation: concurrent sessions sharing one store lose data ---
# --- (destructive overwrite, the same shape as LlamaIndex's begin_turn, ---
# --- not smolagents' additive merge) -- driven directly against the ---
# --- session, bypassing the real Runner, to control the interleaving ---
# --- exactly instead of relying on timing (same technique used by ---
# --- every other adapter's own known-limitation test in this package). ---

def test_KNOWN_LIMITATION_concurrent_sessions_sharing_one_store_lose_the_first_agents_results():
    session = GoogleAdkSession()
    session.start("dispatch to both agents")
    axiom_id = next(iter(session._frontier))
    observer = SevenboxEventObserver()

    agent_a_opened = threading.Event()
    agent_b_opened = threading.Event()
    results = {}

    def run_agent_a():
        call = types.FunctionCall(id="a-c1", name="lookup_order", args={"order_id": "4471"})
        session.open_batch([call], fallback_axiom_content={"tool": "a-c1"})
        agent_a_opened.set()
        agent_b_opened.wait(timeout=5)  # let agent_b's batch open BEFORE agent_a's response resolves
        response = types.FunctionResponse(id="a-c1", name="lookup_order", response={"result": "status for 4471: shipped"})
        session.resolve_batch([response], observer._build_warrant)
        results["a_warrants_before"] = len(session.store)

    def run_agent_b():
        agent_a_opened.wait(timeout=5)
        call = types.FunctionCall(id="b-c1", name="check_watchlist", args={"applicant_id": "A-991"})
        session.open_batch([call], fallback_axiom_content={"tool": "b-c1"})
        agent_b_opened.set()
        response = types.FunctionResponse(id="b-c1", name="check_watchlist", response={"result": "watchlist result for A-991: clear"})
        session.resolve_batch([response], observer._build_warrant)

    t_a = threading.Thread(target=run_agent_a)
    t_b = threading.Thread(target=run_agent_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    contents = [w.content for w in session.store.all()]
    lost_agent_a_result = not any("status for" in str(c) for c in contents)
    assert lost_agent_a_result, (
        "if this ever starts passing, GoogleAdkSession gained a per-turn "
        "identity that survives concurrent sharing -- re-examine and "
        "update the module docstring"
    )
    # agent_b's result, opened AFTER agent_a's, still resolves fine --
    # only the FIRST agent's in-flight call is silently discarded.
    assert any("watchlist result" in str(c) for c in contents)


def test_KNOWN_LIMITATION_a_lock_does_not_fix_the_concurrent_session_data_loss_either():
    """Answers the question the KNOWN LIMITATION test above leaves open:
    would a `threading.Lock` around `on_event` fix the data loss, or is
    the root cause something a lock cannot touch? Verified here,
    deterministically, not argued from theory -- the same technique
    `llamaindex_adapter.py`'s and `smolagents_adapter.py`'s own lock
    tests use."""
    class LockedSession(GoogleAdkSession):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._verify_lock = threading.Lock()

        def open_batch_locked(self, calls, fallback_axiom_content=None):
            with self._verify_lock:
                self.open_batch(calls, fallback_axiom_content)

        def resolve_batch_locked(self, responses, builder):
            with self._verify_lock:
                self.resolve_batch(responses, builder)

    session = LockedSession()
    session.start("dispatch to both agents")
    observer = SevenboxEventObserver()

    agent_a_opened = threading.Event()
    agent_b_opened = threading.Event()

    def run_agent_a():
        call = types.FunctionCall(id="a-c1", name="lookup_order", args={"order_id": "4471"})
        session.open_batch_locked([call], fallback_axiom_content={"tool": "a-c1"})
        agent_a_opened.set()
        agent_b_opened.wait(timeout=5)
        response = types.FunctionResponse(id="a-c1", name="lookup_order", response={"result": "status for 4471: shipped"})
        session.resolve_batch_locked([response], observer._build_warrant)

    def run_agent_b():
        agent_a_opened.wait(timeout=5)
        call = types.FunctionCall(id="b-c1", name="check_watchlist", args={"applicant_id": "A-991"})
        session.open_batch_locked([call], fallback_axiom_content={"tool": "b-c1"})
        agent_b_opened.set()
        response = types.FunctionResponse(id="b-c1", name="check_watchlist", response={"result": "watchlist result for A-991: clear"})
        session.resolve_batch_locked([response], observer._build_warrant)

    t_a = threading.Thread(target=run_agent_a)
    t_b = threading.Thread(target=run_agent_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    contents = [w.content for w in session.store.all()]
    lost_agent_a_result = not any("status for" in str(c) for c in contents)
    assert lost_agent_a_result, (
        "if this ever starts passing, a lock alone somehow started fixing "
        "the data loss -- re-examine whether GoogleAdkSession gained a "
        "per-turn identity and update the module docstring accordingly"
    )
