# Google ADK

```bash
pip install "sevenbox[google-adk] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

Wrap the run in `sevenbox_google_adk_run()`, iterate `runner.run(...)`
yourself, and call `krun.observe(event)` per event. Parallel tool
calls arrive already batched inside one `Event`.

```python
from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.sessions import InMemorySessionService
from google.genai import types
from sevenbox_adapters.google_adk_adapter import sevenbox_google_adk_run

agent = LlmAgent(name="support_agent", model=your_llm, tools=[lookup_order])
session_service = InMemorySessionService()
session = session_service.create_session_sync(app_name="app", user_id="u1")
runner = Runner(app_name="app", agent=agent, session_service=session_service)

with sevenbox_google_adk_run() as krun:
    krun.session.start("check order 4471")
    for event in runner.run(
        user_id="u1", session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text="check order 4471")]),
    ):
        krun.observe(event)
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified on every google-adk minor release from 2.6.3 to 2.17.1 (the latest
on 2026-12-18); a weekly check reruns the tests against each new release.
This is the exact pattern
[`tests/test_google_adk_adapter.py`](../../tests/test_google_adk_adapter.py)
exercises (with a fake `BaseLlm` standing in for `your_llm` — real
`Runner`/`LlmAgent` orchestration code runs in-process, not just a
mocked transport).

**When a tool raises.** From google-adk 2.8, `runner.run()` re-raises the
tool's exception after yielding its error event, so put the loop in a
`try`. Sevenbox has already seen the error event by then: the failed call
leaves no Warrant and nothing pending. To keep the run going instead, give
the agent ADK's own `on_tool_error_callback`. Its return value becomes the
call's response, and Sevenbox records it as a Warrant like any other result.
From 2.13, when one call in a parallel batch fails, the calls that succeeded
are still recorded. Before 2.13, ADK dropped them.

**Parallel tool calls.** Sync tools share one thread by default. With
`RunConfig(tool_thread_pool_config=ToolThreadPoolConfig())`, from 2.11 they
run on real worker threads, and each one still gets the right parents.
Before 2.11 that setting only applied to the live (voice) flow.

## Durable tools

If the process dies after a tool's external call and before the tool
returns, Google ADK doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return json.dumps(issue_refund(request, refund_request_id, amount).value)

agent = LlmAgent(name="support_agent", model=your_model, tools=[refund_customer])
```

`runner.run()` drives the agent on a thread of its own, so even a single
tool call runs off the calling thread; the session reaches it. A call
Sevenbox refuses (the outcome of an earlier attempt is unknown) ends the
run from google-adk 2.8: `runner.run()` raises `OperationAttemptedError`.
Run `session.recover()` before starting the agent again after a restart.
Checked with google-adk 2.17.1 and a real process kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py).
