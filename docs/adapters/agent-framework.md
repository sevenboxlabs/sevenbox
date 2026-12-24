# Microsoft Agent Framework

```bash
pip install "sevenbox[agent-framework] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install).

> Installs cleanly on its own, but conflicts (`resolution-too-deep`)
> with this project's other 12 framework extras if installed into the
> same environment. Use a dedicated venv for this one.
>
> With `uv pip install`, add `--prerelease allow`. The framework depends on a
> prerelease of one of its own packages, and uv skips those by default.

`krun.instrument(client)` attaches directly to the client's own
`function_middleware` list. **Do not** use
`Agent(middleware=[...])` — a real bug in the framework itself silently
discards a `FunctionMiddleware` passed that way (verified by reading
`ChatMiddlewareLayer`'s source).

```python
from agent_framework import Agent
from sevenbox_adapters.agent_framework_adapter import sevenbox_agent_framework_run

with sevenbox_agent_framework_run() as krun:
    client = YourRealChatClient(...)
    krun.instrument(client)          # NOT Agent(middleware=[...]) -- see above
    agent = Agent(client=client, name="tester", tools=[lookup_order, check_watchlist])
    result = await agent.run("check order 4471")
    print(krun.session.frontier().live)
```

`krun.instrument(...)` must be called once per client used inside the
`with` block.

Verified in its own isolated venv (11/11 tests) against the real
installed `agent-framework`/`agent-framework-orchestrations` packages
while writing this documentation. Full network-free reference:
[`tests/test_agent_framework_adapter.py`](../../tests/test_agent_framework_adapter.py).

## Durable tools

If the process dies after a tool's external call and before the tool
returns, Agent Framework doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return json.dumps(issue_refund(request, refund_request_id, amount).value)

agent = Agent(client=your_client, name="support", tools=[refund_customer])
```

Sync tools run on a worker thread, and the session reaches them. A call
Sevenbox refuses (the outcome of an earlier attempt is unknown) goes to
the model as a failed tool result and the run carries on; the refund isn't
made twice. Checked with agent-framework 1.29.0, in its own venv, and a
real process kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py).
