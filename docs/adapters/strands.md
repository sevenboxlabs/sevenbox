# AWS Strands Agents

```bash
pip install "sevenbox[strands] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

Wrap the run in `sevenbox_strands_run()`, pass `hooks=[krun.observer]` when
constructing the `Agent`. `AfterToolCallEvent` bundles the call, its
result, and any exception into one event — the cleanest correlation of
any adapter in this set.

```python
from strands import Agent
from sevenbox_adapters.strands_adapter import sevenbox_strands_run

with sevenbox_strands_run() as krun:
    krun.session.start("check order 4471")
    agent = Agent(model=your_model, tools=[lookup_order], hooks=[krun.observer])
    result = await agent.invoke_async("check order 4471")
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified against the real installed `strands-agents` package — this is
the exact pattern
[`tests/test_strands_adapter.py`](../../tests/test_strands_adapter.py)
exercises (with a scripted, network-free `Model` implementing the real
Bedrock Converse streaming protocol standing in for `your_model`).

**Genuinely positive finding, the first found across this whole
programme:** when one sibling in a parallel batch fails, the
successful sibling's result is *not* lost — each `AfterToolCallEvent`
reports its own status independently. Real OS-thread parallelism is on
by default, with no opt-in required.

## Durable tools

If the process dies after a tool's external call and before the tool
returns, Strands doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
from strands import tool

@tool
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return json.dumps(issue_refund(request, refund_request_id, amount).value)
```

Sync tools run on a worker thread, and the session reaches them. A call
Sevenbox refuses (the outcome of an earlier attempt is unknown) goes to
the model as a failed tool result and the agent carries on; the refund
isn't made twice. Checked with strands-agents 1.70.0 and a real process
kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py).
