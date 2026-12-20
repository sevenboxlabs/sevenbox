# Haystack Agents

```bash
pip install "sevenbox[haystack] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

Wrap the run in `sevenbox_haystack_run()`, pass
`hooks=krun.observer.hooks` when constructing the `Agent`. Structurally
different from every other adapter here: Haystack's hooks receive the
Agent's *entire* mutable `State`, not a typed per-call event — this
adapter figures out what changed by diffing message-list length before
and after.

```python
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from sevenbox_adapters.haystack_adapter import sevenbox_haystack_run

with sevenbox_haystack_run() as krun:
    krun.session.start("check order 4471")
    agent = Agent(chat_generator=your_generator, tools=[lookup_order], hooks=krun.observer.hooks)
    result = agent.run(messages=[ChatMessage.from_user("check order 4471")])
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified against the real installed `haystack-ai` package — this is
the exact pattern
[`tests/test_haystack_adapter.py`](../../tests/test_haystack_adapter.py)
exercises (with a network-free `ChatGenerator` standing in for
`your_generator`).

**Genuinely positive finding, independently confirmed** (the same
property Strands has): when one sibling in a parallel batch fails, the
successful sibling's result is not lost — confirmed directly from the
framework's own docstring text. Real OS-thread parallelism
(`ThreadPoolExecutor`) is on by default, no opt-in required.

## Durable tools

If the process dies after a tool's external call and before the tool
returns, Haystack doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
from haystack.tools import tool

@tool
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return json.dumps(issue_refund(request, refund_request_id, amount).value)
```

Tools run on a worker thread, with `run()` and with `run_async()`, and the
session reaches them. A call Sevenbox refuses (the outcome of an earlier
attempt is unknown) goes to the model as a failed tool result and the agent
carries on; the refund isn't made twice. Checked with haystack-ai 3.4.1 and
a real process kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py).
