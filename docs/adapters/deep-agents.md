# Deep Agents

```bash
pip install "sevenbox[deep-agents] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

One middleware installs into `create_deep_agent(middleware=[...])` and
instruments **every** tool the agent has automatically — the built-in
filesystem tools, shell execution, and sub-agent delegation (`task`)
included. No per-tool decoration needed, unlike every other adapter in
this list.

```python
from deepagents import create_deep_agent
from langchain_core.tools import tool
from sevenbox_adapters.deep_agents_adapter import sevenbox_deep_agent_run

@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"status for {order_id}: shipped"

with sevenbox_deep_agent_run() as krun:
    agent = create_deep_agent(model=your_model, tools=[lookup_order], middleware=[krun.middleware])
    agent.invoke({"messages": [{"role": "user", "content": "check order 4471"}]})
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified by running this exact pattern against the installed
`deepagents`/`langchain` packages (`your_model` stands in for a real or
test `BaseChatModel` — a complete network-free version using
`FakeMessagesListChatModel` is in
[`tests/test_deep_agents_adapter.py`](../../tests/test_deep_agents_adapter.py)).

Sub-agent delegation gets its own causal root at the delegation
decision — a sub-agent's internal work doesn't pollute the parent
agent's frontier, and vice versa.

## Durable tools

If the process dies after a tool's external call and before the tool
returns, Deep Agents doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
from langchain_core.tools import tool

@tool
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return json.dumps(issue_refund(request, refund_request_id, amount).value)
```

Sync tools run on a worker thread, and the session reaches them. A call
Sevenbox refuses (the outcome of an earlier attempt is unknown) ends the
run: `invoke()` raises `OperationAttemptedError`. Run `session.recover()`
before starting the agent again after a restart. Checked with deepagents
0.7.53 and a real process kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py).
