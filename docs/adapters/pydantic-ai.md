# PydanticAI

```bash
pip install "sevenbox[pydantic-ai] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

One change to an existing PydanticAI app: `@sevenbox_tool` under
`@agent.tool` on each tool function, `sevenbox_agent_run()` around the
`agent.run(...)`/`run_sync(...)` call site. Correct parallel fan-out is
the **default** here, no extra `hooks=` needed — PydanticAI's
`RunContext.run_step` already tells the adapter which calls belong to
the same turn.

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.test import TestModel
from warrant_core import SourceKind
from sevenbox_adapters.pydantic_ai_adapter import sevenbox_tool, sevenbox_agent_run

agent = Agent(TestModel())


@agent.tool
@sevenbox_tool(source_kind=SourceKind.TOOL)
def lookup_order(ctx: RunContext, order_id: str) -> dict:
    return {"status": "shipped"}


with sevenbox_agent_run() as krun:
    agent.run_sync("Where is order 4471?")
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified by running this exact snippet against the installed
`pydantic-ai` package (`TestModel` is PydanticAI's own official,
network-free test double — no fake-model code needed to try this
yourself).

Full example with parallel KYC + refund tool calls:
[`examples/refund_and_parallel_kyc_pydantic_ai.py`](../../examples/refund_and_parallel_kyc_pydantic_ai.py).

## Durable tools

If the process dies after a tool's external call and before the tool
returns, PydanticAI doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
@agent.tool_plain
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return json.dumps(issue_refund(request, refund_request_id, amount).value)
```

Sync tools run on a worker thread, and the session reaches them. A call
Sevenbox refuses (the outcome of an earlier attempt is unknown) ends the
run: `run_sync()` raises `OperationAttemptedError`. Run `session.recover()`
before starting the agent again after a restart. Checked with pydantic-ai
2.31.1 and a real process kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py).
