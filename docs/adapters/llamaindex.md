# LlamaIndex Agents

```bash
pip install "sevenbox[llamaindex] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

Wrap the run in `sevenbox_llamaindex_run()`, consume
`handler.stream_events()` yourself, and call `krun.observe(event)` on
each one. `AgentOutput.tool_calls` gives the whole batch already typed,
before dispatch — no correlation guesswork.

```python
from llama_index.core.agent.workflow import FunctionAgent
from sevenbox_adapters.llamaindex_adapter import sevenbox_llamaindex_run

with sevenbox_llamaindex_run() as krun:
    krun.session.start("check order 4471")
    agent = FunctionAgent(tools=[lookup_order], llm=your_llm)
    handler = agent.run("check order 4471")
    async for event in handler.stream_events():
        krun.observe(event)
    result = await handler
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified against the real installed `llama-index-core` package — this
is the exact pattern
[`tests/test_llamaindex_adapter.py`](../../tests/test_llamaindex_adapter.py)
exercises (with a network-free `FunctionCallingLLM` subclass standing
in for `your_llm`).

**Real limitation, adversarially verified:** don't share one session
across two independent, concurrently-running agent turns — event
consumption here is single-threaded by construction, and overlapping
turns corrupt each other's tracking. One session per run, or consume
several runs strictly sequentially.

## Durable tools

LlamaIndex keeps no record of a tool call that never returned. If the
process dies after a tool's external call and before the tool returns,
running the agent again calls the tool again. Checked with
llama-index-core 0.14.26: a refund tool killed right after paying, run
again, pays twice.

Make the external call a durable `sevenbox_sdk` call inside the tool:

```python
import json
from datetime import timedelta

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool
from warrant_core import SqliteWarrantStore
from sevenbox_sdk import (
    Found, NotFound, SevenboxSession, current_operation_id, irreversible, reconciler, tool,
)


@irreversible
@tool(durable=True, identity=["refund_request_id", "amount"])
def issue_refund(request, refund_request_id, amount):
    return payments.refund(refund_request_id, amount, idempotency_key=current_operation_id())


@reconciler(issue_refund, idempotency_window=timedelta(hours=24))
def check_refund(operation_id, request):
    found = payments.find_by_idempotency_key(operation_id)
    return Found(found) if found else NotFound()


async def main(message):
    with SqliteWarrantStore("sevenbox.db") as store, SevenboxSession(store=store) as session:
        request = session.axiom({"customer_message": message})

        def refund_customer(refund_request_id: str, amount: int) -> str:
            """Refund a customer."""
            return json.dumps(issue_refund(request, refund_request_id, amount).value)

        agent = FunctionAgent(tools=[FunctionTool.from_defaults(fn=refund_customer)], llm=your_llm)
        return await agent.run(message)
```

After a crash, reconcile before running the agent again:

```python
with SqliteWarrantStore("sevenbox.db") as store, SevenboxSession(store=store) as session:
    session.recover()   # asks check_refund whether RR-101 was paid
```

- The durable call has to descend from a recorded decision. Here that's
  the customer's message, recorded with `session.axiom()` before the run.
- When the outcome of an earlier attempt is unknown, the call raises
  `OperationAttemptedError` instead of paying. LlamaIndex doesn't stop the
  run on a tool exception: the refusal reaches the LLM as a failed tool
  result and the agent carries on. The payment isn't repeated. After
  `session.recover()` the same call returns the recorded result instead.
- LlamaIndex runs sync tools on a worker thread. With `SqliteWarrantStore`
  that needs warrant-core 0.2.1 or later; 0.2.0 raised
  `sqlite3.ProgrammingError` there. Async tools, and `PostgresWarrantStore`,
  work with either.

[`tests/test_llamaindex_durable.py`](../../tests/test_llamaindex_durable.py)
runs this with a real `FunctionAgent`, a scripted LLM and a real process
kill, for both a sync and an async tool.
Two calls asked for in the same turn run on worker threads too, and each
pays once
([`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py)).
How the other frameworks compare: [durable tools](durable-tools.md).
