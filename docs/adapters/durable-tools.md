# Durable calls inside agent tools

If the process dies after a tool's external call (a payment, a refund, an
email) and before the tool returns, none of the agent frameworks below
knows the call went out. Running the agent again calls the tool again, and
the action happens twice. Each framework in the table was checked for
this with a refund tool killed right after paying and the agent run again
from the start. Resuming from a framework's own persisted sessions or
checkpoints wasn't tested.

Make the external call a durable `sevenbox_sdk` call inside the tool. The
same few lines work in every framework in the table:

```python
import json
from datetime import timedelta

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


with SqliteWarrantStore("sevenbox.db") as store, SevenboxSession(store=store) as session:
    request = session.axiom({"customer_message": message})

    def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return json.dumps(issue_refund(request, refund_request_id, amount).value)

    ...  # give refund_customer to the agent as a tool, then run the agent
```

After a crash, reconcile before running the agent again:

```python
with SqliteWarrantStore("sevenbox.db") as store, SevenboxSession(store=store) as session:
    session.recover()   # asks check_refund whether the refund went out
```

- The durable call has to descend from a recorded decision. Here that's
  the customer's message, recorded with `session.axiom()` before the run.
- When the outcome of an earlier attempt is unknown, the call raises
  `OperationAttemptedError` instead of paying again. After
  `session.recover()` the same call returns the recorded result.
- Several frameworks run tools on worker threads. The session reaches
  them in every framework below, and `SqliteWarrantStore` works there
  from warrant-core 0.2.1 (sevenbox requires 0.2.6).
- When several workers share a store, SQLite or Postgres, run
  `session.recover(older_than=...)` instead, so a call still in flight on
  another worker isn't reconciled. See the
  [API reference](../api-reference.md).

## What each framework does

"Worker thread" means a thread other than the one that called the agent.
"Refused call" is what the framework does with the `OperationAttemptedError`
of a call whose outcome is unknown. Either way the payment isn't repeated.

| Framework | Sync tool | Async tool | Two calls in one turn | Refused call | Checked with |
|---|---|---|---|---|---|
| OpenAI Agents SDK | worker thread | event loop | worker threads | goes to the model as a failed tool result | openai-agents 0.20.0 |
| PydanticAI | worker thread | event loop | worker threads | ends the run, `run_sync()` raises it | pydantic-ai 2.31.1 |
| CrewAI | worker thread | not tested | worker threads | goes to the model | crewai 1.15.52 |
| Deep Agents | worker thread | event loop (`ainvoke`) | worker threads | ends the run, `invoke()` raises it | deepagents 0.7.53 |
| Microsoft Agent Framework | worker thread | event loop | worker threads | goes to the model | agent-framework 1.29.0 |
| OpenHands | calling thread | sync only | one after the other, calling thread | goes to the model | openhands-sdk 1.50.1 |
| LlamaIndex Agents | worker thread | event loop | worker threads | goes to the model | llama-index-core 0.14.26 |
| Smolagents | calling thread | sync only | worker threads | goes to the model | smolagents 1.26.1 |
| Google ADK | worker thread | worker thread | worker threads, with `RunConfig.tool_thread_pool_config` | ends the run, `runner.run()` raises it (from google-adk 2.8) | google-adk 2.17.1 |
| AWS Strands Agents | worker thread | event loop | worker threads | goes to the model | strands-agents 1.70.0 |
| Haystack Agents | worker thread | worker thread (`run_async()`, sync tool) | worker threads | goes to the model | haystack-ai 3.4.1 |

Google ADK's sync `runner.run()` drives the agent on a thread of its own,
which is why even its async tools ran off the calling thread.

Where the framework ends the run, the exception comes out of your call to
the agent: catch `OperationAttemptedError` there, or run
`session.recover()` before starting the agent after a restart. Where it
goes to the model, the model sees the refusal text and may tell the user
the refund couldn't be made; it isn't made twice.

**LangGraph** checkpoints between nodes, so the unit there is the node,
not the tool: see [durable nodes](langgraph.md#durable-nodes).

**Not covered.** Mastra's tools run in Node, and `sevenbox_sdk` is
Python, so there's nothing on the Mastra side to make durable yet. Letta's
tools run by default inside the Letta server, outside your process. Letta
also has client-side tools (`client_tools`), which your own process runs
when the agent pauses for them; a durable call there is an ordinary Python
call, but it hasn't been run against a real Letta server, which needs
Postgres and isn't part of these tests.

## How it was checked

[`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py)
runs each framework's real agent loop with a scripted, network-free model,
one process per step, and kills the process with `os._exit` right after
the payment. For every framework it checks that without a durable call
the agent pays twice, that with one it pays once (the refused call, then
`session.recover()`, then the recorded result), and that two refunds asked
for in the same turn are each paid once. LlamaIndex's crash steps have
their own file,
[`tests/test_llamaindex_durable.py`](../../tests/test_llamaindex_durable.py),
which also checks what the LLM is shown.
