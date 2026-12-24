# LangGraph

```bash
pip install "sevenbox[langgraph] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install).

Two changes to an existing LangGraph app: wrap each `add_node` call,
wrap the `.invoke()` call site. Node bodies are untouched.

```python
from langgraph.graph import END, START, StateGraph
from warrant_core import SourceKind
from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run


def lookup_order(state):
    return {"order": {"status": "shipped"}}


g = StateGraph(dict)
g.add_node("lookup_order", sevenbox_node(lookup_order, source_kind=SourceKind.TOOL))
g.add_edge(START, "lookup_order")
g.add_edge("lookup_order", END)
compiled = g.compile()

with sevenbox_run() as krun:
    compiled.invoke({})

for w in krun.session.frontier().live:
    print(w.content)
```

Verified by running this exact snippet against the installed
`langgraph` package. `source_kind` defaults to `SourceKind.TOOL`
(effectful) — pass `source_kind=SourceKind.DERIVED` for a node you know
is pure.

**Known limitation:** this is a linear-chain model. If LangGraph runs
two nodes concurrently from the same state, both get chained onto
whichever "latest" Warrant happened to land first — not a faithful
causal graph of a genuinely branching run.

## Durable nodes

LangGraph saves a checkpoint after each node, not inside one. If the
process dies after a node's external call and before the node returns,
resuming the thread runs the whole node again and the call goes out a
second time. Checked with langgraph 1.3.5 and its SQLite checkpointer: a
refund node killed right after paying, resumed with `invoke(None, config)`,
pays twice.

`durable=True` makes that node record each attempt before it runs, the
same way `@tool(durable=True)` does in the SDK. In the snippet, `payments`
stands for your payment provider's client.
[`examples/durable_payment_langgraph.py`](../../examples/durable_payment_langgraph.py)
is the same graph as a script you can run, with a fake client that writes
every payment to a file, a process killed right after paying, and the
count at the end, two payments with an ordinary node and one with
`durable=True`.

```python
from datetime import timedelta
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from warrant_core import ReversibilityClass, SqliteWarrantStore
from sevenbox_adapters.langgraph_adapter import sevenbox_node, sevenbox_run
from sevenbox_sdk import Found, NotFound, current_operation_id, reconciler


class Refund(TypedDict, total=False):
    refund_request_id: str
    order_id: str
    amount: int
    refunded: bool


def refund(state):
    payments.refund(state["order_id"], state["amount"],
                    idempotency_key=current_operation_id())
    return {"refunded": True}


refund_node = sevenbox_node(
    refund, reversibility=ReversibilityClass.IRREVERSIBLE,
    durable=True, identity=["refund_request_id", "order_id", "amount"],
)


@reconciler(refund_node, idempotency_window=timedelta(hours=24))
def check_refund(operation_id, request):
    found = payments.find_by_idempotency_key(operation_id)
    return Found({"refunded": True}) if found else NotFound()


g = StateGraph(Refund)
g.add_node("refund", refund_node)
g.add_edge(START, "refund")
g.add_edge("refund", END)
config = {"configurable": {"thread_id": "RR-101"}}

with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer, \
        SqliteWarrantStore("sevenbox.db") as store, sevenbox_run(store=store) as krun:
    app = g.compile(checkpointer=checkpointer)
    app.invoke({"refund_request_id": "RR-101", "order_id": "4471", "amount": 50}, config)
```

After a crash, reconcile before resuming the thread:

```python
with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer, \
        SqliteWarrantStore("sevenbox.db") as store, sevenbox_run(store=store) as krun:
    app = g.compile(checkpointer=checkpointer)
    krun.session.recover()      # asks check_refund whether RR-101 was paid
    app.invoke(None, config)    # answered from the record if it was
```

`SqliteSaver` comes from `pip install langgraph-checkpoint-sqlite`. Any
checkpointer works the same way, and so does running the graph again from
the start without one.

- `identity=` names the keys of the node's input state that make one
  operation different from another, or is a function of the state that
  returns a dict. The rules are the ones for `identity=` on a durable
  `@tool` in the [API reference](../api-reference.md#making-a-call-durable).
- `current_operation_id()` inside the node is the idempotency key to send.
  It stays the same across retries and restarts.
- When the node runs again with the same identity (a resumed thread, or a
  new thread for the same refund request), it doesn't run its body if the
  result is recorded. It returns the recorded result to LangGraph instead.
  If the outcome is unknown it raises `OperationAttemptedError` until
  `recover()` has asked the reconciler. If the target confirmed the call
  never happened, the node runs again with the same key.
- The result is recorded and a resumed run gets it back from the record,
  so a durable node should return JSON values (dicts, lists, strings,
  numbers, booleans, `None`).
- The reconciler gets the node's input state, after redaction, as
  `request`. `Found(response)` takes the update the node would have
  returned.
- A durable node needs a persistent store. The in-memory store is rejected
  with an error. `krun.session.operations()` lists every durable operation
  in the store with its state.
- Two workers can resume the same checkpoint at the same moment, and
  LangGraph runs the node in both. With `durable=True` one of them makes the
  call and the other gets `OperationAttemptedError` before calling. In the
  snippet above that holds for processes on one machine, from warrant-core
  0.2.6. For containers or several machines, use `PostgresWarrantStore`.
  When workers share a store, pass `older_than` to `recover()`. See
  [Several workers](../api-reference.md#several-workers).
- LangGraph runs parallel branches on worker threads. With
  `SqliteWarrantStore` that needs warrant-core 0.2.1 or later; 0.2.0 raised
  `sqlite3.ProgrammingError` from any node in a parallel branch, durable or
  not.

Tested in
[`tests/test_langgraph_adapter_durable.py`](../../tests/test_langgraph_adapter_durable.py),
including a real process killed right after paying and resumed from
`SqliteSaver` in a new process: one payment with `durable=True`, two
without it.

Runnable durable example:
[`examples/durable_payment_langgraph.py`](../../examples/durable_payment_langgraph.py).
Two workers racing the same refund:
[`examples/durable_payment_two_workers.py`](../../examples/durable_payment_two_workers.py).
Full example with replay and compensation, without a durable node:
[`examples/refund_scenario_langgraph.py`](../../examples/refund_scenario_langgraph.py).
Branching/fan-out: [`examples/loan_review_scenario_langgraph_branching.py`](../../examples/loan_review_scenario_langgraph_branching.py).
