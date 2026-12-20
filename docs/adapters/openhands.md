# OpenHands

```bash
pip install "sevenbox[openhands] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

Install the compiled `warrant-core` wheel for your platform first, as in the
[README](../../README.md#install). Neither package is on PyPI yet.

Wrap your `Conversation` run in `sevenbox_openhands_run()` and add
`krun.callback` to the conversation's `callbacks` list. Batches are
grouped by `ActionEvent.llm_response_id` — an exact signal, not a
timing heuristic.

```python
from openhands.sdk import Agent, Conversation
from sevenbox_adapters.openhands_adapter import sevenbox_openhands_run

with sevenbox_openhands_run() as krun:
    krun.session.start("check order 4471")
    conversation = Conversation(agent=your_agent, callbacks=[krun.callback])
    conversation.send_message("check order 4471")
    conversation.run()
    for w in krun.session.frontier().live:
        print(w.content)
```

Verified against the real installed `openhands-sdk` package — the
pattern above is the exact wiring exercised in
[`tests/test_openhands_adapter.py`](../../tests/test_openhands_adapter.py),
which drives a real `Agent`/`Conversation` through real tool
definitions with only the underlying `litellm` call faked (no network,
no API key). OpenHands tools need their own `Action`/`Observation`/
`ToolExecutor` classes regardless of Sevenbox — the test file has a
complete, minimal pair (`lookup_order`, `check_watchlist`) to copy from.

**Real, documented limitation:** no replay-without-execution support —
an architectural limitation of this integration, not merely
unimplemented.

## Durable tools

If the process dies after a tool's external call and before the tool
returns, OpenHands doesn't know the call went out: running the agent again
makes the call again. Make that call a durable
`sevenbox_sdk` call inside the tool, with `issue_refund`, its reconciler
and `session.recover()` exactly as in [durable tools](durable-tools.md):

```python
class RefundCustomerExecutor(ToolExecutor):
    def __call__(self, action, conversation=None):
        value = issue_refund(request, action.refund_request_id, action.amount).value
        return RefundCustomerObservation(result=json.dumps(value))
```

OpenHands runs executors on the conversation's own thread, one after the
other, even when the model asks for two calls at once. A call Sevenbox
refuses (the outcome of an earlier attempt is unknown) goes to the model as
an error and the conversation carries on; the refund isn't made twice.
OpenHands names a tool after its `ToolDefinition` class
(`RefundCustomerTool` becomes `refund_customer`). Checked with openhands-sdk
1.50.1 and a real process kill, in [`tests/test_durable_in_agent_tools.py`](../../tests/test_durable_in_agent_tools.py), which has the full tool.
