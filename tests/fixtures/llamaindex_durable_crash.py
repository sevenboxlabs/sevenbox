"""
Child process for test_llamaindex_durable.py: a real LlamaIndex FunctionAgent
whose refund tool makes a durable sevenbox_sdk call, driven by a scripted,
network-free LLM that asks for one refund.

    python llamaindex_durable_crash.py <run|recover> <durable 0|1> <crash 0|1> <sync|async> <workdir>

With crash=1 the process dies (os._exit) right after the payment is in the
ledger and before the tool returns. The ledger is its own SQLite file,
committed before the crash, standing in for the payment provider.
"""
import asyncio
import json
import os
import sqlite3
import sys
from datetime import timedelta

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.agent.workflow.workflow_events import ToolCallResult
from llama_index.core.llms import ChatMessage, ChatResponse, LLMMetadata
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.tools import FunctionTool

from warrant_core import SqliteWarrantStore
from sevenbox_sdk import (
    Found, NotFound, SevenboxSession, current_operation_id, irreversible, reconciler, tool,
)

step, durable, crash, style, work = (
    sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1", sys.argv[4], sys.argv[5])
LEDGER = os.path.join(work, "payments.db")


def ledger():
    conn = sqlite3.connect(LEDGER)
    conn.execute("CREATE TABLE IF NOT EXISTS paid (key TEXT, refund_request_id TEXT, amount INTEGER)")
    return conn


def send_payment(key, refund_request_id, amount):
    with ledger() as conn:
        conn.execute("INSERT INTO paid VALUES (?, ?, ?)", (key, refund_request_id, amount))
    conn.close()
    if crash:
        os._exit(17)
    return {"refunded": refund_request_id, "amount": amount}


if durable:
    @irreversible
    @tool(durable=True, identity=["refund_request_id", "amount"])
    def issue_refund(request, refund_request_id, amount):
        return send_payment(current_operation_id(), refund_request_id, amount)

    @reconciler(issue_refund, idempotency_window=timedelta(hours=24))
    def check_refund(operation_id, request):
        conn = ledger()
        row = conn.execute("SELECT refund_request_id, amount FROM paid WHERE key = ?",
                           (operation_id,)).fetchone()
        conn.close()
        return Found({"refunded": row[0], "amount": row[1]}) if row else NotFound()
else:
    def issue_refund(request, refund_request_id, amount):
        return send_payment(None, refund_request_id, amount)


def make_tool(request):
    """The LlamaIndex tool. The durable call needs a recorded decision to
    descend from; here it's the customer's message, recorded before the run."""
    def refund(refund_request_id, amount):
        result = issue_refund(request, refund_request_id, amount)
        return json.dumps(getattr(result, "value", result))

    if style == "async":
        async def refund_customer(refund_request_id: str, amount: int) -> str:
            """Refund a customer."""
            return refund(refund_request_id, amount)
    else:
        def refund_customer(refund_request_id: str, amount: int) -> str:
            """Refund a customer."""
            return refund(refund_request_id, amount)
    return refund_customer


class ScriptedLLM(FunctionCallingLLM):
    turn: int = 0

    @property
    def metadata(self):
        return LLMMetadata(is_function_calling_model=True)

    def _next(self):
        self.turn += 1
        if self.turn == 1:
            return ChatResponse(message=ChatMessage(role="assistant", content=""), raw={"tool_calls": [
                {"id": "c1", "name": "refund_customer", "kwargs": {"refund_request_id": "RR-101", "amount": 50}}]})
        return ChatResponse(message=ChatMessage(role="assistant", content="done"), raw={"tool_calls": []})

    async def achat(self, messages, **kwargs):
        return self._next()

    def chat(self, messages, **kwargs):
        return self._next()

    async def astream_chat(self, *a, **k):
        raise NotImplementedError

    def stream_chat(self, *a, **k):
        raise NotImplementedError

    async def acomplete(self, *a, **k):
        raise NotImplementedError

    def complete(self, *a, **k):
        raise NotImplementedError

    async def astream_complete(self, *a, **k):
        raise NotImplementedError

    def stream_complete(self, *a, **k):
        raise NotImplementedError

    def get_tool_calls_from_response(self, response, error_on_no_tool_call=True, **kwargs):
        return [ToolSelection(tool_id=c["id"], tool_name=c["name"], tool_kwargs=c["kwargs"])
                for c in (response.raw or {}).get("tool_calls", [])]

    def _prepare_chat_with_tools(self, tools, user_msg=None, chat_history=None, verbose=False,
                                 allow_parallel_tool_calls=False, **kwargs):
        return {"messages": chat_history or []}


async def run_agent(request):
    agent = FunctionAgent(tools=[FunctionTool.from_defaults(fn=make_tool(request))],
                          llm=ScriptedLLM(), streaming=False)
    handler = agent.run("Please refund RR-101, $50")
    results = []
    async for event in handler.stream_events():
        if isinstance(event, ToolCallResult):
            results.append({"is_error": event.tool_output.is_error,
                            "content": str(event.tool_output.content)})
    await handler
    return results


with SqliteWarrantStore(os.path.join(work, "sevenbox.db")) as store, SevenboxSession(store=store) as session:
    if step == "run":
        request = session.axiom({"customer_message": "Please refund RR-101, $50"})
        print(json.dumps({"tool_results": asyncio.run(run_agent(request))}))
    else:
        statuses = session.recover()   # asks check_refund whether RR-101 was paid
        print(json.dumps({"states": [s.state.value for s in statuses]}))
