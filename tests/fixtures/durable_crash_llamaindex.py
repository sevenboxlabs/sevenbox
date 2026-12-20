"""Child for test_durable_in_agent_tools.py: a real LlamaIndex FunctionAgent
with a scripted, network-free LLM that asks for the refunds in REFUNDS. See
durable_crash_common.py for the arguments and the report. (The crash steps
are also covered, with more detail on what the LLM sees, by
test_llamaindex_durable.py and its own child.)"""
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import ChatMessage, ChatResponse, LLMMetadata
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.tools import FunctionTool

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


class ScriptedLLM(FunctionCallingLLM):
    turn: int = 0

    @property
    def metadata(self):
        return LLMMetadata(is_function_calling_model=True)

    def _next(self):
        self.turn += 1
        calls = [{"id": f"c{i}", "name": "refund_customer",
                  "kwargs": {"refund_request_id": rr, "amount": amount}}
                 for i, (rr, amount) in enumerate(REFUNDS)] if self.turn == 1 else []
        return ChatResponse(message=ChatMessage(role="assistant", content="" if calls else "done"),
                            raw={"tool_calls": calls})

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


if STYLE == "async":
    async def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)
else:
    def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)


async def _run():
    agent = FunctionAgent(tools=[FunctionTool.from_defaults(fn=refund_customer)],
                          llm=ScriptedLLM(), streaming=False)
    await agent.run(MESSAGE)


def run_agent():
    asyncio.run(_run())


main(run_agent)
