"""Child for test_durable_in_agent_tools.py: a real Microsoft Agent Framework
Agent with a scripted, network-free chat client (composing the framework's
own layers, as tests/test_agent_framework_adapter.py does) that asks for the
refunds in REFUNDS. See durable_crash_common.py for the arguments and the
report."""
import asyncio

from agent_framework import Agent, BaseChatClient, ChatResponse, Content, Message
from agent_framework._middleware import ChatMiddlewareLayer
from agent_framework._tools import FunctionInvocationLayer
from agent_framework.observability import ChatTelemetryLayer

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


class ScriptedClient(ChatMiddlewareLayer, FunctionInvocationLayer, ChatTelemetryLayer, BaseChatClient):
    async def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if len(list(messages)) == 1:
            return ChatResponse(response_id="turn-1", messages=[Message(role="assistant", contents=[
                Content.from_function_call(call_id=f"c{i}", name="refund_customer",
                                           arguments={"refund_request_id": rr, "amount": amount})
                for i, (rr, amount) in enumerate(REFUNDS)])])
        return ChatResponse(response_id="turn-2", messages=[Message(role="assistant", contents=["done"])])


if STYLE == "async":
    async def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)
else:
    def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)


def run_agent():
    agent = Agent(client=ScriptedClient(), name="support", tools=[refund_customer])
    asyncio.run(agent.run(MESSAGE))


main(run_agent)
