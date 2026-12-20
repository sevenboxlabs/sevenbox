"""Child for test_durable_in_agent_tools.py: a real Deep Agents agent
(create_deep_agent) with a scripted, network-free chat model that asks for
the refunds in REFUNDS. See durable_crash_common.py for the arguments and
the report. The async style runs the agent with ainvoke()."""
import asyncio

from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


if STYLE == "async":
    @tool
    async def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)
else:
    @tool
    def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)


def run_agent():
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[
            {"name": "refund_customer", "args": {"refund_request_id": rr, "amount": amount}, "id": f"c{i}"}
            for i, (rr, amount) in enumerate(REFUNDS)]),
        AIMessage(content="done"),
    ])
    agent = create_deep_agent(model=model, tools=[refund_customer])
    request = {"messages": [{"role": "user", "content": MESSAGE}]}
    if STYLE == "async":
        asyncio.run(agent.ainvoke(request))
    else:
        agent.invoke(request)


main(run_agent)
