"""Child for test_durable_in_agent_tools.py: a real Haystack Agent with a
scripted, network-free chat generator that asks for the refunds in REFUNDS.
See durable_crash_common.py for the arguments and the report. The async
style awaits Agent.run_async()."""
import asyncio

from haystack import component
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage, ToolCall
from haystack.tools import tool

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


@component
class ScriptedGenerator:
    def __init__(self):
        self.turn = 0

    @component.output_types(replies=list)
    def run(self, messages, tools=None, **kwargs):
        self.turn += 1
        if self.turn == 1:
            reply = ChatMessage.from_assistant(text=None, tool_calls=[
                ToolCall(tool_name="refund_customer", id=f"c{i}",
                         arguments={"refund_request_id": rr, "amount": amount})
                for i, (rr, amount) in enumerate(REFUNDS)])
        else:
            reply = ChatMessage.from_assistant(text="done")
        return {"replies": [reply]}


@tool
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return refund(refund_request_id, amount)


def run_agent():
    agent = Agent(chat_generator=ScriptedGenerator(), tools=[refund_customer])
    messages = [ChatMessage.from_user(MESSAGE)]
    if STYLE == "async":
        asyncio.run(agent.run_async(messages=messages))
    else:
        agent.run(messages=messages)


main(run_agent)
