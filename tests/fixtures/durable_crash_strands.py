"""Child for test_durable_in_agent_tools.py: a real Strands Agent with a
scripted, network-free Model (emitting Strands' own streaming events) that
asks for the refunds in REFUNDS. See durable_crash_common.py for the
arguments and the report. The sync and parallel styles call the agent
directly, agent(message); the async style awaits invoke_async()."""
import asyncio
import json

from strands import Agent, tool
from strands.models.model import Model

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


def _block(index, start, delta):
    return [{"contentBlockStart": {"contentBlockIndex": index, "start": start}},
            {"contentBlockDelta": {"contentBlockIndex": index, "delta": delta}},
            {"contentBlockStop": {"contentBlockIndex": index}}]


class ScriptedModel(Model):
    def __init__(self):
        self.turn = 0

    def get_config(self):
        return {}

    def update_config(self, **kwargs):
        pass

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.turn += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.turn == 1:
            for i, (rr, amount) in enumerate(REFUNDS):
                for event in _block(i, {"toolUse": {"toolUseId": f"c{i}", "name": "refund_customer"}},
                                    {"toolUse": {"input": json.dumps(
                                        {"refund_request_id": rr, "amount": amount})}}):
                    yield event
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            for event in _block(0, {}, {"text": "done"}):
                yield event
            yield {"messageStop": {"stopReason": "end_turn"}}

    async def structured_output(self, *args, **kwargs):
        raise NotImplementedError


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
    agent = Agent(model=ScriptedModel(), tools=[refund_customer], callback_handler=None)
    if STYLE == "async":
        asyncio.run(agent.invoke_async(MESSAGE))
    else:
        agent(MESSAGE)


main(run_agent)
