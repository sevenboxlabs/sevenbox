"""Child for test_durable_in_agent_tools.py: a real smolagents
ToolCallingAgent with a scripted, network-free Model that asks for the
refunds in REFUNDS. See durable_crash_common.py for the arguments and the
report. smolagents tools are sync only."""
from smolagents import ChatMessage, ChatMessageToolCall, Model, ToolCallingAgent, tool
from smolagents.models import ChatMessageToolCallFunction

from durable_crash_common import MESSAGE, REFUNDS, main, refund


@tool
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer.

    Args:
        refund_request_id: the refund request id
        amount: the amount to refund
    """
    return refund(refund_request_id, amount)


def _call(call_id, name, arguments):
    return ChatMessageToolCall(id=call_id, type="function",
                               function=ChatMessageToolCallFunction(name=name, arguments=arguments))


class ScriptedModel(Model):
    def __init__(self):
        super().__init__()
        self.turn = 0

    def generate(self, messages, stop_sequences=None, response_format=None,
                 tools_to_call_from=None, **kwargs):
        self.turn += 1
        if self.turn == 1:
            calls = [_call(f"c{i}", "refund_customer", {"refund_request_id": rr, "amount": amount})
                     for i, (rr, amount) in enumerate(REFUNDS)]
        else:
            calls = [_call("final", "final_answer", {"answer": "done"})]
        return ChatMessage(role="assistant", content=None, tool_calls=calls)


def run_agent():
    ToolCallingAgent(tools=[refund_customer], model=ScriptedModel(), max_steps=4).run(MESSAGE)


main(run_agent)
