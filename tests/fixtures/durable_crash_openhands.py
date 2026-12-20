"""Child for test_durable_in_agent_tools.py: a real OpenHands Agent and
Conversation whose refund tool is a real ToolDefinition/ToolExecutor, with
the LLM call replaced at openhands.sdk.llm.llm.litellm_completion by a
scripted, network-free function that asks for the refunds in REFUNDS. See
durable_crash_common.py for the arguments and the report. OpenHands
executors are sync only."""
import json
import os

os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")

import openhands.sdk.llm.llm as llm_module  # noqa: E402
from litellm.types.utils import (  # noqa: E402
    ChatCompletionMessageToolCall, Choices, Function, Message, ModelResponse,
)
from openhands.sdk import LLM, Agent, Conversation, Tool, ToolDefinition, register_tool  # noqa: E402
from openhands.sdk.tool import ToolExecutor  # noqa: E402
from openhands.sdk.tool.schema import Action, Observation  # noqa: E402
from pydantic import Field  # noqa: E402

from durable_crash_common import MESSAGE, REFUNDS, WORK, main, refund  # noqa: E402


class RefundCustomerAction(Action):
    refund_request_id: str = Field(description="refund request id")
    amount: int = Field(description="amount to refund")


class RefundCustomerObservation(Observation):
    result: str

    @property
    def agent_observation(self):
        return [{"type": "text", "text": self.result}]


class RefundCustomerExecutor(ToolExecutor):
    def __call__(self, action: RefundCustomerAction, conversation=None) -> RefundCustomerObservation:
        return RefundCustomerObservation(result=refund(action.refund_request_id, action.amount))


# OpenHands names the tool after this class (RefundCustomerTool -> refund_customer),
# not after the name passed to the constructor (seen with openhands-sdk 1.50.1).
class RefundCustomerTool(ToolDefinition[RefundCustomerAction, RefundCustomerObservation]):
    @classmethod
    def create(cls, conv_state=None, **params):
        return [cls(name="refund_customer", description="Refund a customer",
                    action_type=RefundCustomerAction, observation_type=RefundCustomerObservation,
                    executor=RefundCustomerExecutor())]


register_tool("refund_customer", RefundCustomerTool)


def _response(response_id, *, tool_calls=None, text=None, finish_reason):
    return ModelResponse(id=response_id, created=0, model="scripted", object="chat.completion",
                         choices=[Choices(finish_reason=finish_reason, index=0, message=Message(
                             role="assistant", content=text, tool_calls=tool_calls))])


turn = 0


def scripted_completion(**kwargs):
    global turn
    turn += 1
    if turn == 1:
        return _response("r1", finish_reason="tool_calls", tool_calls=[
            ChatCompletionMessageToolCall(id=f"c{i}", type="function", function=Function(
                name="refund_customer", arguments=json.dumps({"refund_request_id": rr, "amount": amount})))
            for i, (rr, amount) in enumerate(REFUNDS)])
    return _response(f"r{turn}", text="done", finish_reason="stop")


def run_agent():
    llm_module.litellm_completion = scripted_completion
    agent = Agent(llm=LLM(model="scripted/model", usage_id="refunds"), tools=[Tool(name="refund_customer")])
    conversation = Conversation(agent=agent, workspace=WORK, visualizer=None)
    conversation.send_message(MESSAGE)
    conversation.run()


main(run_agent)
