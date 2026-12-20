"""Child for test_durable_in_agent_tools.py: a real OpenAI Agents SDK Agent
with a scripted, network-free Model that asks for the refunds in REFUNDS.
See durable_crash_common.py for the arguments and the report."""
import asyncio
import json

from agents import Agent, RunConfig, Runner, function_tool
from agents.models.interface import Model, ModelProvider, ModelResponse
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


class ScriptedModel(Model):
    def __init__(self):
        self.turn = 0

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id, conversation_id, prompt):
        self.turn += 1
        if self.turn == 1:
            calls = [ResponseFunctionToolCall(
                type="function_call", call_id=f"c{i}", name="refund_customer",
                arguments=json.dumps({"refund_request_id": rr, "amount": amount}))
                for i, (rr, amount) in enumerate(REFUNDS)]
            return ModelResponse(output=calls, usage=Usage(), response_id="r1")
        done = ResponseOutputMessage(
            id="r2", type="message", role="assistant", status="completed",
            content=[ResponseOutputText(type="output_text", text="done", annotations=[])])
        return ModelResponse(output=[done], usage=Usage(), response_id="r2")

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError


class Provider(ModelProvider):
    def __init__(self):
        self.model = ScriptedModel()   # one model for the whole run, so its script advances

    def get_model(self, model_name):
        return self.model


if STYLE == "async":
    async def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)
else:
    def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)


def run_agent():
    agent = Agent(name="Support", instructions="Refund customers.",
                  tools=[function_tool(refund_customer)])
    asyncio.run(Runner.run(agent, MESSAGE, run_config=RunConfig(model_provider=Provider())))


main(run_agent)
