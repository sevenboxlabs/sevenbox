"""Child for test_durable_in_agent_tools.py: a real PydanticAI Agent with a
FunctionModel (network-free) that asks for the refunds in REFUNDS. See
durable_crash_common.py for the arguments and the report."""
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, RetryPromptPart, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund


def scripted(messages, info: AgentInfo) -> ModelResponse:
    answered = any(isinstance(p, (ToolReturnPart, RetryPromptPart))
                   for m in messages for p in getattr(m, "parts", []))
    if not answered:
        return ModelResponse(parts=[
            ToolCallPart(tool_name="refund_customer",
                         args={"refund_request_id": rr, "amount": amount}, tool_call_id=f"c{i}")
            for i, (rr, amount) in enumerate(REFUNDS)])
    return ModelResponse(parts=[TextPart(content="done")])


def run_agent():
    agent = Agent(FunctionModel(scripted))
    if STYLE == "async":
        @agent.tool_plain
        async def refund_customer(refund_request_id: str, amount: int) -> str:
            """Refund a customer."""
            return refund(refund_request_id, amount)
    else:
        @agent.tool_plain
        def refund_customer(refund_request_id: str, amount: int) -> str:
            """Refund a customer."""
            return refund(refund_request_id, amount)
    agent.run_sync(MESSAGE)


main(run_agent)
