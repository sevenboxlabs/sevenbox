"""Child for test_durable_in_agent_tools.py: a real Google ADK LlmAgent run
by a real Runner, with a scripted, network-free BaseLlm that asks for the
refunds in REFUNDS. See durable_crash_common.py for the arguments and the
report. The parallel style also sets RunConfig.tool_thread_pool_config, so
the sync tool calls run on ADK's thread pool instead of the event loop."""
import logging
from typing import Any

from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig, ToolThreadPoolConfig
from google.adk.models import BaseLlm, LlmResponse
from google.adk.sessions import InMemorySessionService
from google.genai import types

from durable_crash_common import MESSAGE, REFUNDS, STYLE, main, refund

logging.disable(logging.CRITICAL)  # ADK logs a full traceback for a tool error


class ScriptedLlm(BaseLlm):
    model: str = "scripted"
    turn: Any = 0

    async def generate_content_async(self, llm_request, stream: bool = False):
        self.turn += 1
        if self.turn == 1:
            parts = [types.Part(function_call=types.FunctionCall(
                id=f"c{i}", name="refund_customer", args={"refund_request_id": rr, "amount": amount}))
                for i, (rr, amount) in enumerate(REFUNDS)]
        else:
            parts = [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts), turn_complete=True)


if STYLE == "async":
    async def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)
else:
    def refund_customer(refund_request_id: str, amount: int) -> str:
        """Refund a customer."""
        return refund(refund_request_id, amount)


def run_agent():
    agent = LlmAgent(name="support_agent", model=ScriptedLlm(), tools=[refund_customer])
    sessions = InMemorySessionService()
    session = sessions.create_session_sync(app_name="refunds", user_id="u1")
    runner = Runner(app_name="refunds", agent=agent, session_service=sessions)
    config = RunConfig(tool_thread_pool_config=ToolThreadPoolConfig(max_workers=4)) \
        if STYLE == "parallel" else RunConfig()
    for _ in runner.run(user_id="u1", session_id=session.id, run_config=config,
                        new_message=types.Content(role="user", parts=[types.Part(text=MESSAGE)])):
        pass


main(run_agent)
