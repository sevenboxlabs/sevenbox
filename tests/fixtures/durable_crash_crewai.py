"""Child for test_durable_in_agent_tools.py: a real CrewAI Crew whose agent
has a scripted, network-free LLM (CrewAI's own BaseLLM extension point) that
asks for the refunds in REFUNDS. See durable_crash_common.py for the
arguments and the report. Two refunds asked at once run on CrewAI's own
ThreadPoolExecutor."""
import os

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
# Without this, the first run of a Crew asks "View trace? [y/N]" on stdout and
# waits 20 seconds for an answer.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import Agent, BaseLLM, Crew, Process, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402

from durable_crash_common import MESSAGE, REFUNDS, main, refund  # noqa: E402


class ScriptedLLM(BaseLLM):
    turn: int = 0

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        self.turn += 1
        if self.turn == 1:
            return [{"id": f"c{i}", "function": {"name": "refund_customer",
                                                 "arguments": {"refund_request_id": rr, "amount": amount}}}
                    for i, (rr, amount) in enumerate(REFUNDS)]
        return "done"

    async def acall(self, *args, **kwargs):
        return self.call(*args, **kwargs)

    def supports_stop_words(self) -> bool:
        return False

    def supports_function_calling(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return 8192


@tool("refund_customer")
def refund_customer(refund_request_id: str, amount: int) -> str:
    """Refund a customer."""
    return refund(refund_request_id, amount)


def run_agent():
    agent = Agent(role="Support", goal="Refund customers", backstory="B",
                  llm=ScriptedLLM(model="scripted"), tools=[refund_customer], cache=False)
    task = Task(description=MESSAGE, expected_output="done", agent=agent)
    Crew(agents=[agent], tasks=[task], process=Process.sequential).kickoff()


main(run_agent)
