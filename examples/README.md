# Examples

Have your own agent already? Start here, not at the top of `README.md`.

| If you have... | Look at |
|---|---|
| Nothing yet, want the fastest path | `sevenbox init` (see the Quickstart in the main `README.md`) |
| A payment, or any action that must not happen twice after a crash | `durable_payment_langgraph.py`. Kills a real process right after a refund is paid and resumes the LangGraph thread in a new one. An ordinary node pays twice, a `durable=True` node pays once. For durable tools inside other agent frameworks, see [`docs/adapters/durable-tools.md`](../docs/adapters/durable-tools.md). |
| Several workers that can pick up the same job | `durable_payment_two_workers.py`. Two real processes resume the same LangGraph refund, and both hear "not found" from the provider before either one sends it. An ordinary node pays twice, a `durable=True` node pays once. Runs on SQLite, or on Postgres with `--postgres` and a connection string. |
| A LangGraph graph | `refund_scenario_langgraph.py`. Two changes to an existing graph, `sevenbox_node()` around each node and `sevenbox_run()` around `invoke()`. For conditional edges, `loan_review_scenario_langgraph_branching.py`. |
| An OpenAI Agents SDK agent | `refund_scenario_openai_agents.py`. `@sevenbox_tool` under each `@function_tool` and `sevenbox_agent_run()` around `Runner.run()`, with a real tool-calling loop through an offline `Model`. For parallel tool calls, `refund_scenario_openai_agents_parallel_kyc.py` (`hooks=krun.hooks`). |
| A PydanticAI agent | `refund_and_parallel_kyc_pydantic_ai.py`. `@sevenbox_tool` under `@agent.tool` and `sevenbox_agent_run()` around the run, including parallel tool calls. |
| A CrewAI crew | `loan_review_crewai.py`. `krun.wrap(crew)` before `crew.kickoff()`. |
| No framework, plain Python functions | `refund_scenario_sdk.py`. The `sevenbox_sdk` decorators, `@oracle`, `@tool`, `@derive` and `@irreversible`. |
| Pending compensation obligations to resolve | `discharge_obligation.py`. `session.discharge()` after a correction leaves an irreversible action owing one. |
| Interest in what's underneath the SDK | `refund_scenario.py`. Warrants built by hand, no SDK at all. |
| A second, unrelated domain for comparison | `kyc_scenario.py`. Same vocabulary, nothing in it is refund specific. |

Every file is a complete script that runs offline, with no network and no
API keys. The CrewAI and OpenAI Agents SDK ones turn off what those
frameworks send by default. The framework examples need that framework's extra. From a clone
of this repo:

```bash
pip install warrant-core --no-index --find-links https://github.com/sevenboxlabs/sevenbox/releases/expanded_assets/v0.2.6
pip install -e ".[langgraph]" langgraph-checkpoint-sqlite
python examples/durable_payment_langgraph.py
python examples/durable_payment_two_workers.py
python examples/refund_scenario_langgraph.py
```

The first line picks the compiled engine wheel for your platform from the
release, never from PyPI. The other extras are `openai-agents`, `pydantic-ai` and
`crewai`, and `refund_scenario_sdk.py`, `refund_scenario.py`,
`kyc_scenario.py` and `discharge_obligation.py` need none.

For seven more reference domains (security incident, procurement,
deployment, customer support, document review, plus refund and KYC) with
real conflicts, redactions, branching and compensation already wired into
the Operations Center, run `sevenbox ops` and open any of them from
"Open System...". No code is needed to see one.
