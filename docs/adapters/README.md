# Framework adapters

Fourteen adapters, one per agent framework Sevenbox has been integrated
against. Each page here is a short, practical "how do I use this"
guide — install command, the two or three lines that change in your
existing code, and what you get back. None of these pages cover *why*
each adapter is built the way it is, what real bugs were found
integrating it, or how its concurrency model was verified — that
detail lives in `docs/framework-integration-log.md` (internal, not
needed to use any of this).

Every snippet on these pages is a verified excerpt of a real pattern —
either run directly against the installed package while writing this
documentation, or drawn word-for-word from that adapter's own module
docstring and cross-checked against its real, passing test file
(`tests/test_<name>_adapter.py`). Where a framework needs real
model/tool scaffolding to run at all (most of them), the page shows
the Sevenbox-specific wiring and points to the test file for a complete,
runnable, network-free reference.

Every adapter installs the same way, after the compiled `warrant-core` wheel
from the [README](../../README.md#install):

```bash
pip install "sevenbox[<extra>] @ git+https://github.com/sevenboxlabs/sevenbox.git"
```

| Framework | Extra | Page |
|---|---|---|
| LangGraph | `[langgraph]` | [langgraph.md](langgraph.md) |
| OpenAI Agents SDK | `[openai-agents]` | [openai-agents.md](openai-agents.md) |
| PydanticAI | `[pydantic-ai]` | [pydantic-ai.md](pydantic-ai.md) |
| CrewAI | `[crewai]` | [crewai.md](crewai.md) |
| Deep Agents | `[deep-agents]` | [deep-agents.md](deep-agents.md) |
| Microsoft Agent Framework | `[agent-framework]` | [agent-framework.md](agent-framework.md) |
| Mastra | — (log importer, no Python extra; see page) | [mastra.md](mastra.md) |
| OpenHands | `[openhands]` | [openhands.md](openhands.md) |
| LlamaIndex Agents | `[llamaindex]` | [llamaindex.md](llamaindex.md) |
| Smolagents | `[smolagents]` | [smolagents.md](smolagents.md) |
| Letta | `[letta]` | [letta.md](letta.md) |
| Google ADK | `[google-adk]` | [google-adk.md](google-adk.md) |
| AWS Strands Agents | `[strands]` | [strands.md](strands.md) |
| Haystack Agents | `[haystack]` | [haystack.md](haystack.md) |

Calls with real side effects (payments, refunds, emails) inside a tool:
see [durable tools](durable-tools.md), which covers what each framework
does when its process dies mid call.

No framework at all? See the [quickstart](../quickstart.md) — `sevenbox_sdk`'s
own decorators need no adapter and no extra install.
