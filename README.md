<p align="center">
  <img src="docs/images/banner.png" alt="Sevenbox" width="600">
</p>

# Sevenbox

Sevenbox is causal audit infrastructure for AI agent decisions. A Warrant
records why a decision was made: the specific prior claims it depended on,
and whether acting on it can be undone. Every call your agent makes
becomes one, automatically, the moment you wrap it. When a belief your
agent acted on turns out to be wrong, Sevenbox finds exactly what still
needs fixing — not by searching logs, by walking the causal chain.

This repo is the open-core layer: the SDK, 14 framework adapters, the
local Operations Center UI, and examples. It depends on `warrant-core`,
a separate, compiled engine package — not on PyPI, distributed as a
GitHub Release of this repo (see [Install](#install) and
[License](#license)).

![Execution Graph: the Operations Center view of one run's decisions, shown as a causal graph connecting an axiom, an oracle inference, tool calls, derived claims and a human-reviewed step.](docs/images/execution-graph.png)

The local Operations Center UI (`sevenbox ops`) ships with this repo —
every run your agent makes, with the causal graph above.

## Install

Neither package is on PyPI yet. Both come from this repo.

**1. Install the compiled `warrant-core` engine.** Go to this repo's
[Releases page](https://github.com/sevenboxlabs/sevenbox/releases/tag/v0.2.0)
and download the wheel matching your OS and Python version (3.10-3.13),
then:

```bash
pip install warrant_core-0.2.0-<your-platform-and-python-tag>.whl
```

Wheels are built for macOS (arm64), Linux (manylinux x86_64), and Windows
(AMD64) — e.g. `warrant_core-0.2.0-cp312-cp312-macosx_11_0_arm64.whl` for
macOS on Python 3.12, or `...-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`
for Linux, or `...-win_amd64.whl` for Windows.

**2. Install `sevenbox` itself**, directly from this repo:

```bash
pip install git+https://github.com/sevenboxlabs/sevenbox.git
```

Or, if you've already cloned it:

```bash
pip install .
```

pip resolves `sevenbox`'s `warrant-core>=0.2.0` requirement against the
wheel you installed in step 1 and won't try to reach PyPI for it.

The first time you `import warrant_core`, you'll be shown its evaluation
terms and asked to press Enter to accept. For CI or non-interactive use,
set `SEVENBOX_ACCEPT_TERMS=1` instead.

## Quickstart

```python
from sevenbox_sdk import SevenboxSession, derive, irreversible, oracle, tool

@oracle
def infer_intent(ticket):
    return {"intent": "refund_request", "order_id": ticket["order_id"]}

@tool
def lookup_order(order_id):
    return {"status": "shipped"}

@derive
def eligibility(order):
    return {"eligible": order["status"] == "shipped"}

@irreversible
@derive
def refund_action(elig):
    return {"action": "refund_action(4471)"} if elig["eligible"] else None

with SevenboxSession() as session:
    ticket = session.axiom({"order_id": "4471"})
    action = refund_action(eligibility(lookup_order(infer_intent(ticket)["order_id"])))
    for w in session.frontier().live:
        print(w.content)
```

See [`docs/quickstart.md`](docs/quickstart.md) for the replay example and
a real-framework (LangGraph) walkthrough.

## Supported frameworks

Validated against 14 real agent frameworks, plus the case of running no
framework at all (`sevenbox_sdk`'s own decorators, directly — no adapter
needed): LangGraph, OpenAI Agents SDK, PydanticAI, CrewAI, Deep Agents,
Microsoft Agent Framework, Mastra, OpenHands, LlamaIndex Agents,
Smolagents, Letta, Google ADK, AWS Strands Agents, Haystack Agents. A
10-15 line usage page for each lives in [`docs/adapters/`](docs/adapters/).

## Resolving obligations

Finding a pending compensation obligation is half the story;
`session.discharge()` resolves one, either because a compensating
action was actually taken or because it turned out not to need one.
Once discharged, it stops showing up as pending. See
[`examples/discharge_obligation.py`](examples/discharge_obligation.py)
and [`docs/api-reference.md`](docs/api-reference.md) for both cases
end to end.

## Durable operations

An ordinary call is recorded after it returns. If the process dies in
between, the action happened and nothing says so: a re-run performs it
again, and a later correction reports nothing to compensate. Durable
calls record the intent first:

```python
from datetime import timedelta
from sevenbox_sdk import (
    Found, NotFound, current_operation_id, irreversible, reconciler, tool,
)

@irreversible
@tool(durable=True, identity=["order_id", "amount"])
def issue_refund(decision, order_id, amount, requested_at):
    return payments.refund(order_id, amount, idempotency_key=current_operation_id())

@reconciler(issue_refund, idempotency_window=timedelta(hours=24))
def check_refund(operation_id, request):
    found = payments.find_by_idempotency_key(operation_id)
    return Found(found) if found else NotFound()
```

**Recommended for any action with financial effects.** Durable is opt-in
(`durable=True`); without it a call behaves exactly as before.

- `identity=` is required: the arguments that make one operation
  different from another. Leave out volatile fields (timestamps,
  request ids); they never reach the operation id. Two calls with the
  same identity are the same operation, so the second one doesn't run.
  It's answered from the record once the first is confirmed, and refused
  while the first one's outcome is unknown. Identity values count by value:
  an agent that re-reads the same order after a restart (a new record,
  a new timestamp) still gets the same operation. Pass
  `identity_provenance=True` only if the same values coming from a
  different decision should be a different operation.
- The intent is committed to the store before the call is made, so a
  persistent store is required (`SqliteWarrantStore`). The in-memory
  store is rejected.
- After a restart, `session.recover()` asks each registered reconciler
  whether an attempted operation happened. `Found` records the outcome,
  `NotFound` allows a retry with the same operation id, and `Unknown`
  leaves it for a person (`session.resolve_operation(...)`).
- Idempotency keys don't last forever: Stripe keeps them for 24 hours.
  Outside the window a `NotFound` no longer proves the operation never
  happened, so it's treated as `Unknown`, unless the reconciler is
  `authoritative=True`, meaning it reads the target system's own record
  of what happened rather than a key cache.
- `session.compensate(obligation, action, reason=...)` runs a durable
  compensating action and discharges the obligation. It's safe to call
  again after a crash.

The Operations Center shows attempted and unresolved operations as an
alert. See `docs/api-reference.md` for the full surface.

## Validation

**271** tests in this repo, covering the SDK and all 14 adapters, pass
against the real installed framework packages — no network, no API keys.
The full suite, including `warrant_core`/`warrant_runtime` themselves
(private, not in this repo), is **462** tests.

## See it running

```bash
sevenbox init    # writes a real, runnable starter script
python my_agent.py
sevenbox ops     # opens a local Operations Center over whatever store you point it at
```

More at [sevenbox.dev](https://sevenbox.dev).

## License

The SDK, adapters, and demo in this repo are licensed under
[Apache 2.0](LICENSE). The `warrant-core` engine is distributed
separately as a compiled binary, under its own evaluation terms
(`TERMS.md`, included with that package) — not open source, not yet
licensed for redistribution.

## Contact

julian@sevenbox.dev
