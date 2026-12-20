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
[Releases page](https://github.com/sevenboxlabs/sevenbox/releases/tag/v0.2.2)
and download the wheel matching your OS and Python version (3.10-3.13),
then:

```bash
pip install warrant_core-0.2.2-<your-platform-and-python-tag>.whl
```

Wheels are built for macOS (arm64), Linux (manylinux x86_64), and Windows
(AMD64) — e.g. `warrant_core-0.2.2-cp312-cp312-macosx_11_0_arm64.whl` for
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

pip resolves `sevenbox`'s `warrant-core>=0.2.2,<0.3` requirement against the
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

If the process dies right after an action goes out and before Sevenbox
records it, an ordinary call leaves no trace of that action, and running
the flow again performs it a second time. Durable calls prevent that. Mark
any call with real effects as durable and give it an identity.

```python
from datetime import timedelta
from sevenbox_sdk import (
    Found, NotFound, current_operation_id, irreversible, reconciler, tool,
)

@irreversible
@tool(durable=True, identity=["refund_request_id", "order_id", "amount"])
def issue_refund(decision, refund_request_id, order_id, amount, requested_at):
    return payments.refund(order_id, amount, idempotency_key=current_operation_id())

@reconciler(issue_refund, idempotency_window=timedelta(hours=24))
def check_refund(operation_id, request):
    found = payments.find_by_idempotency_key(operation_id)
    return Found(found) if found else NotFound()
```

**We recommend durable calls for any action with financial effects.** They
are opt in, and calls without `durable=True` behave exactly as before.

- **Identity.** `identity=` is required. List the arguments that make one
  operation different from another. Leave out values generated on each
  attempt, like a timestamp or a per-call request id. Keep in any id from
  your business that tells two legitimate operations apart, like a
  `refund_request_id`. Two calls with the same identity are the same
  operation, so the second one never performs the action again. For
  example, two $50 refunds to order 4471 with `refund_request_id` RR-101 and
  RR-102 are two operations, and both go out.
- **Store.** Durable calls need a persistent store, because the record of
  an attempt has to survive a crash. Use `SqliteWarrantStore` for one
  process, and `PostgresWarrantStore` when several processes or containers
  share the work, so a replacement container still finds the record. The
  in-memory store is rejected.
- **Idempotency key.** Inside the call, `current_operation_id()` returns an
  id that stays the same across retries and restarts. Send it to the
  target system as its idempotency key.
- **After a restart.** Call `session.recover()`. It asks each reconciler
  whether the operations that were in flight actually happened, and
  records the answer. Idempotency keys expire (Stripe keeps them for 24
  hours), so set `idempotency_window` to match your target system. If a
  reconciler can't reach its target, the others still run, and
  `recover()` then raises `RecoverError` naming the operations to check
  again later.
- **Inside agent tools.** The same durable call works inside the tools of
  eleven agent frameworks, including the ones that run tools on worker
  threads. [`docs/adapters/durable-tools.md`](docs/adapters/durable-tools.md)
  shows what each one does after a crash.
- **Compensation.** `session.compensate(obligation, action, reason=...)`
  runs a durable compensating action and resolves the obligation. It's
  safe to call again after a crash.

The Operations Center raises an alert for any operation whose outcome is
unknown and opens the Decision Browser filtered to them. See
[`docs/api-reference.md`](docs/api-reference.md) for every state, what it
means, and what to do in each case.

## Validation

**467 public tests.** They cover the SDK, all 14 adapters and the
Postgres store, and run against the real installed framework packages,
with no network and no API keys. Agent Framework's 16 run in an
environment of their own, because pip cannot resolve it alongside the
other frameworks; the other 451 run together. The Postgres tests start a
local PostgreSQL through `pgserver` (or use `SEVENBOX_TEST_POSTGRES_URL`),
and the LangGraph crash tests need `langgraph-checkpoint-sqlite`; without
them those tests are skipped. The engine has its own suite of 483 tests
in its private repo.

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
