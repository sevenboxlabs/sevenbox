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
a separate, compiled engine package that comes from this repo's GitHub
releases (see [Install](#install) and [License](#license)). The
`warrant-core` on PyPI is not the engine. It is a small package that only
checks the record ids of a store.

![Execution Graph: the Operations Center view of one run's decisions, shown as a causal graph connecting an axiom, an oracle inference, tool calls, derived claims and a human-reviewed step.](docs/images/execution-graph.png)

The local Operations Center UI (`sevenbox ops`) ships with this repo —
every run your agent makes, with the causal graph above.

## Install

Both packages come from this repo, in two commands:

```bash
pip install warrant-core --no-index --find-links https://github.com/sevenboxlabs/sevenbox/releases/expanded_assets/v0.2.6
pip install "sevenbox @ git+https://github.com/sevenboxlabs/sevenbox.git@v0.2.6"
```

The first command picks the compiled `warrant-core` engine for your
platform from the [v0.2.6 release](https://github.com/sevenboxlabs/sevenbox/releases/tag/v0.2.6).
Wheels are built for macOS (arm64), Linux (manylinux x86_64) and Windows
(AMD64), for Python 3.10 to 3.13. `--no-index` makes pip take the engine
only from the release, because the engine isn't published on PyPI. The second command installs Sevenbox and finds the engine
already there. Add extras the usual way, for example
`"sevenbox[langgraph] @ git+https://github.com/sevenboxlabs/sevenbox.git@v0.2.6"`.

From a clone, run the first command and then `pip install .` (or
`pip install -e ".[langgraph]"`). In a Dockerfile, run the same two
commands. The Linux wheels are x86_64 only, so on an Apple Silicon Mac
build the image with `--platform linux/amd64`.

You can also download the wheel yourself from the release and
`pip install warrant_core-0.2.6-<your-platform-and-python-tag>.whl`, then
run the second command.

The first time you `import warrant_core`, you'll be shown its evaluation
terms and asked to press Enter to accept. For CI or non-interactive use,
set `SEVENBOX_ACCEPT_TERMS=1` instead. You can read them before installing
in [TERMS.md](TERMS.md). In short, evaluating the engine is free, including
in CI, staging and container images inside your organization. Production
and real user data need a written agreement, so write to
julian@sevenbox.dev.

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

## When you don't need it

Sevenbox is for agents that change something outside themselves, like
issuing a refund, sending a payment or updating a record in another system.
In these cases something simpler is enough.

- **The agent only reads, answers or drafts.** If a person reads the result
  and decides what to do, your logs or traces will do.
- **You want to look into prompts, cost or latency.** Sevenbox doesn't
  measure tokens or response times. Use an observability tool for that.
- **The agent makes one call and the provider honors idempotency keys.** If
  you can send the same key again after a restart, before it expires, that
  key already prevents the double payment.

Sevenbox helps when a key isn't enough. The provider may have no keys, or the
key may have expired. You may need to know whether an action went out, or a
fact may turn out to be wrong and you have to find every action that came
from it.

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
  an attempt has to survive a crash. Use `SqliteWarrantStore` when
  everything runs on one machine, and `PostgresWarrantStore` for containers
  or several machines, so a replacement container still finds the record.
  The in-memory store is rejected.
- **Several workers.** If two workers pick up the same operation at the
  same moment, one makes the call and the other gets
  `OperationAttemptedError` before calling. Both stores enforce it, SQLite
  from warrant-core 0.2.6.
  [`examples/durable_payment_two_workers.py`](examples/durable_payment_two_workers.py)
  runs that race. Pass `older_than` to `recover()` when workers share a
  store.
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

**506 public tests.** They cover the SDK, all 14 adapters and the
Postgres store, run against the real installed framework packages, and
need no network and no API keys. Agent Framework's 16 run in an
environment of their own, because pip cannot resolve it alongside the
other frameworks; the other 490 run together. The Postgres tests start a
local PostgreSQL through `pgserver` (or use `SEVENBOX_TEST_POSTGRES_URL`),
and the LangGraph crash tests need `langgraph-checkpoint-sqlite`; without
them those tests are skipped. The engine has its own suite of 560 tests
in its private repo.

## See it running

```bash
sevenbox init    # writes a real, runnable starter script
python my_agent.py
sevenbox ops     # opens a local Operations Center over whatever store you point it at
```

More at [sevenbox.dev](https://sevenbox.dev).

## What Sevenbox sends over the network

Nothing. The SDK, the adapters, the Operations Center and the engine have
no telemetry and make no requests to Sevenbox or to anyone else. Your
records stay in the store you choose, and accepting the engine's terms
only writes a file in `~/.sevenbox`. `tests/test_no_network.py` checks it
for the SDK, the engine and the Operations Center.

`PostgresWarrantStore` connects to the database you give it, and
`sevenbox ops` listens on 127.0.0.1.

The tools you write, your model provider and the agent framework you use
are separate from Sevenbox, and what they send is up to them. As far
as we have seen, two of them send data on their own unless you turn it off.

- **CrewAI** sends usage telemetry to telemetry.crewai.com.
  `CREWAI_DISABLE_TELEMETRY=true` turns it off.
- **OpenAI Agents SDK** sends traces of your runs to api.openai.com when
  `OPENAI_API_KEY` is set. `OPENAI_AGENTS_DISABLE_TRACING=1` turns it off.

We checked this with crewai 1.15.52 and openai-agents 0.20.0. The examples
in this repo turn both off.

## Security

To report a vulnerability, write to julian@sevenbox.dev instead of opening
an issue. See [SECURITY.md](SECURITY.md).

## License

Copyright 2026 Julian Montana.

Sevenbox has two parts, and each one has its own license.

| Part | License |
|---|---|
| Everything in this repository. The SDK, the adapters, the Operations Center, the Mastra bridge, the examples, the docs, the tests, and the small [`packages/warrant-core`](packages/warrant-core) package, which checks the record ids of a store without the engine. | [Apache License 2.0](LICENSE). You can use, change and redistribute it, commercial use included, if you keep the license and the copyright notices and say which files you changed. |
| The `warrant-core` engine. The compiled wheels attached to the [releases](https://github.com/sevenboxlabs/sevenbox/releases). | Its own evaluation terms, [`TERMS.md`](TERMS.md), which also come inside the wheel. You can evaluate it for free, and build it into container images that stay inside your organization. Production, real user data and giving copies to anyone else need a written agreement. The engine is not open source. |

The SDK needs the engine to run, so using Sevenbox means accepting both.
The Apache License doesn't cover the engine, and `TERMS.md` doesn't change
the license of the code in this repository.

### Using it in production

Testing the engine is free, in development, CI and staging. Production needs
a short written agreement. Write to julian@sevenbox.dev and say what your
agent does and where it would run. We don't need your code or your data.

- **You keep your records.** They live in your own SQLite file or Postgres
  database. You can read them with plain SQL, and
  [`packages/warrant-core`](packages/warrant-core) checks the record ids of a
  SQLite store without the engine.
- **The engine stays closed.** The agreement lets you run it, and doesn't
  include its source code or transfer its ownership.

The Operations Center includes the Inter and IBM Plex Mono fonts. They
belong to their authors and are under the SIL Open Font License 1.1, in
[`sevenbox_demo/static/fonts`](sevenbox_demo/static/fonts).

## Contact

julian@sevenbox.dev
