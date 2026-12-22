# Security

## Reporting a vulnerability

Write to julian@sevenbox.dev. Please don't open a public issue or pull
request for it.

It helps to include

- the versions of `sevenbox` and `warrant-core`,
- the store you use (SQLite or Postgres) and the agent framework,
- the steps or a short script that shows the problem,
- what someone could do with it.

Use made-up data. Don't send customer data, credentials or a real store.

## What this covers

The Sevenbox SDK, the framework adapters, the Operations Center and the
compiled `warrant-core` engine. For example

- a durable operation that performs its action twice,
- a record that can be changed without its id showing it,
- a value that was meant to be redacted and reaches the store,
- content from a record that runs as code in the Operations Center.

If the problem is in an agent framework or another dependency, report it
to that project. Write here too if Sevenbox makes it worse.

## Versions

Fixes go into the latest release. Older versions don't get patches.

## The Operations Center

`sevenbox ops` has no login. It listens on 127.0.0.1, so only your machine
can reach it, and it refuses requests made by other web pages open in your
browser. Don't put it behind a proxy or on a shared network.
