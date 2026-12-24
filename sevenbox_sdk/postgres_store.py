# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""
sevenbox_sdk.postgres_store -- PostgresWarrantStore, a store that several
processes, pods or machines can share.

Why it exists. SqliteWarrantStore keeps the record of a durable operation in
a local file, which processes on one machine can share (from warrant-core
0.2.6), but in a container that file goes away with the pod. A
rescheduled pod starts with an empty store and has no record that a refund
was attempted. The operation_id still comes out the same, because it's
computed from the identity values and not read from the file, so a target
with idempotency keys still deduplicates inside its window. What's lost is
the attempt and its audit trail, and a target without idempotency keys can
be called twice. With PostgresWarrantStore the record lives in a database
every worker reaches: a rescheduled pod finds the attempt, refuses to make
the call again, and recover() reconciles it.

Same public interface as WarrantStore and SqliteWarrantStore (get, all, add,
__len__, __contains__, ancestors, ancestors_of, is_ancestor, children,
descendants, direct_superseders, is_superseded, is_persistent, close, and the
context manager), checked by the same tests run against all three
(tests/test_postgres_store.py). add() makes the same checks in the same order
and raises the same exceptions: A1 through validate(), A2, A3, idempotent
insert, sticky redaction.

What sharing a store adds, and how this one handles it. Each case was
reproduced against a shared store before it was handled here, and each has a
test that fails without the handling.

  1. Two workers run the same durable call at the same moment. Both read the
     store before either writes, both find no record, both make the call. Two
     refunds, reproduced with two connections to one SQLite file. This store
     enforces "claims" with a unique database constraint, checked in the same
     transaction as the insert:
        - at most one Intent per operation_id
        - at most one attempt clock per attempt. The clock is written right
          before the call, so holding it is holding the right to make it.
        - at most one Retry per attempt
     The worker that loses gets OperationAttemptedError from add(), before
     its call is made: the same error a call gets when an earlier attempt's
     outcome is unknown. The clock claim needs warrant-core 0.2.1, which
     makes every clock distinct. With 0.2.0, two workers whose clocks read
     the same instant wrote the identical clock, add() took the second as
     the idempotent re-add of the first, and both made the call.

  2. recover() on one worker while another worker's call is in flight. The
     target says NotFound because the call hasn't landed yet, and the
     operation becomes retryable while it's being made. No store can tell an
     in-flight call from a dead one, so this one is handled by age:
     SevenboxSession.recover(older_than=...) leaves alone every attempt
     younger than that. Set it longer than your slowest call, timeouts
     included. The age is measured by the database's clock (age_of()), the
     same for every worker, and anchored on the attempt itself when its clock
     record isn't written yet, so the moment between a worker writing its
     Intent and writing its clock is covered too.

  3. The same moment, without older_than. A reconciliation of an attempt
     with no clock takes that attempt's claim, so a clock arriving after it
     is refused and that call isn't made. If the clock was written while the
     reconciler was asking the target, recover() sees the change and records
     nothing. What remains open without older_than is a clock written in the
     milliseconds between that check and the insert. With older_than set,
     it would also take a worker stalling longer than older_than between
     writing its Intent and its clock.

Durability. is_persistent is True. add() commits before it returns, and the
connection sets synchronous_commit to on, so the commit is flushed to the
server's write-ahead log whatever the server's default is.

Threads. One connection per store, and every method holds the store's lock,
so threads sharing one store take turns. For parallel throughput, give each
worker thread or process its own store; the claims are what keep separate
stores consistent with each other.

Tables. sevenbox_warrants and sevenbox_warrant_parents, created if missing in
the first schema of the connection's search_path. To keep them out of the
public schema, set it in the connection string, for example
"postgresql://.../db?options=-csearch_path%3Dsevenbox" (the schema has to
exist). Content is stored as the same JSON text SqliteWarrantStore stores,
not JSONB, so what comes back is byte for byte what went in.

Known limit. A durable call doesn't read the whole table. A new operation's
Intent is found through the intent claim's index, and from warrant-core 0.2.4
a call for an operation that already happened reads only that operation's
records (durable_operation_records), about 3 ms on a local PostgreSQL 16 with
100,000 records or with a million. Listing operations (session.operations())
and session.recover() still read every row, about 3 to 4 s at 100,000
records on that same machine, and here each read crosses the network.
"""
from __future__ import annotations

import json
import threading
from datetime import timedelta
from typing import Any, List, Optional, Set

from warrant_core import (
    EffectRecord,
    EpistemicClass,
    IncoherentSupersessionError,
    OperationAttemptedError,
    Origin,
    ReversibilityClass,
    SourceKind,
    UnknownParentError,
    Warrant,
    validate,
)
from warrant_core.durable import (
    ABSENT_KEY,
    ATTEMPT_KEY,
    INTENT_KEY,
    RETRY_KEY,
    UNRESOLVED_KEY,
)

_WARRANTS = "sevenbox_warrants"
_PARENTS = "sevenbox_warrant_parents"
_CLAIM_CONSTRAINT = "sevenbox_warrants_durable_claim"

# Serializes CREATE TABLE IF NOT EXISTS across processes: two of them
# creating the same table at the same moment can otherwise fail with a
# unique violation in Postgres's own catalog.
_SCHEMA_LOCK_KEY = 0x5E7E_B0C5

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {_WARRANTS} (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    effectful BOOLEAN NOT NULL,
    epistemic TEXT NOT NULL,
    reversibility TEXT NOT NULL,
    parent_ids TEXT NOT NULL,
    supersedes_id TEXT REFERENCES {_WARRANTS} (id),
    effect_record TEXT,
    schema_version TEXT NOT NULL,
    origin TEXT,
    durable_claim TEXT,
    stored_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    insertion_order BIGINT GENERATED ALWAYS AS IDENTITY,
    CONSTRAINT {_CLAIM_CONSTRAINT} UNIQUE (durable_claim)
);
CREATE INDEX IF NOT EXISTS {_WARRANTS}_supersedes_id ON {_WARRANTS} (supersedes_id);
CREATE INDEX IF NOT EXISTS {_WARRANTS}_insertion_order ON {_WARRANTS} (insertion_order);
CREATE TABLE IF NOT EXISTS {_PARENTS} (
    child_id TEXT NOT NULL REFERENCES {_WARRANTS} (id),
    parent_id TEXT NOT NULL REFERENCES {_WARRANTS} (id),
    PRIMARY KEY (child_id, parent_id)
);
CREATE INDEX IF NOT EXISTS {_PARENTS}_parent_id ON {_PARENTS} (parent_id);
"""

_COLUMNS = (
    "id, content, source_kind, effectful, epistemic, reversibility, "
    "parent_ids, supersedes_id, effect_record, schema_version, origin"
)


def _durable_record(warrant: Warrant, key: str) -> Optional[dict]:
    """Same shape test the engine uses for its own bookkeeping records: content
    is a one-key dict whose key is the record kind and whose value is a dict."""
    content = warrant.content
    if isinstance(content, dict) and len(content) == 1 and key in content:
        value = content[key]
        return value if isinstance(value, dict) else None
    return None


def _claim(warrant: Warrant) -> Optional[str]:
    """The claim a record takes by being written, if any (case 1 in the module
    docstring)."""
    intent = _durable_record(warrant, INTENT_KEY)
    if intent is not None and intent.get("operation_id"):
        return f"intent:{intent['operation_id']}"
    clock = _durable_record(warrant, ATTEMPT_KEY)
    if clock is not None and clock.get("attempt_id"):
        return f"attempt:{clock['attempt_id']}"
    retry = _durable_record(warrant, RETRY_KEY)
    if retry is not None and retry.get("previous_attempt_id"):
        return f"retry:{retry['previous_attempt_id']}"
    return None


def _settled_attempt(warrant: Warrant) -> Optional[str]:
    """The attempt an Absent or Unresolved record settles (case 3)."""
    for key in (ABSENT_KEY, UNRESOLVED_KEY):
        record = _durable_record(warrant, key)
        if record is not None and record.get("attempt_id"):
            return record["attempt_id"]
    return None


def _operation_id(warrant: Warrant) -> Optional[str]:
    for key in (INTENT_KEY, ATTEMPT_KEY, RETRY_KEY, ABSENT_KEY, UNRESOLVED_KEY):
        record = _durable_record(warrant, key)
        if record is not None:
            return record.get("operation_id")
    return None


def _dump_effect_record(effect_record: Optional[EffectRecord]) -> Optional[str]:
    if effect_record is None:
        return None
    return json.dumps(
        {
            "request": effect_record.request,
            "response": effect_record.response,
            "source_name": effect_record.source_name,
            "redacted": effect_record.redacted,
        },
        default=str,
    )


def _dump_origin(origin: Optional[Origin]) -> Optional[str]:
    if origin is None:
        return None
    return json.dumps({
        "org_id": origin.org_id,
        "team_id": origin.team_id,
        "role_id": origin.role_id,
        "agent_id": origin.agent_id,
        "run_id": origin.run_id,
    })


def _row_to_warrant(row: Any) -> Warrant:
    (
        id_, content_json, source_kind, effectful, epistemic, reversibility,
        parent_ids_json, supersedes_id, effect_record_json, schema_version, origin_json,
    ) = row
    effect_record = None
    if effect_record_json is not None:
        payload = json.loads(effect_record_json)
        effect_record = EffectRecord(
            request=payload["request"],
            response=payload["response"],
            source_name=payload.get("source_name"),
            redacted=payload.get("redacted", False),
        )
    origin = None
    if origin_json is not None:
        payload = json.loads(origin_json)
        origin = Origin(
            org_id=payload.get("org_id"),
            team_id=payload.get("team_id"),
            role_id=payload.get("role_id"),
            agent_id=payload.get("agent_id"),
            run_id=payload.get("run_id"),
        )
    return Warrant(
        id=id_,
        content=json.loads(content_json),
        source_kind=SourceKind(source_kind),
        effectful=bool(effectful),
        epistemic=EpistemicClass(epistemic),
        reversibility=ReversibilityClass(reversibility),
        parent_ids=tuple(json.loads(parent_ids_json)),
        supersedes_id=supersedes_id,
        effect_record=effect_record,
        schema_version=schema_version,
        origin=origin,
    )


class _ClaimTaken(Exception):
    """Raised inside add()'s transaction so it rolls back; add() turns it into
    OperationAttemptedError."""

    def __init__(self, holder: Optional[Warrant]) -> None:
        self.holder = holder


class PostgresWarrantStore:
    """A WarrantStore on PostgreSQL. See the module docstring.

    `conninfo` is a libpq connection string or URI. Extra keyword arguments go
    to psycopg.connect(), for example prepare_threshold=None behind PgBouncer
    in transaction mode. The connection always runs in autocommit mode: each
    add() is its own transaction."""

    is_persistent = True

    def __init__(self, conninfo: str, **connect_kwargs: Any) -> None:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover -- depends on the environment
            raise ImportError(
                'PostgresWarrantStore needs psycopg 3. Install it with: pip install "psycopg[binary]"'
            ) from exc
        self._lock = threading.RLock()
        connect_kwargs["autocommit"] = True
        self._conn = psycopg.connect(conninfo, **connect_kwargs)
        self._conn.execute("SET synchronous_commit TO on")
        with self._conn.transaction():
            self._conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK_KEY,))
            self._conn.execute(_SCHEMA)

    def __enter__(self) -> "PostgresWarrantStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- reads ----------------------------------------------------------------

    def _one(self, query: str, params: tuple = ()) -> Any:
        return self._conn.execute(query, params).fetchone()

    def _fetch(self, warrant_id: str) -> Optional[Warrant]:
        row = self._one(f"SELECT {_COLUMNS} FROM {_WARRANTS} WHERE id = %s", (warrant_id,))
        return None if row is None else _row_to_warrant(row)

    def __len__(self) -> int:
        with self._lock:
            return self._one(f"SELECT COUNT(*) FROM {_WARRANTS}")[0]

    def __contains__(self, warrant_id: str) -> bool:
        with self._lock:
            return self._one(f"SELECT 1 FROM {_WARRANTS} WHERE id = %s", (warrant_id,)) is not None

    def get(self, warrant_id: str) -> Warrant:
        with self._lock:
            warrant = self._fetch(warrant_id)
        if warrant is None:
            raise KeyError(f"No warrant with id {warrant_id!r} in store.")
        return warrant

    def all(self) -> List[Warrant]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM {_WARRANTS} ORDER BY insertion_order ASC"
            ).fetchall()
        return [_row_to_warrant(r) for r in rows]

    def find_durable_intent(self, operation_id: str) -> Optional[Warrant]:
        """The Intent recorded for `operation_id`, if any: the same answer as
        warrant_core.find_intent(), from the intent claim's unique index
        instead of reading every record. Only the first Intent for an
        operation is ever stored (case 1), and it takes the claim when it's
        written. warrant-core 0.2.2 and later use this, so a first durable
        call doesn't read the whole store."""
        with self._lock:
            row = self._one(
                f"SELECT {_COLUMNS} FROM {_WARRANTS} WHERE durable_claim = %s",
                (f"intent:{operation_id}",),
            )
        return None if row is None else _row_to_warrant(row)

    def durable_operation_records(self, operation_id: str) -> List[Warrant]:
        """Every record the state of `operation_id` is derived from, in
        insertion order, in one statement. warrant-core 0.2.4 and later read
        this instead of the whole store when they derive one operation's
        state: calling an operation again, operation_status(), reconciling
        it. Empty when there's no such operation.

        It starts from the intent claim and follows sevenbox_warrant_parents
        and supersedes_id: each Retry reached from the Intent, the children
        of all of those, and whatever supersedes any of those, transitively.
        strpos() only narrows which children count as Retries; one let
        through by mistake adds records the derivation never asks about, and
        never hides one it does."""
        with self._lock:
            rows = self._conn.execute(
                f"""
                WITH RECURSIVE
                  attempts(id) AS (
                    SELECT id FROM {_WARRANTS} WHERE durable_claim = %s
                    UNION
                    SELECT p.child_id FROM {_PARENTS} p
                      JOIN attempts a ON p.parent_id = a.id
                      JOIN {_WARRANTS} w ON w.id = p.child_id
                     WHERE strpos(w.content, %s) > 0
                  ),
                  records(id) AS (
                    SELECT id FROM attempts
                    UNION
                    SELECT p.child_id FROM {_PARENTS} p JOIN attempts a ON p.parent_id = a.id
                  ),
                  closed(id) AS (
                    SELECT id FROM records
                    UNION
                    SELECT w.id FROM {_WARRANTS} w JOIN closed c ON w.supersedes_id = c.id
                  )
                SELECT {_COLUMNS} FROM {_WARRANTS}
                 WHERE id IN (SELECT id FROM closed) ORDER BY insertion_order ASC
                """,
                (f"intent:{operation_id}", f'"{RETRY_KEY}"'),
            ).fetchall()
        return [_row_to_warrant(r) for r in rows]

    def ancestors(self, warrant_id: str) -> Set[str]:
        with self._lock:
            rows = self._conn.execute(
                f"""
                WITH RECURSIVE a(id) AS (
                    SELECT parent_id FROM {_PARENTS} WHERE child_id = %s
                    UNION
                    SELECT p.parent_id FROM {_PARENTS} p JOIN a ON p.child_id = a.id
                )
                SELECT id FROM a
                """,
                (warrant_id,),
            ).fetchall()
        return {r[0] for r in rows}

    def ancestors_of(self, warrant: Warrant) -> Set[str]:
        result: Set[str] = set()
        for p in warrant.parent_ids:
            result.add(p)
            result |= self.ancestors(p)
        return result

    def is_ancestor(self, candidate_id: str, of_warrant: Warrant) -> bool:
        return candidate_id in self.ancestors_of(of_warrant)

    def children(self, warrant_id: str) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT p.child_id FROM {_PARENTS} p JOIN {_WARRANTS} w ON w.id = p.child_id "
                f"WHERE p.parent_id = %s ORDER BY w.insertion_order ASC",
                (warrant_id,),
            ).fetchall()
        return [r[0] for r in rows]

    def descendants(self, warrant_id: str) -> Set[str]:
        with self._lock:
            rows = self._conn.execute(
                f"""
                WITH RECURSIVE d(id) AS (
                    SELECT child_id FROM {_PARENTS} WHERE parent_id = %s
                    UNION
                    SELECT p.child_id FROM {_PARENTS} p JOIN d ON p.parent_id = d.id
                )
                SELECT id FROM d
                """,
                (warrant_id,),
            ).fetchall()
        return {r[0] for r in rows}

    def direct_superseders(self, warrant_id: str) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM {_WARRANTS} WHERE supersedes_id = %s ORDER BY insertion_order ASC",
                (warrant_id,),
            ).fetchall()
        return [r[0] for r in rows]

    def is_superseded(self, warrant_id: str) -> bool:
        with self._lock:
            return self._one(
                f"SELECT 1 FROM {_WARRANTS} WHERE supersedes_id = %s LIMIT 1", (warrant_id,)
            ) is not None

    def age_of(self, warrant_id: str) -> Optional[timedelta]:
        """How long ago `warrant_id` was first stored, measured entirely by the
        database's clock, so workers whose clocks disagree still get the same
        answer. None if it isn't stored. SevenboxSession.recover(older_than=...)
        uses this to age an attempt, including one whose clock record was never
        written."""
        with self._lock:
            row = self._one(
                f"SELECT now() - stored_at FROM {_WARRANTS} WHERE id = %s", (warrant_id,)
            )
        return None if row is None else row[0]

    # --- add --------------------------------------------------------------------

    def add(self, warrant: Warrant) -> Warrant:
        """Same checks, same order, same exceptions as WarrantStore.add() (see
        its docstring), plus the claims described in the module docstring.

        Two processes inserting the same Warrant at the same moment both get
        it back: the second insert finds the first one's row and is the usual
        idempotent no-op (Thm 6.2), not a database error."""
        validate(warrant)
        with self._lock:
            try:
                with self._conn.transaction():
                    return self._add_in_transaction(warrant)
            except _ClaimTaken as taken:
                raise OperationAttemptedError(_refusal(warrant, taken.holder)) from None

    def _add_in_transaction(self, warrant: Warrant) -> Warrant:
        existing = self._fetch(warrant.id)
        if existing is not None:
            return self._add_existing(existing, warrant)

        if warrant.parent_ids:
            present = {
                r[0] for r in self._conn.execute(
                    f"SELECT id FROM {_WARRANTS} WHERE id = ANY(%s)", (list(warrant.parent_ids),)
                ).fetchall()
            }
            for parent_id in warrant.parent_ids:
                if parent_id not in present:
                    raise UnknownParentError(
                        f"Warrant {warrant.id} references unknown parent {parent_id!r}. "
                        f"Parents must be added to the store before their children."
                    )

        if warrant.supersedes_id is not None:
            if self._fetch(warrant.supersedes_id) is None:
                raise UnknownParentError(
                    f"Warrant {warrant.id} supersedes unknown warrant "
                    f"{warrant.supersedes_id!r}."
                )
            if not self.is_ancestor(warrant.supersedes_id, warrant):
                raise IncoherentSupersessionError(
                    f"Warrant {warrant.id} supersedes {warrant.supersedes_id!r} "
                    f"without referencing it. Include {warrant.supersedes_id!r} in "
                    f"parent_ids, or use supersede(), which does this automatically."
                )

        claim = _claim(warrant)
        settled = _settled_attempt(warrant)
        if settled is not None:
            # Case 3: a reconciliation of an attempt with no clock yet takes
            # the attempt's claim, so a clock arriving later is refused. With
            # a clock already there, the call was made and there's nothing to
            # claim.
            attempt_claim = f"attempt:{settled}"
            if self._one(
                f"SELECT 1 FROM {_WARRANTS} WHERE durable_claim = %s", (attempt_claim,)
            ) is None:
                claim = attempt_claim

        # ON CONFLICT with no target covers both the id and the claim, and
        # never raises a duplicate error: when another process got there
        # first, it waits for that process to commit and inserts nothing.
        inserted = self._one(
            f"INSERT INTO {_WARRANTS} ({_COLUMNS}, durable_claim) "
            f"VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            f"ON CONFLICT DO NOTHING RETURNING id",
            (
                warrant.id,
                json.dumps(warrant.content, default=str),
                warrant.source_kind.value,
                warrant.effectful,
                warrant.epistemic.value,
                warrant.reversibility.value,
                json.dumps(list(warrant.parent_ids)),
                warrant.supersedes_id,
                _dump_effect_record(warrant.effect_record),
                warrant.schema_version,
                _dump_origin(warrant.origin),
                claim,
            ),
        )
        if inserted is None:
            existing = self._fetch(warrant.id)
            if existing is not None:
                # This same Warrant, stored by another process between our
                # read and our insert.
                return self._add_existing(existing, warrant)
            row = self._one(
                f"SELECT {_COLUMNS} FROM {_WARRANTS} WHERE durable_claim = %s", (claim,)
            )
            raise _ClaimTaken(None if row is None else _row_to_warrant(row))

        parents = list(dict.fromkeys(warrant.parent_ids))
        if parents:
            with self._conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {_PARENTS} (child_id, parent_id) VALUES (%s, %s)",
                    [(warrant.id, p) for p in parents],
                )
        return warrant

    def _add_existing(self, existing: Warrant, warrant: Warrant) -> Warrant:
        """The idempotent path, with the same redaction-stickiness rule as
        WarrantStore.add(): an incoming redacted duplicate replaces an
        unredacted stored one when supersedes_id matches; otherwise the stored
        one stands."""
        incoming_redacted = warrant.effect_record is not None and warrant.effect_record.redacted
        existing_redacted = existing.effect_record is not None and existing.effect_record.redacted
        if (
            incoming_redacted
            and not existing_redacted
            and warrant.supersedes_id == existing.supersedes_id
        ):
            self._conn.execute(
                f"UPDATE {_WARRANTS} SET epistemic = %s, reversibility = %s, "
                f"effect_record = %s, origin = %s WHERE id = %s",
                (
                    warrant.epistemic.value, warrant.reversibility.value,
                    _dump_effect_record(warrant.effect_record), _dump_origin(warrant.origin),
                    warrant.id,
                ),
            )
            return warrant
        return existing


def _refusal(warrant: Warrant, holder: Optional[Warrant]) -> str:
    """Why add() refused `warrant`, given the record that holds its claim."""
    operation_id = _operation_id(warrant)
    where = f" (operation {operation_id})" if operation_id else ""
    holder_settles = holder is not None and _settled_attempt(holder) is not None
    if _settled_attempt(warrant) is not None:
        if holder_settles:
            return (
                f"Another process reconciled this attempt at the same moment, so this "
                f"reconciliation wasn't recorded. Its state is already decided{where}."
            )
        return (
            f"Another process started this attempt while it was being reconciled, so "
            f"the reconciliation wasn't recorded. The call may be in flight; reconcile "
            f"it again once it has had time to finish{where}."
        )
    if holder_settles:
        return (
            f"Another process reconciled this attempt before its call started, so the "
            f"call wasn't made. Check the operation's state before trying again{where}."
        )
    return (
        f"Another process is already running this operation, so this call wasn't "
        f"made. Its outcome is unknown until that process records it or recover() "
        f"reconciles it{where}."
    )
