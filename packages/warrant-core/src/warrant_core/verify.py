# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""Record ids and the checks that depend on them.

The id of a record is the SHA-256 of the canonical JSON of its content, its
sorted parent ids, its kind and its schema version.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Sequence

_INTEGER = re.compile(r"0|-?[1-9][0-9]*")


class Problem(NamedTuple):
    record_id: str
    reason: str


def compute_id(content: Any, parent_ids: Sequence[str], source_kind: Any, schema_version: str) -> str:
    """The id a record with these fields has. `source_kind` is the kind as a
    string, such as "tool", or an enum member with that value."""
    payload = {
        "content": content,
        "parent_ids": sorted(parent_ids),
        "source_kind": getattr(source_kind, "value", source_kind),
        "schema_version": schema_version,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _with_integer_keys(value: Any) -> Any:
    """JSON turns the key 10 into "10". The id was computed with the keys
    sorted as numbers, so {9: ..., 10: ...} needs them back as numbers."""
    if isinstance(value, dict):
        integers = bool(value) and all(_INTEGER.fullmatch(k) for k in value)
        return {int(k) if integers else k: _with_integer_keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_with_integer_keys(v) for v in value]
    return value


def verify_store(path: str) -> Iterator[Problem]:
    """Yields a Problem for each thing wrong in the SQLite store at `path`.
    Raises FileNotFoundError if there is no such file and ValueError if it is
    not a Sevenbox store. The file is opened read only."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    conn = sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        try:
            ids = {row[0] for row in conn.execute("SELECT id FROM warrants")}
            rows = conn.execute("SELECT id, content, source_kind, parent_ids, supersedes_id, "
                                "schema_version FROM warrants ORDER BY insertion_order")
        except sqlite3.DatabaseError as error:
            raise ValueError(f"{path} is not a Sevenbox store: {error}") from error
        for record_id, content_json, kind, parents_json, supersedes_id, schema_version in rows:
            try:
                content, parents = json.loads(content_json), json.loads(parents_json)
                candidates = (content, _with_integer_keys(content))
                matches = any(compute_id(c, parents, kind, schema_version) == record_id for c in candidates)
            except (TypeError, ValueError):
                yield Problem(record_id, "its content or its parents are not readable")
                continue
            if not matches:
                yield Problem(record_id, "its id does not match its content, parents, kind and schema version")
            for parent in parents:
                if parent not in ids:
                    yield Problem(record_id, f"its parent {parent} is not in the store")
            if supersedes_id is not None and supersedes_id not in ids:
                yield Problem(record_id, f"it supersedes {supersedes_id}, which is not in the store")
            if (kind == "axiom") != (not parents):
                yield Problem(record_id, "an axiom has parents" if parents else f"a {kind} record has no parents")
    finally:
        conn.close()


def count_records(path: str) -> int:
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return conn.execute("SELECT count(*) FROM warrants").fetchone()[0]
    finally:
        conn.close()
