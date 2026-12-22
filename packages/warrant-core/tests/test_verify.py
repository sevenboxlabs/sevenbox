# Copyright 2026 Julian Montana. Licensed under the Apache License 2.0.
"""The ids below come from the compiled engine, warrant-core 0.2.4."""
import json
import sqlite3
import subprocess
import sys

import pytest

from warrant_core import compute_id, verify_store

A = "5c6356511f95e7c3c14257eb166c4d4ac8a888cef7a3bb312776803f95f145d3"
B = "293477db2650167383f2810e977f6e4cd17f739c28c410370cfdbe78ed21015f"
C = "8b4e46faf73adceec9bbe9dbf45f1c57e0e8f1a2c4ff617463d5dc669e94ab47"
D = "46a73c19e331187e42e2eb44cf65856a42c98a587bd63dcfef15679d03b4cf6b"
RECORDS = [
    (A, {"order_id": "4471"}, "axiom", []),
    (B, {"intent": "refund", "razón": "dañado"}, "oracle", [A]),
    (C, {"10": "x", "9": "y"}, "tool", [B, A]),
    (D, {10: "x", 9: "y"}, "derived", [A, B]),   # keys that were numbers
]


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "sevenbox.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE warrants (id TEXT PRIMARY KEY, content TEXT, source_kind TEXT, "
                 "parent_ids TEXT, supersedes_id TEXT, schema_version TEXT, effect_record TEXT, "
                 "insertion_order INTEGER)")
    for i, (record_id, content, kind, parents) in enumerate(RECORDS):
        conn.execute("INSERT INTO warrants VALUES (?, ?, ?, ?, NULL, '1.0', NULL, ?)",
                     (record_id, json.dumps(content), kind, json.dumps(parents), i))
    conn.commit()
    conn.close()
    return path


def change(path, sql, *args):
    conn = sqlite3.connect(path)
    assert conn.execute(sql, args).rowcount == 1
    conn.commit()
    conn.close()


def test_ids_are_the_ones_the_engine_gives():
    for record_id, content, kind, parents in RECORDS:
        assert compute_id(content, parents, kind, "1.0") == record_id
        assert compute_id(content, parents[::-1], kind, "1.0") == record_id


def test_an_untouched_store_has_no_problems_and_is_not_written(store):
    before = store.read_bytes()
    assert list(verify_store(str(store))) == []
    assert store.read_bytes() == before


@pytest.mark.parametrize("column, value", [
    ("content", '{"intent": "cancel"}'), ("source_kind", "tool"),
    ("schema_version", "2.0"), ("parent_ids", json.dumps([C])),
])
def test_changing_any_field_the_id_covers_is_found(store, column, value):
    change(store, f"UPDATE warrants SET {column} = ? WHERE id = ?", value, B)
    problems = list(verify_store(str(store)))
    assert [p.record_id for p in problems] == [B]
    assert "does not match" in problems[0].reason


def test_a_deleted_parent_is_found(store):
    change(store, "DELETE FROM warrants WHERE id = ?", A)
    assert [p.record_id for p in verify_store(str(store))] == [B, C, D]


def test_a_missing_superseded_record_is_found(store):
    change(store, "UPDATE warrants SET supersedes_id = 'gone' WHERE id = ?", C)
    assert [(p.record_id, "supersedes gone" in p.reason) for p in verify_store(str(store))] == [(C, True)]


def test_a_record_that_is_not_an_axiom_needs_a_parent(store):
    orphan = compute_id("x", [], "tool", "1.0")
    change(store, "INSERT INTO warrants VALUES (?, '\"x\"', 'tool', '[]', NULL, '1.0', NULL, 9)", orphan)
    assert [(p.record_id, p.reason) for p in verify_store(str(store))] == [
        (orphan, "a tool record has no parents")]


def test_content_that_is_not_json_is_a_problem_and_not_a_crash(store):
    change(store, "UPDATE warrants SET content = '{' WHERE id = ?", D)
    assert [p.reason for p in verify_store(str(store))] == ["its content or its parents are not readable"]


def test_what_the_id_does_not_cover_is_not_found(store):
    change(store, "UPDATE warrants SET effect_record = 'changed' WHERE id = ?", B)
    assert list(verify_store(str(store))) == []


def test_a_file_that_is_not_a_store_or_does_not_exist(tmp_path):
    other = tmp_path / "notes.txt"
    other.write_text("hello " * 500)
    with pytest.raises(ValueError):
        list(verify_store(str(other)))
    with pytest.raises(FileNotFoundError):
        list(verify_store(str(tmp_path / "none.db")))
    assert not (tmp_path / "none.db").exists()


def test_the_command_line(store):
    def run(path):
        done = subprocess.run([sys.executable, "-m", "warrant_core", str(path)], capture_output=True, text=True)
        return done.returncode, done.stdout.splitlines()[-1:] or done.stderr
    assert run(store) == (0, [f"{store}: 4 records, 0 problems"])
    change(store, "UPDATE warrants SET source_kind = 'tool' WHERE id = ?", B)
    assert run(store) == (1, [f"{store}: 4 records, 1 problem"])
    assert run(store.parent / "none.db")[0] == 2
