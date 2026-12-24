"""examples/durable_payment_two_workers.py, run the way a reader runs it.

Two real processes resume the same LangGraph refund, and both hear "not
found" from the provider before either one sends it. The ordinary node has to
pay twice, or the race never happened and the other line proves nothing. The
durable one has to pay once, with exactly one worker refused.
"""
import os
import subprocess
import sys

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(REPO, "examples", "durable_payment_two_workers.py")


def run_example(tmp_path, *args):
    path = os.pathsep.join([REPO] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=path, PYTHONIOENCODING="utf-8",
               TMPDIR=str(tmp_path), TEMP=str(tmp_path), TMP=str(tmp_path))
    proc = subprocess.run([sys.executable, EXAMPLE, *args], capture_output=True, encoding="utf-8",
                          errors="replace", env=env, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout.splitlines()


def check(lines):
    assert "ordinary node:        2 payments for RR-101" in lines, lines
    assert "durable=True node:    1 payment for RR-101" in lines, lines
    assert sum("[durable]" in l and "is refused before calling the provider" in l for l in lines) == 1, lines
    assert sum("[durable]" in l and "calls the provider" in l for l in lines) == 1, lines


def test_two_workers_sharing_a_sqlite_file_pay_once(tmp_path):
    check(run_example(tmp_path))


def test_two_workers_sharing_postgres_pay_once_and_the_script_can_run_again(tmp_path, pg_conninfo):
    check(run_example(tmp_path, "--postgres", pg_conninfo))
    check(run_example(tmp_path, "--postgres", pg_conninfo))
