"""
Durable sevenbox_sdk calls inside a real LlamaIndex FunctionAgent's tools.

Each step runs in its own process (tests/fixtures/llamaindex_durable_crash.py)
and the crash is a real process death (os._exit) right after the payment,
before the tool returns. LlamaIndex has no record of a tool call that never
returned, so running the agent again calls the tool again: without a durable
call that's a second payment.

Two things this pins down about LlamaIndex specifically.
  - A sync tool runs on a worker thread (run_in_executor). With
    warrant-core 0.2.0 a SqliteWarrantStore raised sqlite3.ProgrammingError
    there; 0.2.1 makes it usable from worker threads. Async tools run on the
    event loop's thread and worked either way.
  - When Sevenbox refuses a call whose outcome is unknown, LlamaIndex doesn't
    stop the run: the refusal reaches the LLM as a failed tool result, and
    the agent carries on. The payment still isn't repeated.
"""
import json
import os
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("llama_index.core")

CHILD = os.path.join(os.path.dirname(__file__), "fixtures", "llamaindex_durable_crash.py")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def child(step, workdir, *, durable=True, crash=False, style="sync"):
    pythonpath = os.pathsep.join(p for p in (REPO, os.environ.get("PYTHONPATH")) if p)
    # UTF-8 both ways; see child() in test_durable_in_agent_tools.py.
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=pythonpath, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, CHILD, step, "1" if durable else "0", "1" if crash else "0", style, str(workdir)],
        capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=180,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    return proc.returncode, (json.loads(lines[-1]) if lines else None), proc.stderr


def paid(workdir):
    conn = sqlite3.connect(os.path.join(workdir, "payments.db"))
    rows = conn.execute("SELECT refund_request_id, amount FROM paid").fetchall()
    conn.close()
    return rows


def test_without_durable_running_the_agent_again_pays_twice(tmp_path):
    rc, _, err = child("run", tmp_path, durable=False, crash=True)
    assert rc == 17, err
    rc, report, err = child("run", tmp_path, durable=False)
    assert rc == 0, err
    assert report["tool_results"][0]["is_error"] is False
    assert len(paid(tmp_path)) == 2


@pytest.mark.parametrize("style", ["sync", "async"])
def test_with_durable_the_agent_pays_once(tmp_path, style):
    rc, report, err = child("run", tmp_path, crash=True, style=style)
    assert rc == 17, (err, report)   # report shows the tool error if it never paid
    assert len(paid(tmp_path)) == 1

    # Running the agent again: the call is refused, and LlamaIndex hands the
    # refusal to the LLM as a failed tool result instead of stopping.
    rc, report, err = child("run", tmp_path, style=style)
    assert rc == 0, err
    (result,) = report["tool_results"]
    assert result["is_error"] is True
    assert "Reconcile it before trying again" in result["content"]
    assert len(paid(tmp_path)) == 1

    rc, report, err = child("recover", tmp_path, style=style)
    assert rc == 0, err
    assert report == {"states": ["confirmed"]}

    rc, report, err = child("run", tmp_path, style=style)
    assert rc == 0, err
    (result,) = report["tool_results"]
    assert result["is_error"] is False
    assert json.loads(result["content"]) == {"refunded": "RR-101", "amount": 50}
    assert len(paid(tmp_path)) == 1
