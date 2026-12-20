"""
Durable sevenbox_sdk calls inside the tools of eleven real agent frameworks.

Each step runs in its own process (tests/fixtures/durable_crash_<framework>.py,
sharing tests/fixtures/durable_crash_common.py), with the framework's real
agent loop and a scripted, network-free model. The crash is a real process
death (os._exit) right after the payment and before the tool returns. Run
again from the start, with its default in-memory state, none of these
frameworks knows the call went out, so it calls the tool again: without a
durable call that's a second payment (the first test, for each framework).

What this pins down for each framework.
  - Where its tools run. Several run sync tools, or a batch of calls the
    model asked for at once, on worker threads. The durable call there needs
    the session (a contextvar every one of these frameworks carries over to
    its worker threads) and a store usable from that thread
    (SqliteWarrantStore is, from warrant-core 0.2.1).
  - What it does when Sevenbox refuses a call whose outcome is unknown: hand
    the error to the model as a failed tool result and carry on, or let it
    end the run. Either way the payment isn't repeated.

LangGraph has its own file (test_langgraph_adapter_durable.py), and so do
LlamaIndex's crash steps (test_llamaindex_durable.py); only its two-call
batch is here. Mastra and Letta aren't here: Mastra's tools run in Node,
and Letta's in the Letta server, outside this process.
"""
import json
import os
import sqlite3
import subprocess
import sys
from importlib.metadata import version

import pytest

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFUSAL = "Reconcile it before trying again"


def _adk_ends_run():
    # From google-adk 2.8, runner.run() re-raises a tool's exception (see
    # tests/test_google_adk_adapter.py); before, the error went to the model.
    try:
        return tuple(int(p) for p in version("google-adk").split(".")[:2]) >= (2, 8)
    except Exception:
        return True


# framework: (module to import, {style: whether the tool ran on a worker
# thread}, whether a refused call ends the run). "parallel" is the model
# asking for two refunds in one turn, with a sync tool.
FRAMEWORKS = {
    "openai_agents": ("agents", {"sync": True, "async": False, "parallel": True}, False),
    "pydantic_ai": ("pydantic_ai", {"sync": True, "async": False, "parallel": True}, True),
    "crewai": ("crewai", {"sync": True, "parallel": True}, False),
    "deep_agents": ("deepagents", {"sync": True, "async": False, "parallel": True}, True),
    "agent_framework": ("agent_framework", {"sync": True, "async": False, "parallel": True}, False),
    "openhands": ("openhands.sdk", {"sync": False, "parallel": False}, False),
    "smolagents": ("smolagents", {"sync": False, "parallel": True}, False),
    "google_adk": ("google.adk", {"sync": True, "async": True, "parallel": True}, _adk_ends_run()),
    "strands": ("strands", {"sync": True, "async": False, "parallel": True}, False),
    "haystack": ("haystack", {"sync": True, "async": True, "parallel": True}, False),
    # Only the batch here: test_llamaindex_durable.py has its crash steps.
    "llamaindex": ("llama_index.core", {"parallel": True}, False),
}
CRASH_CASES = [(fw, style) for fw, (_, styles, _) in FRAMEWORKS.items() for style in styles
               if style != "parallel"]


def need(framework):
    pytest.importorskip(FRAMEWORKS[framework][0])


def child(framework, step, workdir, *, durable=True, crash=False, style="sync"):
    pythonpath = os.pathsep.join(p for p in (REPO, os.environ.get("PYTHONPATH")) if p)
    # UTF-8 both ways. With text=True the parent decodes with the locale's
    # encoding (cp1252 on Windows), while a child started with
    # PYTHONIOENCODING=utf-8 in the environment, common on Windows, writes
    # UTF-8. rich's box drawing then killed subprocess's reader thread and
    # left stdout None.
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=pythonpath, PYTHONIOENCODING="utf-8")
    script = os.path.join(FIXTURES, f"durable_crash_{framework}.py")
    proc = subprocess.run(
        [sys.executable, script, step, "1" if durable else "0", "1" if crash else "0", style, str(workdir)],
        capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=300,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    return proc.returncode, (json.loads(lines[-1]) if lines else None), proc.stderr[-4000:]


def paid(workdir):
    conn = sqlite3.connect(os.path.join(workdir, "payments.db"))
    rows = conn.execute("SELECT refund_request_id, amount FROM paid ORDER BY refund_request_id").fetchall()
    conn.close()
    return rows


@pytest.mark.parametrize("framework", [fw for fw, (_, styles, _) in FRAMEWORKS.items() if "sync" in styles])
def test_without_durable_running_the_agent_again_pays_twice(framework, tmp_path):
    need(framework)
    rc, _, err = child(framework, "run", tmp_path, durable=False, crash=True)
    assert rc == 17, err
    rc, report, err = child(framework, "run", tmp_path, durable=False)
    assert rc == 0, err
    assert report["run"] == "completed", report
    assert paid(tmp_path) == [("RR-101", 50), ("RR-101", 50)]


@pytest.mark.parametrize("framework,style", CRASH_CASES)
def test_with_durable_the_agent_pays_once(framework, style, tmp_path):
    need(framework)
    _, worker_thread, ends_run = FRAMEWORKS[framework]

    rc, report, err = child(framework, "run", tmp_path, crash=True, style=style)
    assert rc == 17, (err, report)   # the report shows the tool's error if it never paid
    assert paid(tmp_path) == [("RR-101", 50)]

    # Running the agent again: the call is refused instead of paying again.
    rc, report, err = child(framework, "run", tmp_path, style=style)
    assert rc == 0, err
    (call,) = report["tool_calls"]
    assert REFUSAL in call["error"]
    if ends_run:
        assert report["run"] == "raised" and REFUSAL in report["error"], report
    else:
        assert report["run"] == "completed", report   # the error went to the model
    assert paid(tmp_path) == [("RR-101", 50)]

    rc, report, err = child(framework, "recover", tmp_path, style=style)
    assert rc == 0, err
    assert report == {"states": ["confirmed"]}

    # After recover() the same call returns the recorded result, still one payment.
    rc, report, err = child(framework, "run", tmp_path, style=style)
    assert rc == 0, err
    assert report == {"run": "completed", "tool_calls": [
        {"worker_thread": worker_thread[style], "result": {"refunded": "RR-101", "amount": 50}}]}
    assert paid(tmp_path) == [("RR-101", 50)]


@pytest.mark.parametrize("framework", [fw for fw, (_, styles, _) in FRAMEWORKS.items() if "parallel" in styles])
def test_two_durable_calls_in_one_batch_pay_once_each(framework, tmp_path):
    need(framework)
    worker_thread = FRAMEWORKS[framework][1]["parallel"]
    for _ in range(2):   # the second run gets both recorded results back
        rc, report, err = child(framework, "run", tmp_path, style="parallel")
        assert rc == 0, err
        assert report["run"] == "completed", report
        assert sorted(report["tool_calls"], key=lambda c: c["result"]["refunded"]) == [
            {"worker_thread": worker_thread, "result": {"refunded": rr, "amount": 50}}
            for rr in ("RR-101", "RR-102")]
    assert paid(tmp_path) == [("RR-101", 50), ("RR-102", 50)]
