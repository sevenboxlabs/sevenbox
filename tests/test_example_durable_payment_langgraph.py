"""examples/durable_payment_langgraph.py, run the way a reader runs it.

The script kills a real process right after a refund is paid and resumes the
LangGraph thread in a new one, once with an ordinary node and once with
durable=True. It has to print two payments for the first and one for the
second, or the example the docs point to doesn't show what they say.
"""
import os
import subprocess
import sys

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(REPO, "examples", "durable_payment_langgraph.py")


def test_the_durable_langgraph_example_pays_once_and_the_ordinary_node_twice(tmp_path):
    path = os.pathsep.join([REPO] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    # UTF-8 both ways; see child() in test_durable_in_agent_tools.py. The
    # temp variables keep the example's work folders inside tmp_path.
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=path, PYTHONIOENCODING="utf-8",
               TMPDIR=str(tmp_path), TEMP=str(tmp_path), TMP=str(tmp_path))
    proc = subprocess.run([sys.executable, EXAMPLE], capture_output=True, encoding="utf-8",
                          errors="replace", env=env, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = proc.stdout.splitlines()
    assert "ordinary node:        2 payments for RR-101" in lines, proc.stdout
    assert "durable=True node:    1 payment for RR-101" in lines, proc.stdout
    assert sum("paid, and the process dies before the node returns" in l for l in lines) == 2, proc.stdout
