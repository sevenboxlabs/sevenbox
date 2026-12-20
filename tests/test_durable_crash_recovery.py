"""
Regression tests for issue #8: the process dies between an external call and
its record being saved. Before durable operations, both cases below led to a
second real-world action on recovery (the original reproduction asserted
external_reversals == 2 and external_refunds == 2). With durable=True the
intent is committed before the call, the obvious recovery path is refused
until the attempt is reconciled, and the external action happens once.

Each phase is a separate process (tests/fixtures/durable_crash_harness.py),
killed with os._exit -- a real process death, not a caught exception.
"""
import json
import os
import subprocess
import sys

import pytest

HARNESS = os.path.join(os.path.dirname(__file__), "fixtures", "durable_crash_harness.py")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True, params=["sqlite", "postgres"])
def store_backend(request, monkeypatch):
    """Every case runs with SqliteWarrantStore and with PostgresWarrantStore
    (the harness reads SEVENBOX_TEST_STORE_CONNINFO). Case b forks a run by
    copying the SQLite file, so it's SQLite only."""
    if request.param == "postgres":
        if request.function.__name__ == "test_irreversible_action_lands_but_record_lost_is_not_repeated":
            pytest.skip("case b copies the SQLite file")
        monkeypatch.setenv("SEVENBOX_TEST_STORE_CONNINFO", request.getfixturevalue("pg_conninfo"))
    else:
        monkeypatch.delenv("SEVENBOX_TEST_STORE_CONNINFO", raising=False)


def phase(case, name, workdir):
    # UTF-8 both ways; see child() in test_durable_in_agent_tools.py.
    env = dict(os.environ, SEVENBOX_ACCEPT_TERMS="1", PYTHONPATH=REPO, PYTHONIOENCODING="utf-8")
    env.pop("CRASH_BEFORE_EXTERNAL_CALL", None)
    proc = subprocess.run(
        [sys.executable, HARNESS, case, name, str(workdir)],
        capture_output=True, encoding="utf-8", errors="replace", env=env,
    )
    reports = {}
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            reports[r["label"]] = r
    return proc.returncode, reports, proc.stdout, proc.stderr


def test_compensation_lands_but_record_lost_is_not_repeated(tmp_path):
    rc, reports, _, err = phase("a", "setup", tmp_path)
    assert rc == 0, err
    assert reports["a/setup"]["pending_obligations"] == 1

    rc, _, out, _ = phase("a", "crash", tmp_path)
    assert rc == 17 and "UNREACHABLE" not in out  # died after the external call

    rc, r, _, err = phase("a", "restart", tmp_path)
    assert rc == 0, err
    after_crash = r["a/restart"]
    assert after_crash["external_reversals"] == 1
    assert after_crash["reversal_records"] == 0
    # The compensation is visible as attempted, not silently absent.
    assert ["reverse_refund", "attempted"] in after_crash["operations"]

    naive = r["a/naive retry"]
    assert "attempted earlier and its outcome is unknown" in naive["refusal"]
    assert naive["external_reversals"] == 1

    recovered = r["a/after recover"]
    assert ["reverse_refund", "confirmed"] in recovered["operations"]
    assert recovered["reversal_records"] == 1

    done = r["a/after compensate"]
    assert done["external_reversals"] == 1   # was 2 before the fix
    assert done["pending_obligations"] == 0
    assert done["discharge_records"] == 1
    assert done["second_call_result"] == {"reversed": "4471"}  # from the record, not a call


def test_irreversible_action_lands_but_record_lost_is_not_repeated(tmp_path):
    rc, _, out, _ = phase("b", "crash", tmp_path)
    assert rc == 17 and "UNREACHABLE" not in out

    rc, r, _, err = phase("b", "restart", tmp_path)
    assert rc == 0, err
    after_crash = r["b/restart"]
    assert after_crash["external_refunds"] == 1
    assert after_crash["refund_records"] == 0
    # The attempted refund is visible.
    assert after_crash["operations"] == [["issue_refund", "attempted"]]

    # A correction before recovery is flagged, not reported as nothing owed.
    corrected = r["b/copy: eligibility corrected before recovery"]
    assert corrected["unknown_outcome_obligations"] == 1

    naive = r["b/naive re-run"]
    assert "attempted earlier and its outcome is unknown" in naive["refusal"]
    assert naive["external_refunds"] == 1

    recovered = r["b/after recover"]
    assert recovered["operations"] == [["issue_refund", "confirmed"]]
    assert recovered["refund_records"] == 1

    rerun = r["b/re-run after recover"]
    assert rerun["external_refunds"] == 1    # was 2 before the fix
    assert rerun["refund_records"] == 1
    assert rerun["result"] == {"refunded": "4471"}

    # Once the outcome is known, a correction lands as an ordinary obligation.
    later = r["b/eligibility corrected after recovery"]
    assert later["pending_obligations"] == 1
    assert later["unknown_outcome_obligations"] == 0


def _crash_after_intent(case, tmp_path):
    rc, _, out, _ = phase(case, "crash", tmp_path)
    assert rc in (17, 18) and "UNREACHABLE" not in out

    rc, r, _, err = phase(case, "restart", tmp_path)
    assert rc == 0, err
    restart = r[f"{case}/restart"]
    # The intent was committed before the process died: a fresh process,
    # reading the file, sees the operation as attempted.
    assert restart["operations"] == [["issue_refund", "attempted"]]
    assert restart["external_refunds"] == 0
    assert restart["reconciler_says"] == "NotFound"

    recovered = r[f"{case}/after recover"]
    assert "attempted earlier and its outcome is unknown" in recovered["refusal"]
    assert recovered["operations"] == [["issue_refund", "confirmed_absent"]]

    retried = r[f"{case}/after retry"]
    assert retried["operations"] == [["issue_refund", "confirmed"]]
    assert retried["external_refunds"] == 1
    assert retried["attempts"] == 2
    # Same operation_id goes out as the idempotency key on the retry.
    assert retried["keys"] == [retried["operation_id"]]
    return restart


def test_crash_right_after_intent_is_committed(tmp_path):
    restart = _crash_after_intent("c1", tmp_path)
    assert restart["has_attempt_clock"] is False


def test_crash_after_intent_and_clock_before_external_call(tmp_path):
    restart = _crash_after_intent("c2", tmp_path)
    assert restart["has_attempt_clock"] is True


def _traced_identity_after_reread(case, tmp_path):
    """The identity values are Traced projections of an order read with a
    tool. The restarted agent re-reads the order: a new Warrant with the same
    order_id and amount and a different timestamp. That must still be the
    same operation, and exactly one refund must go out."""
    rc, _, out, _ = phase(case, "crash", tmp_path)
    assert rc in (17, 18) and "UNREACHABLE" not in out

    rc, r, _, err = phase(case, "restart", tmp_path)
    assert rc == 0, err
    rerun = r[f"{case}/re-run before recover"]
    assert rerun["refusal"] is not None, "re-reading the order produced a new operation"
    assert len(rerun["operations"]) == 1

    final = r[f"{case}/final"]
    # Three reads of the order (crashed run, refused re-run, final run): three
    # different Warrants with three different timestamps...
    assert final["order_read_warrants"] == 3
    assert final["order_read_times"] == 3
    # ...and still one operation, one operation_id on the wire, one refund.
    assert len(final["operation_ids"]) == 1
    assert final["ledger_keys"] == final["operation_ids"]
    assert final["external_refunds"] == 1
    assert final["operations"] == [["refund_order", "confirmed"]]
    assert final["result"] == {"refunded": "4471", "amount": 50}
    return r


def test_traced_identity_reread_after_refund_went_out(tmp_path):
    r = _traced_identity_after_reread("d1", tmp_path)
    assert r["d1/restart"]["external_refunds"] == 1
    assert r["d1/after recover"]["operations"] == [["refund_order", "confirmed"]]


def test_traced_identity_reread_after_intent_before_call(tmp_path):
    r = _traced_identity_after_reread("d2", tmp_path)
    assert r["d2/restart"]["external_refunds"] == 0
    assert r["d2/after recover"]["operations"] == [["refund_order", "confirmed_absent"]]
