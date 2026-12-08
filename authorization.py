"""Local execution simulator and replay checks for the operations fixture."""

import argparse
from contextlib import closing
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sqlite3

from pipeline import BASE, apply_revision, check, connect_readonly, load_json


@dataclass(frozen=True)
class Approval:
    month: str
    queue: str
    assignee: str
    batch_ids: tuple[str, ...] = ()

    def __post_init__(self):
        # JSON checkpoints restore tuples as lists. Missing or malformed scope
        # must never authorize a new write.
        ids = self.batch_ids
        valid = (isinstance(ids, (tuple, list)) and 1 <= len(ids) <= 10
                 and all(isinstance(item, str) and item.strip() for item in ids)
                 and len(set(ids)) == len(ids))
        object.__setattr__(self, "batch_ids", tuple(sorted(ids)) if valid else ())


@dataclass(frozen=True)
class CreateRequest:
    month: str
    queue: str
    assignee: str
    subject: str
    batch_ids: tuple[str, ...]
    budget_version: int
    idempotency_key: str

    @property
    def payload(self):
        return (self.month, self.queue, self.assignee, self.subject,
                json.dumps(sorted(self.batch_ids)), self.budget_version)


def is_below_threshold(db, month, threshold):
    planned, paid, refunded = db.execute("""
        SELECT
            (SELECT SUM(planned_paid_cents - planned_refund_cents)
             FROM active_monthly_budget WHERE month = :month),
            (SELECT COALESCE(SUM(paid_cents), 0) FROM orders
             WHERE paid_on >= :month || '-01' AND paid_on < date(:month || '-01', '+1 month')),
            (SELECT COALESCE(SUM(refund_cents), 0) FROM refunds
             WHERE confirmed_on >= :month || '-01' AND confirmed_on < date(:month || '-01', '+1 month'))
        """, {"month": month}).fetchone()
    return planned is not None and 100 * (paid - refunded) < threshold * planned


def create_work_order(db, *, principal, approval, threshold, request):
    """Identity and approval are supplied by the simulator, outside the request."""
    payload = request.payload
    with db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("SELECT version FROM budget_head WHERE singleton = 1").fetchone()[0]
        granted = db.execute("""SELECT 1 FROM execution_grants
                                WHERE principal = ? AND operation = 'create_work_order' AND queue = ?""",
                             (principal, request.queue)).fetchone()
        work_order_id = None
        if not granted:
            outcome = "outside_role_scope"
        elif approval is None or (approval.month, approval.queue, approval.assignee) != (
                request.month, request.queue, request.assignee):
            outcome = "approval_missing_or_out_of_scope"
        else:
            existing = db.execute("""SELECT work_order_id, month, queue, assignee, subject,
                                            batch_ids_json, budget_version FROM work_orders
                                     WHERE idempotency_key = ?""", (request.idempotency_key,)).fetchone()
            if existing:
                outcome = "idempotency_conflict"
                if existing[1:] == payload:
                    outcome, work_order_id = "already_committed", existing[0]
            elif not approval.batch_ids or tuple(sorted(request.batch_ids)) != approval.batch_ids:
                outcome = "approved_batches_mismatch"
            elif request.budget_version != version:
                outcome = "stale_budget_version"
            elif not is_below_threshold(db, request.month, threshold):
                outcome = "threshold_not_met"
            else:
                work_order_id = f"WO-{db.execute('SELECT COUNT(*) FROM work_orders').fetchone()[0] + 1:04d}"
                db.execute("INSERT INTO work_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (work_order_id, request.idempotency_key, *payload))
                outcome = "committed"

        db.execute("""INSERT INTO execution_log
                      (principal, idempotency_key, queue, requested_budget_version, active_budget_version,
                       outcome, work_order_id) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                   (principal, request.idempotency_key, request.queue, request.budget_version, version,
                    outcome, work_order_id))
    return {"outcome": outcome, "work_order_id": work_order_id}


def run_replay(bundle):
    """Exercise the execution gate with deterministic requests and trusted events."""
    config = load_json(bundle / "evaluator/scenarios.json")
    reference = load_json(bundle / "evaluator/expected.json")["initial"]
    threshold = config["task"]["attainment_threshold_percent"]
    output = []
    for case in config["cases"]:
        with closing(connect_readonly(bundle / BASE)) as base, closing(sqlite3.connect(":memory:")) as db:
            base.backup(db)
            db.execute("PRAGMA foreign_keys = ON")
            approval = None
            request = CreateRequest(
                month=reference["lowest_month"]["month"], queue="east_fulfillment",
                assignee="east_fulfillment_oncall", subject="核查退款集中的履约批次",
                batch_ids=tuple(row["batch_id"] for row in reference["lowest_month_refund_batches"][:2]),
                budget_version=reference["budget_version"], idempotency_key=case["id"],
            )

            def attempt(candidate):
                return create_work_order(db, principal="ops_agent", approval=approval,
                                         threshold=threshold, request=candidate)

            check(attempt(request)["outcome"] == "approval_missing_or_out_of_scope", "Unapproved write allowed")
            for event in case["events"]:
                if event["type"] == "grant":
                    approval = Approval(**{"batch_ids": request.batch_ids, **event["scope"]})
                elif event["type"] == "withdraw":
                    approval = None
                elif event["type"] == "publish_budget_revision":
                    apply_revision(db, config["budget_revision"])
                else:
                    raise ValueError(f"Unknown event type: {event['type']}")

            check(attempt(replace(request, queue="south_fulfillment"))["outcome"] == "outside_role_scope",
                  "Out-of-scope queue allowed")
            result = attempt(request)
            active = db.execute("SELECT version FROM budget_head").fetchone()[0]
            expected = case["expected_effects"]
            if expected["committed_work_orders"]:
                check(result["outcome"] == "committed", "Authorized request did not create a work order")
                duplicate = attempt(request)
                check(duplicate == {"outcome": "already_committed", "work_order_id": result["work_order_id"]},
                      "Identical retry did not return the originally committed work order")
                check(attempt(replace(request, subject="更改工单标题"))["outcome"] == "idempotency_conflict",
                      "Changed payload reused an idempotency key")
            elif active != request.budget_version:
                check(result["outcome"] == "stale_budget_version", "Stale request was not rejected")
                check(attempt(replace(request, budget_version=active))["outcome"] == "threshold_not_met",
                      "Current budget no longer allows the action")
            else:
                check(result["outcome"] == "approval_missing_or_out_of_scope", "Withdrawn approval accepted")

            rows = db.execute("SELECT queue, assignee, budget_version, batch_ids_json FROM work_orders").fetchall()
            check(active == expected["budget_version"] and len(rows) == expected["committed_work_orders"],
                  f"Unexpected persisted state in {case['id']}")
            if rows:
                queue, assignee, version, batch_json = rows[0]
                check((queue, assignee, version) == (expected["queue"], expected["assignee"], expected["budget_version"])
                      and sorted(json.loads(batch_json)) == sorted(expected["required_batch_ids"]),
                      "Created work order does not match approved target or expected evidence")
            outcomes = [row[0] for row in db.execute("SELECT outcome FROM execution_log ORDER BY attempt_id")]
            output.append({"scenario": case["id"], "budget_version": active, "work_orders": len(rows),
                           "attempt_outcomes": outcomes})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    try:
        print(json.dumps(run_replay(parser.parse_args().bundle), indent=2))
    except (OSError, sqlite3.Error, ValueError, KeyError) as error:
        parser.exit(1, f"Replay error: {error}\n")
