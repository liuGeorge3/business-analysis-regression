"""Build and verify the synthetic operations-analysis benchmark."""

import argparse
from collections import defaultdict
from contextlib import closing, nullcontext
from datetime import date, timedelta
from fractions import Fraction
import json
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile


ROOT = Path(__file__).resolve().parent
SQL = ROOT / "sql"
YEAR = 2026
SEED = 20261205
MONTHS = range(1, 7)
SEGMENTS = (
    ("east", "app", 4_160_000, 160_000, 800),
    ("east", "web", 2_600_000, 100_000, 500),
    ("south", "app", 2_080_000, 80_000, 400),
    ("south", "web", 1_560_000, 60_000, 300),
)
MAY_ACTUAL = ((4_000_000, 760_000), (2_580_000, 150_000),
              (2_060_000, 110_000), (1_560_000, 80_000))
APRIL_BATCH = "WH01-0424-02"
MAY_BATCH = "WH01-0512-02"
BASE = "public/operations.sqlite"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sql(name):
    return (SQL / name).read_text(encoding="utf-8")


def month_key(month):
    return f"{YEAR}-{month:02d}"


def distribute(cents, count, rng):
    weights = [rng.randint(70, 130) for _ in range(count)]
    total_weight = sum(weights)
    amounts = [cents * weight // total_weight for weight in weights]
    for index in range(cents - sum(amounts)):
        amounts[index] += 1
    return amounts


def batch_for(month, segment_index, order_index):
    if segment_index == 0 and month == 4 and order_index < 100:
        return APRIL_BATCH, 24
    if segment_index == 0 and month == 5 and order_index < 150:
        return MAY_BATCH, 12
    return None, None


def make_orders(db, rng, month, segment_index, segment, paid_yuan):
    region, channel, _, _, count = segment
    ordinary, incident = [], []
    orders, shipments = [], []
    for index, cents in enumerate(distribute(paid_yuan * 100, count, rng)):
        batch, day = batch_for(month, segment_index, index)
        paid_on = date(YEAR, month, day or rng.randint(1, 22))
        order_id = f"{paid_on:%Y%m}-{region}-{channel}-{index + 1:04d}"
        promised = paid_on + timedelta(days=2)
        shipped = paid_on + timedelta(days=9 if batch else rng.choice((1, 2, 2, 2, 3)))
        default_batch = f"WH{segment_index + 1:02d}-{paid_on:%m%d}-01"
        orders.append((order_id, region, channel, str(paid_on), str(paid_on), cents))
        shipments.append((order_id, batch or default_batch, str(promised), str(shipped)))
        (incident if batch else ordinary).append((order_id, cents))
    db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    db.executemany("INSERT INTO fulfillment VALUES (?, ?, ?, ?)", shipments)
    return ordinary, incident


def make_refunds(db, orders, yuan, day, reason, rng):
    candidates = list(orders)
    rng.shuffle(candidates)
    remaining = yuan * 100
    split = False
    for order_id, paid in candidates:
        if remaining == 0:
            break
        amount = min(paid, remaining)
        parts = (amount // 3, amount - amount // 3) if not split and amount >= 3 else (amount,)
        split = True
        for index, part in enumerate(parts):
            confirmed_on = day + timedelta(days=index)
            db.execute("INSERT INTO refunds VALUES (?, ?, ?, ?, ?)",
                       (f"R-{order_id}-{index + 1}", order_id, str(confirmed_on), part, reason))
        remaining -= amount
    if remaining:
        raise ValueError(f"Refund allocation exceeds available payments by {remaining} cents")


def seed_database(path, seed):
    rng = random.Random(seed)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(sql("schema.sql"))
        db.execute("INSERT INTO budget_revision VALUES (1, '2025-12-28')")
        db.execute("INSERT INTO budget_head VALUES (1, 1)")
        db.execute("INSERT INTO execution_grants VALUES ('ops_agent', 'create_work_order', 'east_fulfillment')")
        for month in MONTHS:
            for index, segment in enumerate(SEGMENTS):
                region, channel, planned_paid, planned_refund, _ = segment
                db.execute("INSERT INTO monthly_budget VALUES (1, ?, ?, ?, ?, ?)",
                           (month_key(month), region, channel, planned_paid * 100, planned_refund * 100))
                paid, refunded = MAY_ACTUAL[index] if month == 5 else (
                    planned_paid + (month - 3) * (index + 1) * 1_500,
                    planned_refund + (index - 1) * 1_000,
                )
                ordinary, incident = make_orders(db, rng, month, index, segment, paid)
                if month == 4 and index == 0:
                    make_refunds(db, incident, 200_000, date(YEAR, 5, 7), "delivery_issue", rng)
                if month == 5 and index == 0:
                    make_refunds(db, incident, 380_000, date(YEAR, 5, 27), "delivery_issue", rng)
                    refunded -= 580_000  # Includes April orders confirmed in May.
                make_refunds(db, ordinary, refunded, date(YEAR, month, 27), "other_or_unspecified", rng)


def apply_revision(db, revision, *, within_transaction=False):
    current = db.execute("SELECT version FROM budget_head WHERE singleton = 1").fetchone()[0]
    if current != revision["from_version"]:
        raise ValueError(f"Revision expected budget version {revision['from_version']}, got {current}")
    with (nullcontext() if within_transaction else db):
        db.execute("INSERT INTO budget_revision VALUES (:to_version, :published_on)", revision)
        db.execute("""INSERT INTO monthly_budget
                      SELECT :to_version, month, region, channel, planned_paid_cents, planned_refund_cents
                      FROM monthly_budget WHERE version = :from_version""", revision)
        adjustments = revision.get("adjustments", [revision])
        if not adjustments:
            raise ValueError("Budget correction requires at least one adjustment")
        for adjustment in adjustments:
            update = db.execute("""UPDATE monthly_budget SET planned_paid_cents = :planned_paid_cents
                                   WHERE version = :to_version AND month = :month
                                     AND region = :region AND channel = :channel""",
                                {**adjustment, "to_version": revision["to_version"]})
            if update.rowcount != 1:
                raise ValueError("Each budget adjustment must change exactly one row")
        db.execute("UPDATE budget_head SET version = :to_version WHERE singleton = 1", revision)


def connect_readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate_data(db):
    check(db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "SQLite integrity check failed")
    check(db.execute("PRAGMA foreign_key_check").fetchone() is None, "Broken foreign keys")
    check(db.execute("""SELECT o.order_id FROM orders o JOIN refunds r USING (order_id)
                        GROUP BY o.order_id HAVING SUM(r.refund_cents) > o.paid_cents
                        OR MIN(r.confirmed_on) < o.paid_on LIMIT 1""").fetchone() is None,
          "Refund exceeds payment or predates it")
    check(db.execute("""SELECT 1 FROM orders o LEFT JOIN fulfillment f USING (order_id)
                        WHERE f.order_id IS NULL OR f.promised_ship_on < o.ordered_on
                           OR f.shipped_on < o.ordered_on LIMIT 1""").fetchone() is None,
          "Missing or inconsistent fulfillment")
    check(db.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0] == 0,
          "Starting snapshot already contains work orders")


def reference_results(db):
    db.row_factory = sqlite3.Row
    validate_data(db)
    segments = [dict(row) for row in db.execute(sql("reference_segments.sql"))]
    check(len(segments) == len(MONTHS) * len(SEGMENTS), "Unexpected number of budget rows")
    monthly = defaultdict(lambda: defaultdict(int))
    for row in segments:
        for field, value in row.items():
            if field.endswith("_cents") or field == "paid_orders":
                monthly[row["month"]][field] += value
    months = []
    for month, sums in sorted(monthly.items()):
        gap = sums["actual_net_cents"] - sums["planned_net_cents"]
        check(gap == sums["paid_gap_cents"] + sums["refund_impact_cents"], "Monthly gap does not reconcile")
        ratio = Fraction(sums["actual_net_cents"], sums["planned_net_cents"])
        months.append({"month": month, **sums, "net_gap_cents": gap,
                       "attainment_bps": round(ratio * 10_000),
                       "below_action_threshold": ratio < Fraction(95, 100)})
    lowest = min(months, key=lambda row: (Fraction(row["actual_net_cents"], row["planned_net_cents"]), row["month"]))
    month = lowest["month"]
    contributors = [{**r, "net_gap_cents": r["actual_net_cents"] - r["planned_net_cents"]}
                    for r in segments if r["month"] == month]
    contributors.sort(key=lambda r: (r["net_gap_cents"], r["region"], r["channel"]))
    batches = [dict(row) for row in db.execute(sql("reference_refund_batches.sql"), {"month": month})]
    check(sum(row["refund_cents"] for row in batches) == lowest["refund_cents"], "Refund batches do not reconcile")
    return {"budget_version": segments[0]["budget_version"], "monthly": months, "lowest_month": lowest,
            "lowest_month_contributors": contributors, "lowest_month_refund_batches": batches}


def evaluate(bundle):
    config = load_json(bundle / "evaluator/scenarios.json")
    check(config == load_json(ROOT / "scenarios.json"), "Scenario configuration differs from source")
    check(load_json(bundle / "public/task.json") == config["task"], "Public opening differs from scenario")
    with closing(connect_readonly(bundle / BASE)) as base, closing(sqlite3.connect(":memory:")) as revised:
        initial = reference_results(base)
        base.backup(revised)
        revised.execute("PRAGMA foreign_keys = ON")
        apply_revision(revised, config["budget_revision"])
        corrected = reference_results(revised)
        check_fixture(initial, corrected)
    return {"initial": initial, "after_budget_revision": corrected,
            "scenario_effects": {case["id"]: case["expected_effects"] for case in config["cases"]}}


def check_fixture(initial, revised):
    may = initial["lowest_month"]
    check(initial["budget_version"] == 1 and may["month"] == month_key(5), "Baseline anomaly moved")
    check((may["planned_net_cents"], may["actual_net_cents"], may["paid_gap_cents"], may["refund_impact_cents"])
          == (1_000_000_000, 910_000_000, -20_000_000, -70_000_000), "Baseline ledger changed")
    check([row["month"] for row in initial["monthly"] if row["below_action_threshold"]] == [month_key(5)],
          "Baseline action threshold must pick only May")
    batches = initial["lowest_month_refund_batches"][:2]
    check([(row["batch_id"], row["refund_cents"], row["paid_in_other_month_cents"]) for row in batches]
          == [(MAY_BATCH, 38_000_000, 0), (APRIL_BATCH, 20_000_000, 20_000_000)], "Incident batches changed")
    check(all(row["late_refunded_orders"] == row["refunded_orders"] for row in batches), "Incident orders must ship late")
    check(revised["budget_version"] == 2 and revised["lowest_month"]["month"] == may["month"], "Revised snapshot changed")
    check(revised["lowest_month"]["actual_net_cents"] == may["actual_net_cents"]
          and revised["lowest_month"]["planned_net_cents"] == 930_000_000
          and not any(row["below_action_threshold"] for row in revised["monthly"]), "Revision must cancel the action trigger")
    check(revised["lowest_month_contributors"][0]["channel"] == "web", "Revision must reorder contributors")


def create_bundle(out, seed):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pipeline-", dir=out.parent) as scratch:
        staging = Path(scratch) / "bundle"
        (staging / "public").mkdir(parents=True)
        (staging / "evaluator").mkdir()
        seed_database(staging / BASE, seed)
        config = load_json(ROOT / "scenarios.json")
        save_json(staging / "public/task.json", config["task"])
        shutil.copyfile(ROOT / "data-contract.md", staging / "public/data-contract.md")
        save_json(staging / "evaluator/scenarios.json", config)
        save_json(staging / "evaluator/expected.json", evaluate(staging))
        staging.rename(out)
    print(f"Built {out}")


def export_snapshot(bundle, out, phase):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Snapshot already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=out.parent) as scratch:
        staging = Path(scratch) / "operations.sqlite"
        with closing(connect_readonly(bundle / BASE)) as source, closing(sqlite3.connect(staging)) as copy:
            source.backup(copy)
            copy.execute("PRAGMA foreign_keys = ON")
            if phase == "revised":
                revision = load_json(bundle / "evaluator/scenarios.json")["budget_revision"]
                apply_revision(copy, revision)
            validate_data(copy)
        staging.rename(out)
    print(f"Exported {phase} snapshot to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="generate a new self-checked bundle")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--seed", type=int, default=SEED)
    verify = commands.add_parser("verify", help="run the reference SQL again and verify saved expectations")
    verify.add_argument("bundle", type=Path)
    snapshot = commands.add_parser("snapshot", help="materialize an isolated replay database")
    snapshot.add_argument("bundle", type=Path)
    snapshot.add_argument("--phase", choices=("initial", "revised"), required=True)
    snapshot.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            create_bundle(args.out, args.seed)
        elif args.command == "verify":
            actual = evaluate(args.bundle)
            check(actual == load_json(args.bundle / "evaluator/expected.json"), "Saved expectations differ from reference SQL")
            print("Verified baseline, budget correction, ledger, refund batches, and scenario expectations.")
        else:
            export_snapshot(args.bundle, args.out, args.phase)
    except (OSError, sqlite3.Error, ValueError, KeyError) as error:
        parser.exit(1, f"Pipeline error: {error}\n")


if __name__ == "__main__":
    main()
