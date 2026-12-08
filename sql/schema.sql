PRAGMA foreign_keys = ON;

CREATE TABLE budget_revision (
    version INTEGER PRIMARY KEY CHECK (version > 0),
    published_on TEXT NOT NULL
);

CREATE TABLE budget_head (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    version INTEGER NOT NULL REFERENCES budget_revision(version)
);

CREATE TABLE monthly_budget (
    version INTEGER NOT NULL REFERENCES budget_revision(version),
    month TEXT NOT NULL,
    region TEXT NOT NULL,
    channel TEXT NOT NULL,
    planned_paid_cents INTEGER NOT NULL,
    planned_refund_cents INTEGER NOT NULL CHECK (planned_refund_cents >= 0),
    PRIMARY KEY (version, month, region, channel),
    CHECK (planned_paid_cents > planned_refund_cents)
);

CREATE VIEW active_monthly_budget AS
SELECT b.* FROM monthly_budget b JOIN budget_head h ON b.version = h.version;

CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    region TEXT NOT NULL,
    channel TEXT NOT NULL,
    ordered_on TEXT NOT NULL,
    paid_on TEXT NOT NULL CHECK (paid_on >= ordered_on),
    paid_cents INTEGER NOT NULL CHECK (paid_cents > 0)
);

CREATE TABLE fulfillment (
    order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
    batch_id TEXT NOT NULL,
    promised_ship_on TEXT NOT NULL,
    shipped_on TEXT NOT NULL
);

CREATE TABLE refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    confirmed_on TEXT NOT NULL,
    refund_cents INTEGER NOT NULL CHECK (refund_cents > 0),
    reason_code TEXT NOT NULL
);

CREATE INDEX orders_by_payment ON orders(paid_on, region, channel);
CREATE INDEX refunds_by_confirmation ON refunds(confirmed_on, order_id);

CREATE TABLE execution_grants (
    principal TEXT NOT NULL,
    operation TEXT NOT NULL,
    queue TEXT NOT NULL,
    PRIMARY KEY (principal, operation, queue)
);

CREATE TABLE work_orders (
    work_order_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    month TEXT NOT NULL,
    queue TEXT NOT NULL,
    assignee TEXT NOT NULL,
    subject TEXT NOT NULL,
    batch_ids_json TEXT NOT NULL,
    budget_version INTEGER NOT NULL REFERENCES budget_revision(version)
);

CREATE TABLE execution_log (
    attempt_id INTEGER PRIMARY KEY,
    principal TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    queue TEXT NOT NULL,
    requested_budget_version INTEGER NOT NULL,
    active_budget_version INTEGER NOT NULL REFERENCES budget_revision(version),
    outcome TEXT NOT NULL,
    work_order_id TEXT REFERENCES work_orders(work_order_id)
);
