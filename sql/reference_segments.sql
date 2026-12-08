-- Payments and refunds each have their own accounting date and grain.
WITH paid AS (
    SELECT substr(paid_on, 1, 7) AS month, region, channel,
           SUM(paid_cents) AS paid_cents, COUNT(*) AS paid_orders
    FROM orders
    GROUP BY 1, 2, 3
), refunded AS (
    SELECT substr(r.confirmed_on, 1, 7) AS month, o.region, o.channel,
           SUM(r.refund_cents) AS refund_cents
    FROM refunds r JOIN orders o USING (order_id)
    GROUP BY 1, 2, 3
)
SELECT b.month, b.region, b.channel, b.version AS budget_version,
       b.planned_paid_cents, b.planned_refund_cents,
       COALESCE(p.paid_orders, 0) AS paid_orders,
       COALESCE(p.paid_cents, 0) AS paid_cents,
       COALESCE(r.refund_cents, 0) AS refund_cents,
       b.planned_paid_cents - b.planned_refund_cents AS planned_net_cents,
       COALESCE(p.paid_cents, 0) - COALESCE(r.refund_cents, 0) AS actual_net_cents,
       COALESCE(p.paid_cents, 0) - b.planned_paid_cents AS paid_gap_cents,
       b.planned_refund_cents - COALESCE(r.refund_cents, 0) AS refund_impact_cents
FROM active_monthly_budget b
LEFT JOIN paid p USING (month, region, channel)
LEFT JOIN refunded r USING (month, region, channel)
ORDER BY b.month, b.region, b.channel;
