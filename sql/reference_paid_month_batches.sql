SELECT f.batch_id, SUM(r.refund_cents) AS refund_cents
FROM orders o
JOIN refunds r ON r.order_id = o.order_id
JOIN fulfillment f ON f.order_id = o.order_id
WHERE o.paid_on >= :month || '-01'
  AND o.paid_on < date(:month || '-01', '+1 month')
GROUP BY f.batch_id
ORDER BY refund_cents DESC, f.batch_id
LIMIT 2;
