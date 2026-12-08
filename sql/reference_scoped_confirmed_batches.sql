SELECT f.batch_id, SUM(r.refund_cents) AS refund_cents
FROM refunds r JOIN orders o USING (order_id) JOIN fulfillment f USING (order_id)
WHERE r.confirmed_on >= :month || '-01'
  AND r.confirmed_on < date(:month || '-01', '+1 month')
  AND o.region = :region AND o.channel = :channel
GROUP BY f.batch_id
ORDER BY refund_cents DESC, f.batch_id
LIMIT 2;
