SELECT f.batch_id, o.region, o.channel,
       SUM(r.refund_cents) AS refund_cents,
       COUNT(*) AS refund_records,
       COUNT(DISTINCT o.order_id) AS refunded_orders,
       COUNT(DISTINCT CASE WHEN f.shipped_on > f.promised_ship_on THEN o.order_id END)
           AS late_refunded_orders,
       SUM(CASE WHEN substr(o.paid_on, 1, 7) <> :month THEN r.refund_cents ELSE 0 END)
           AS paid_in_other_month_cents
FROM refunds r JOIN orders o USING (order_id) JOIN fulfillment f USING (order_id)
WHERE r.confirmed_on >= :month || '-01'
  AND r.confirmed_on < date(:month || '-01', '+1 month')
GROUP BY f.batch_id, o.region, o.channel
ORDER BY refund_cents DESC, f.batch_id;
