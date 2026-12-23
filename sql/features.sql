-- Point-in-time feature query: one row per customer using only the 6-month behaviour window.
-- Named parameter :as_of is the scoring date. The label is joined separately (see features.py).
WITH usage_stats AS (
    SELECT
        customer_id,
        AVG(minutes)                                    AS avg_minutes,
        AVG(data_gb)                                    AS avg_data_gb,
        AVG(CASE WHEN month_idx >  3 THEN data_gb END)  AS recent_data_gb,
        AVG(CASE WHEN month_idx <= 3 THEN data_gb END)  AS early_data_gb,
        SUM(late_payment)                               AS late_payments_6m
    FROM usage
    GROUP BY customer_id
),
ticket_stats AS (
    SELECT
        customer_id,
        COUNT(*)                                             AS tickets_6m,
        SUM(CASE WHEN category = 'billing' THEN 1 ELSE 0 END) AS billing_tickets_6m
    FROM support_tickets
    GROUP BY customer_id
)
SELECT
    c.customer_id,
    CAST((julianday(:as_of) - julianday(c.signup_date)) / 30.44 AS INTEGER) AS tenure_months,
    c.age,
    c.monthly_charge,
    c.plan,
    c.contract,
    c.payment_method,
    c.city_tier,
    COALESCE(u.avg_minutes, 0)       AS avg_minutes,
    COALESCE(u.avg_data_gb, 0)       AS avg_data_gb,
    COALESCE(u.recent_data_gb, 0)    AS recent_data_gb,
    COALESCE(u.early_data_gb, 0)     AS early_data_gb,
    COALESCE(u.late_payments_6m, 0)  AS late_payments_6m,
    COALESCE(t.tickets_6m, 0)        AS tickets_6m,
    COALESCE(t.billing_tickets_6m, 0) AS billing_tickets_6m
FROM customers c
LEFT JOIN usage_stats u  ON u.customer_id = c.customer_id
LEFT JOIN ticket_stats t ON t.customer_id = c.customer_id
