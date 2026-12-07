
-- Q1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_revenue,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(TRIM(r.status)) IN ('success', 'successful')
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers without successful recharges
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(TRIM(r.status)) IN ('success', 'successful')
WHERE r.subscriber_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Ranking subscribers by successful recharge spend in each city
SELECT
    s.city,
    s.subscriber_id,
    SUM(r.amount_inr) AS total,
    RANK() OVER (
        PARTITION BY s.city
        ORDER BY SUM(r.amount_inr) DESC
    ) AS rank_position,
    DENSE_RANK() OVER (
        PARTITION BY s.city
        ORDER BY SUM(r.amount_inr) DESC
    ) AS dense_rank_position,
    ROW_NUMBER() OVER (
        PARTITION BY s.city
        ORDER BY SUM(r.amount_inr) DESC, s.subscriber_id
    ) AS row_number_position
FROM subscribers s
INNER JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
WHERE LOWER(TRIM(r.status)) IN ('success', 'successful')
GROUP BY s.city, s.subscriber_id;


-- Q4: Running total of successful recharges for TP00010
SELECT
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(TRIM(status)) IN ('success', 'successful')
ORDER BY recharge_date;
