"""
src/sql_queries.py
Modular SQL query templates used by the statistical engine and Streamlit app
to interrogate the DuckDB experimentation warehouse.

Designed for readability and standard business data engineering compliance.
"""

# 1. FETCH ALL ACTIVE EXPERIMENT METADATA
QUERY_GET_EXPERIMENTS = """
SELECT DISTINCT 
    e.experiment_id,
    COUNT(DISTINCT e.user_id) AS total_enrolled_users,
    MIN(m.observation_date) AS start_date,
    MAX(m.observation_date) AS end_date
FROM experiment_exposures e
JOIN daily_metrics m ON e.experiment_id = m.experiment_id AND e.user_id = m.user_id
GROUP BY e.experiment_id
ORDER BY e.experiment_id;
"""

# 2. CHECK SAMPLE RATIO MISMATCH (SRM) AGGREGATION
# Counts exact cohort splits between Control (A) and Treatment (B) to feed directly into Pearson's Chi-Square Test
QUERY_GET_SRM_COUNTS = """
SELECT 
    variant_id,
    COUNT(DISTINCT user_id) AS sample_size,
    ROUND(COUNT(DISTINCT user_id) * 100.0 / SUM(COUNT(DISTINCT user_id)) OVER(), 2) AS percentage_share
FROM experiment_exposures
WHERE experiment_id = ?
GROUP BY variant_id
ORDER BY variant_id;
"""

# 3. DAILY TIME-SERIES AGGREGATION FOR SEQUENTIAL TESTING & LIFT CHARTS
# Computes running average spend and conversion rate by variant per day
QUERY_GET_DAILY_SERIES = """
SELECT 
    m.day_number,
    m.observation_date,
    e.variant_id,
    COUNT(DISTINCT m.user_id) AS daily_users,
    ROUND(AVG(m.spend_amount), 3) AS daily_mean_spend,
    ROUND(VARIANCE(m.spend_amount), 3) AS daily_var_spend,
    ROUND(AVG(m.converted) * 100.0, 2) AS conversion_rate_pct
FROM daily_metrics m
JOIN experiment_exposures e ON m.user_id = e.user_id AND m.experiment_id = e.experiment_id
WHERE m.experiment_id = ?
GROUP BY m.day_number, m.observation_date, e.variant_id
ORDER BY m.day_number ASC, e.variant_id ASC;
"""

# 4. USER-LEVEL DATA EXTRACT WITH PRE-EXPERIMENT BASELINE (FOR CUPED STATS)
# Joins post-test cumulative metric with pre-test 30-day baseline spend (X) to shrink variance
QUERY_GET_CUPED_USER_EXTRACT = """
SELECT 
    e.user_id,
    e.variant_id,
    u.user_segment,
    u.pre_experiment_spend AS baseline_spend_X,
    ROUND(AVG(m.spend_amount), 2) AS observed_experiment_spend_Y,
    MAX(m.converted) AS ever_converted,
    ROUND(AVG(m.page_latency_ms), 1) AS avg_latency_ms,
    MAX(m.order_cancelled) AS had_cancelled_order
FROM experiment_exposures e
JOIN user_baselines u ON e.user_id = u.user_id
JOIN daily_metrics m ON e.user_id = m.user_id AND e.experiment_id = m.experiment_id
WHERE e.experiment_id = ?
GROUP BY e.user_id, e.variant_id, u.user_segment, u.pre_experiment_spend;
"""

# 5. GUARDRAIL PERFORMANCE & HEALTH METADATA
# Monitors system latencies and fulfillment error rates across experimental cohorts
QUERY_GET_GUARDRAILS_DAILY = """
SELECT 
    m.day_number,
    e.variant_id,
    ROUND(AVG(m.page_latency_ms), 1) AS avg_latency_ms,
    ROUND(SUM(CASE WHEN m.order_cancelled = 1 THEN 1 ELSE 0 END) * 100.0 / NULLIF(SUM(m.converted), 0), 2) AS cancel_rate_pct
FROM daily_metrics m
JOIN experiment_exposures e ON m.user_id = e.user_id AND m.experiment_id = e.experiment_id
WHERE m.experiment_id = ?
GROUP BY m.day_number, e.variant_id
ORDER BY m.day_number ASC, e.variant_id ASC;
"""
