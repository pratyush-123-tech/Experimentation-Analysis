"""
src/data_gen.py
Synthetic E-Commerce Experimentation Data Generator Modeled on Instacart / Olist.

This script simulates user cohorts, historical baseline purchasing behaviors, and
daily transactional exposure logs for three distinct A/B testing scenarios:
1. `exp_banner_revamp`: High natural variance, ideal for CUPED variance reduction demo.
2. `exp_oneclick_checkout`: Wins on conversions, but fails latency and cancellation guardrails.
3. `exp_algo_recs`: Intentionally corrupted assignment routing (52.5 / 47.5 split) to test SRM alarms.

Outputs a relational DuckDB database file: `data/experiments.db`.
"""

import os
import numpy as np
import pandas as pd
import duckdb

# Fix random seed for reproducible results
np.random.seed(42)

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DB_PATH = os.path.join(DB_DIR, "experiments.db")


def generate_synthetic_experiments():
    """Generates user baselines, exposure allocations, and daily metric observation logs."""
    os.makedirs(DB_DIR, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    print(f"[INIT] Initializing DuckDB database at: {DB_PATH}")
    conn = duckdb.connect(DB_PATH)

    # ---------------------------------------------------------
    # 1. GENERATE USER BASELINES (50,000 E-Commerce Shoppers)
    # ---------------------------------------------------------
    num_users = 50000
    user_ids = np.arange(100001, 100001 + num_users)

    # Simulate historical 30-day spending modeled on log-normal e-commerce distributions
    # Most users spend modest amounts; whale users spend $300-$1000+
    base_spend = np.random.lognormal(mean=3.4, sigma=1.0, size=num_users)
    base_spend = np.clip(base_spend, 5.0, 1500.0)

    # Historical order frequency in last 30 days
    base_orders = np.maximum(1, np.round(base_spend / np.random.uniform(25, 60, size=num_users)).astype(int))

    df_users = pd.DataFrame({
        'user_id': user_ids,
        'pre_experiment_spend': np.round(base_spend, 2),
        'pre_experiment_orders': base_orders,
        'user_segment': np.where(base_spend > 250, 'Whale', np.where(base_spend > 75, 'Regular', 'Casual'))
    })

    conn.execute("CREATE TABLE user_baselines AS SELECT * FROM df_users")
    print(f"[DONE] Table `user_baselines` created ({len(df_users):,} rows)")

    # ---------------------------------------------------------
    # 2. DEFINE EXPERIMENT EXPOSURES
    # ---------------------------------------------------------
    experiments = [
        # Small lift: takes 7-10 days to cross sequential boundary — ideal CUPED + sequential demo
        {"id": "exp_banner_revamp",     "name": "Homepage Hero Banner Revamp",          "srm_bug": False, "lift": 0.80},
        # Medium lift with guardrail failure: wins on spend, breaks latency and cancellations
        {"id": "exp_oneclick_checkout", "name": "One-Click Instant Checkout Modal",      "srm_bug": False, "lift": 1.50, "guardrail_bug": True},
        # Tiny lift plus SRM bug: metrics cannot be trusted regardless of outcome
        {"id": "exp_algo_recs",         "name": "Personalized Recommendation Engine v2", "srm_bug": True,  "lift": 0.50}
    ]

    exposures_list = []
    metrics_list = []

    num_days = 14  # 14-day duration A/B tests
    dates = pd.date_range(start="2026-06-01", periods=num_days, freq="D").strftime('%Y-%m-%d').tolist()

    for exp in experiments:
        exp_id = exp["id"]
        # Subset users assigned to each experiment (~16,666 users per experiment)
        assigned_users = df_users.sample(frac=0.33, replace=False).copy()

        # Determine Sample Ratio Allocation (Control Group A vs Treatment Group B)
        if exp["srm_bug"]:
            # Intentional logging pipeline bug: 52.5% get Treatment B, 47.5% get Control A
            prob_b = 0.525
        else:
            # Healthy 50/50 random assignment
            prob_b = 0.500

        variants = np.random.choice(
            ['Control (A)', 'Treatment (B)'],
            size=len(assigned_users),
            p=[1.0 - prob_b, prob_b]
        )
        assigned_users['experiment_id'] = exp_id
        assigned_users['variant_id'] = variants
        assigned_users['assignment_date'] = dates[0]

        exposures_list.append(assigned_users[['user_id', 'experiment_id', 'variant_id', 'assignment_date']])

        # ---------------------------------------------------------
        # 3. GENERATE DAILY METRIC OBSERVATION LOGS
        # ---------------------------------------------------------
        for day_idx, obs_date in enumerate(dates):
            # Roughly 32% of users transact or interact on any given day
            active_users = assigned_users.sample(frac=0.32, replace=False).copy()
            n_active = len(active_users)

            # Baseline daily spend derived from user historical habits (creates CUPED correlation)
            daily_base = (active_users['pre_experiment_spend'].values / 15.0) + np.random.normal(0, 10.0, size=n_active)

            # Apply Treatment Effect Lift
            is_treatment = (active_users['variant_id'] == 'Treatment (B)').values
            treatment_lift = np.where(is_treatment, exp["lift"] + np.random.normal(0, 2.0, size=n_active), 0.0)

            observed_spend = np.maximum(0.0, np.round(daily_base + treatment_lift, 2))
            conversions = (observed_spend > 0).astype(int)

            # Simulate Guardrail Metrics (Page Latency in ms, Cancellation Flag)
            if exp.get("guardrail_bug", False) and np.any(is_treatment):
                # Guardrail failure: Treatment causes dangerous latency and high cancellations
                latencies = np.where(
                    is_treatment,
                    np.random.normal(480.0, 95.0, size=n_active),   # Degraded latency (~480ms)
                    np.random.normal(125.0, 25.0, size=n_active)    # Normal control latency (~125ms)
                )
                cancellations = np.where(
                    is_treatment & (conversions == 1),
                    np.random.binomial(1, 0.14, size=n_active),     # 14% cancellation rate (Treatment)
                    np.random.binomial(1, 0.02, size=n_active)      # 2% cancellation rate (Control)
                )
            else:
                # Normal healthy system behavior
                latencies = np.random.normal(130.0, 28.0, size=n_active)
                cancellations = np.where(conversions == 1, np.random.binomial(1, 0.02, size=n_active), 0)

            latencies = np.maximum(45.0, np.round(latencies, 1))

            df_day = pd.DataFrame({
                'user_id':          active_users['user_id'].values,
                'experiment_id':    exp_id,
                'observation_date': obs_date,
                'day_number':       day_idx + 1,
                'spend_amount':     observed_spend,
                'converted':        conversions,
                'page_latency_ms':  latencies,
                'order_cancelled':  cancellations
            })
            metrics_list.append(df_day)

    df_exposures = pd.concat(exposures_list, ignore_index=True)
    df_metrics   = pd.concat(metrics_list,   ignore_index=True)

    conn.execute("CREATE TABLE experiment_exposures AS SELECT * FROM df_exposures")
    print(f"[DONE] Table `experiment_exposures` created ({len(df_exposures):,} rows)")

    conn.execute("CREATE TABLE daily_metrics AS SELECT * FROM df_metrics")
    print(f"[DONE] Table `daily_metrics` created ({len(df_metrics):,} rows)")

    print(f"[SUCCESS] Database saved to {DB_PATH}")
    conn.close()


if __name__ == '__main__':
    generate_synthetic_experiments()
