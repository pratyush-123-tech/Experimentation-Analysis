"""
tests/test_stats.py
Unit tests verifying mathematical accuracy and statistical guarantees of the platform.
Run with: pytest tests/ -v  (from the project root, or with PYTHONPATH=. if needed)
"""

import numpy as np
import pandas as pd
import pytest
from src.stats_engine import check_srm, compute_cuped_metrics, compute_sequential_boundaries


def test_srm_healthy():
    """A perfectly balanced 50/50 split must pass the chi-square SRM check."""
    result = check_srm(5000, 5000)
    assert not result["srm_flag"], "SRM incorrectly flagged on balanced cohorts"
    assert result["p_value"] > 0.05, "P-value must be non-significant for a balanced split"


def test_srm_corrupted_pipeline():
    """An asymmetric logging split (5250 / 4750) must trigger the SRM red alert."""
    result = check_srm(4750, 5250)
    assert result["srm_flag"],          "SRM detector failed to catch biased cohort allocation"
    assert result["p_value"] < 0.01,    "P-value must be very small for an asymmetric split"


def test_cuped_variance_reduction():
    """
    CUPED must reduce standard error when the pre-experiment baseline is correlated
    with the experimental outcome (which is the standard real-world condition).
    """
    np.random.seed(101)
    n = 2000
    X = np.random.lognormal(mean=3.0, sigma=0.8, size=n)
    variants = np.random.choice(["Control (A)", "Treatment (B)"], size=n)
    lift = np.where(variants == "Treatment (B)", 3.0, 0.0)
    # Strong correlation: Y is ~80% of X plus noise and a treatment lift
    Y = (X * 0.8) + lift + np.random.normal(0, 5.0, size=n)

    df = pd.DataFrame({
        "variant_id":                  variants,
        "baseline_spend_X":            X,
        "observed_experiment_spend_Y": Y,
    })

    res = compute_cuped_metrics(df)

    assert res["variance_shrinkage_pct"] > 0, \
        "CUPED must yield positive variance reduction when baseline is correlated with outcome"
    assert res["cuped"]["se"] < res["standard"]["se"], (
        f"CUPED SE ({res['cuped']['se']}) must be less than Standard SE ({res['standard']['se']})"
    )

    # Confirm the function does NOT mutate the caller's DataFrame
    assert "spend_Y_cuped" not in df.columns, \
        "compute_cuped_metrics() must not mutate the input DataFrame"

    print(
        f"\n[CUPED] Variance shrunk by {res['variance_shrinkage_pct']:.2f}% | "
        f"SE: {res['standard']['se']} -> {res['cuped']['se']}"
    )


def test_cuped_returns_adjusted_dataframe():
    """compute_cuped_metrics must return a 'df_adjusted' key containing spend_Y_cuped column."""
    np.random.seed(7)
    n = 500
    df = pd.DataFrame({
        "variant_id":                  np.random.choice(["Control (A)", "Treatment (B)"], size=n),
        "baseline_spend_X":            np.random.lognormal(3.0, 0.8, size=n),
        "observed_experiment_spend_Y": np.random.lognormal(3.2, 0.9, size=n),
    })
    res = compute_cuped_metrics(df)
    assert "df_adjusted" in res,                      "Return dict must contain df_adjusted key"
    assert "spend_Y_cuped" in res["df_adjusted"].columns, \
        "df_adjusted must contain spend_Y_cuped column"


def test_sequential_boundaries_early_days_are_stricter():
    """
    Sequential stopping boundaries on Day 1 must be substantially higher than
    the static alpha threshold to prevent false positives from early peeking.
    """
    days = list(range(1, 15))
    df_series = pd.DataFrame({
        "day_number":         days * 2,
        "observation_date":   ["2026-06-01"] * 28,
        "variant_id":         ["Control (A)"] * 14 + ["Treatment (B)"] * 14,
        "daily_users":        [500] * 28,
        "daily_mean_spend":   [20.0] * 14 + [22.5] * 14,
        "daily_var_spend":    [100.0] * 28,
        "conversion_rate_pct": [5.0] * 28,
    })

    df_res = compute_sequential_boundaries(df_series, alpha=0.05)

    day1_boundary  = df_res.loc[df_res["day_number"] == 1, "sequential_boundary"].values[0]
    static_thresh  = df_res.loc[df_res["day_number"] == 1, "static_threshold"].values[0]

    assert day1_boundary > static_thresh * 2.0, (
        f"Day 1 sequential boundary ({day1_boundary:.2f}) must be much higher "
        f"than static threshold ({static_thresh:.2f}) to prevent false positives"
    )
    print(f"\n[Sequential] Day 1 boundary: {day1_boundary:.2f} vs static: {static_thresh:.2f}")


def test_sequential_output_has_ci_columns():
    """Sequential output must include ci_lower and ci_upper for CI ribbon plotting."""
    days = list(range(1, 8))
    df_series = pd.DataFrame({
        "day_number":         days * 2,
        "observation_date":   ["2026-06-01"] * 14,
        "variant_id":         ["Control (A)"] * 7 + ["Treatment (B)"] * 7,
        "daily_users":        [300] * 14,
        "daily_mean_spend":   [15.0] * 7 + [17.0] * 7,
        "daily_var_spend":    [80.0] * 14,
        "conversion_rate_pct": [4.0] * 14,
    })
    df_res = compute_sequential_boundaries(df_series, alpha=0.05)
    assert "ci_lower" in df_res.columns, "Sequential output must contain ci_lower column"
    assert "ci_upper" in df_res.columns, "Sequential output must contain ci_upper column"
    assert (df_res["ci_upper"] > df_res["ci_lower"]).all(), \
        "ci_upper must always exceed ci_lower"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
