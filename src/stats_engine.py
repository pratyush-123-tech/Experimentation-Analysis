"""
src/stats_engine.py
Core Classical Statistical Computation Engine for A/B Testing Analysis.

Implements standard inference math without any Machine Learning:
1. Sample Ratio Mismatch (SRM) Check via Pearson's Chi-Square test.
2. CUPED (Controlled Experiments Using Pre-Experiment Data) variance reduction.
3. Sequential Testing (mSPRT / O'Brien-Fleming style boundaries) to protect against p-hacking.
"""

import numpy as np
import pandas as pd
from scipy import stats


def check_srm(
    count_control: int,
    count_treatment: int,
    target_ratio_treatment: float = 0.50,
    alpha: float = 0.05,
) -> dict:
    """
    Performs Pearson's Chi-Square test for Sample Ratio Mismatch (SRM).

    If a bug in logging or routing causes an asymmetric exposure split (e.g. 52/48 instead of 50/50),
    any resulting metric lift cannot be trusted due to systematic selection bias.

    Args:
        count_control: Number of users enrolled in Control (Group A).
        count_treatment: Number of users enrolled in Treatment (Group B).
        target_ratio_treatment: Expected proportion of treatment assignments (default 0.50).
        alpha: Significance level used as the SRM alarm threshold (default 0.05).
               Industry commonly uses a stricter 0.01 specifically for SRM checks;
               here we respect the user-selected alpha for consistency.

    Returns:
        dict containing observed counts, expected counts, chi2 statistic, p-value, and status flag.
    """
    total_users = count_control + count_treatment
    if total_users == 0:
        return {"chi2": 0.0, "p_value": 1.0, "srm_flag": False, "message": "No users observed."}

    expected_treatment = total_users * target_ratio_treatment
    expected_control   = total_users * (1.0 - target_ratio_treatment)

    observed = np.array([count_control, count_treatment])
    expected = np.array([expected_control, expected_treatment])

    chi2_stat, p_val = stats.chisquare(f_obs=observed, f_exp=expected)

    srm_flag = (p_val < alpha)

    status_msg = (
        f"ALERT: Sample Ratio Mismatch detected (p={p_val:.5f} < alpha={alpha}). "
        "Asymmetric routing bug exists; do not read metric lifts."
        if srm_flag else
        f"HEALTHY: Cohort allocation matches target sample ratio (p={p_val:.5f} >= alpha={alpha}). "
        "No selection bias detected."
    )

    return {
        "count_control":   count_control,
        "count_treatment": count_treatment,
        "observed_ratio":  round(count_treatment / total_users, 4),
        "chi2":            round(float(chi2_stat), 3),
        "p_value":         round(float(p_val), 5),
        "alpha_threshold": alpha,
        "srm_flag":        srm_flag,
        "message":         status_msg
    }


def compute_cuped_metrics(df_users: pd.DataFrame, alpha: float = 0.05) -> dict:
    """
    Applies classical CUPED (Controlled Experiments Using Pre-Experiment Data) variance shrinkage.

    We use historical pre-experiment spend (X) to explain away baseline user noise in post-test spend (Y).
    By calculating theta = Cov(Y, X) / Var(X), we define:
        Y_cuped = Y - theta * (X - mean(X))

    Since E[X - mean(X)] = 0, the group mean is unbiased while sample variance is reduced by (1 - rho^2),
    shrinking confidence intervals and revealing real winners faster without additional sample size.

    Args:
        df_users: DataFrame with columns ['variant_id', 'baseline_spend_X', 'observed_experiment_spend_Y'].
                  NOTE: This function does not mutate the input; it returns a copy.
        alpha: Significance level for confidence interval construction (default 0.05 = 95% CI).

    Returns:
        dict containing Standard vs. CUPED means, standard errors, variance shrinkage %, and p-values.
    """
    # Work on a copy to avoid mutating the caller's DataFrame
    df = df_users.copy()

    X = df['baseline_spend_X'].values
    Y = df['observed_experiment_spend_Y'].values

    cov_xy = np.cov(X, Y, ddof=1)[0, 1]
    var_x  = np.var(X, ddof=1)

    theta = cov_xy / var_x if var_x > 0 else 0.0

    # Apply CUPED adjustment: removes individual baseline noise from each observation
    df['spend_Y_cuped'] = Y - theta * (X - np.mean(X))

    # Separate Control and Treatment groups
    ctrl = df[df['variant_id'] == 'Control (A)']
    trt  = df[df['variant_id'] == 'Treatment (B)']

    # --- Standard (unadjusted) metrics ---
    mean_c, std_c, n_c = ctrl['observed_experiment_spend_Y'].mean(), ctrl['observed_experiment_spend_Y'].std(ddof=1), len(ctrl)
    mean_t, std_t, n_t = trt['observed_experiment_spend_Y'].mean(),  trt['observed_experiment_spend_Y'].std(ddof=1),  len(trt)

    se_standard    = np.sqrt((std_c**2 / n_c) + (std_t**2 / n_t))
    lift_standard  = mean_t - mean_c
    t_stat_std     = lift_standard / se_standard if se_standard > 0 else 0.0
    p_val_standard = 2.0 * (1.0 - stats.norm.cdf(abs(t_stat_std)))

    # --- CUPED-adjusted metrics ---
    mean_c_cuped, std_c_cuped = ctrl['spend_Y_cuped'].mean(), ctrl['spend_Y_cuped'].std(ddof=1)
    mean_t_cuped, std_t_cuped = trt['spend_Y_cuped'].mean(),  trt['spend_Y_cuped'].std(ddof=1)

    se_cuped    = np.sqrt((std_c_cuped**2 / n_c) + (std_t_cuped**2 / n_t))
    lift_cuped  = mean_t_cuped - mean_c_cuped
    t_stat_cup  = lift_cuped / se_cuped if se_cuped > 0 else 0.0
    p_val_cuped = 2.0 * (1.0 - stats.norm.cdf(abs(t_stat_cup)))

    # Variance shrinkage percentage
    pooled_var_old = (std_c**2 + std_t**2) / 2.0
    pooled_var_new = (std_c_cuped**2 + std_t_cuped**2) / 2.0
    shrinkage_pct  = ((pooled_var_old - pooled_var_new) / pooled_var_old) * 100.0

    # Z-multiplier derived from selected alpha (e.g. 1.96 at 0.05, 2.576 at 0.01, 1.645 at 0.10)
    z_mult = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_label = f"{int(round((1 - alpha) * 100))}% CI"

    # Return the CUPED-adjusted per-user DataFrame so callers can plot distributions
    return {
        "theta_cov_factor":       round(float(theta), 4),
        "variance_shrinkage_pct": round(float(shrinkage_pct), 2),
        "alpha":                  alpha,
        "ci_label":               ci_label,
        "df_adjusted":            df,   # includes 'spend_Y_cuped' column for plotting
        "standard": {
            "control_mean":   round(float(mean_c), 3),
            "treatment_mean": round(float(mean_t), 3),
            "lift":           round(float(lift_standard), 3),
            "se":             round(float(se_standard), 4),
            "ci_lower":       round(float(lift_standard - z_mult * se_standard), 3),
            "ci_upper":       round(float(lift_standard + z_mult * se_standard), 3),
            "p_value":        round(float(p_val_standard), 5)
        },
        "cuped": {
            "control_mean":   round(float(mean_c_cuped), 3),
            "treatment_mean": round(float(mean_t_cuped), 3),
            "lift":           round(float(lift_cuped), 3),
            "se":             round(float(se_cuped), 4),
            "ci_lower":       round(float(lift_cuped - z_mult * se_cuped), 3),
            "ci_upper":       round(float(lift_cuped + z_mult * se_cuped), 3),
            "p_value":        round(float(p_val_cuped), 5)
        }
    }


def compute_sequential_boundaries(df_daily_series: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """
    Computes daily z-statistics and sequential significance stopping boundaries (O'Brien-Fleming style).

    If a Product Manager checks static t-test results daily (peeking), false positives accumulate.
    Sequential stopping boundaries curve upwards during early days (requiring stronger evidence when
    sample sizes are small) and converge toward the standard 1.96 threshold at full maturity.

    Args:
        df_daily_series: Daily metrics aggregated by day_number and variant_id.
        alpha: False positive risk threshold (default 5% / 0.05).

    Returns:
        DataFrame with day_number, cumulative z-score, static threshold, sequential boundary,
        and daily cumulative lift with 95% CI bands.
    """
    days     = sorted(df_daily_series['day_number'].unique())
    max_days = max(days)

    results = []

    for d in days:
        sub  = df_daily_series[df_daily_series['day_number'] <= d]
        ctrl = sub[sub['variant_id'] == 'Control (A)']
        trt  = sub[sub['variant_id'] == 'Treatment (B)']

        if len(ctrl) == 0 or len(trt) == 0:
            continue

        mean_c = ctrl['daily_mean_spend'].mean()
        mean_t = trt['daily_mean_spend'].mean()

        # Standard error of the difference between group means.
        # Use the average daily user count (not cumulative sum) so that SE reflects
        # a typical daily observation, keeping z-scores in a sensible range.
        avg_n_c = max(1, ctrl['daily_users'].mean())
        avg_n_t = max(1, trt['daily_users'].mean())
        var_c   = ctrl['daily_var_spend'].mean() / avg_n_c
        var_t   = trt['daily_var_spend'].mean() / avg_n_t
        se_diff = np.sqrt(var_c + var_t)

        lift    = mean_t - mean_c

        # Cumulative z-statistic: scales with sqrt(d) because averaging d days of data
        # reduces the SE of the cumulative mean by sqrt(d) relative to a single day's SE.
        # z(d) = lift / (SE_daily / sqrt(d)) = lift * sqrt(d) / SE_daily
        # The sequential boundary also decays as 1/sqrt(d/T), so they intersect at a finite day d*.
        z_score = (lift * np.sqrt(float(d)) / se_diff) if se_diff > 0 else 0.0

        # O'Brien-Fleming boundary: scales with 1/sqrt(information fraction)
        # On Day 1: boundary is very high. On final day: converges to standard alpha threshold.
        info_fraction      = np.sqrt(float(d) / float(max_days))
        static_threshold   = float(stats.norm.ppf(1.0 - alpha / 2.0))   # e.g., 1.96 at alpha=0.05
        sequential_boundary = static_threshold / info_fraction

        # CI ribbon width derived from selected alpha (not hardcoded to 1.96)
        z_mult   = stats.norm.ppf(1.0 - alpha / 2.0)
        ci_half  = z_mult * se_diff
        ci_lower = lift - ci_half
        ci_upper = lift + ci_half

        results.append({
            'day_number':           d,
            'observation_date':     sub['observation_date'].max(),
            'cumulative_lift':      round(float(lift), 3),
            'ci_lower':             round(float(ci_lower), 3),
            'ci_upper':             round(float(ci_upper), 3),
            'z_score':              round(float(z_score), 3),
            'static_threshold':     round(float(static_threshold), 3),
            'sequential_boundary':  round(float(sequential_boundary), 3),
            'static_significant':   bool(abs(z_score) >= static_threshold),
            'sequential_significant': bool(abs(z_score) >= sequential_boundary)
        })

    return pd.DataFrame(results)
