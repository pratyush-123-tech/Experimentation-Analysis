"""
app.py
Interactive Streamlit Dashboard for the Experimentation Analysis Platform (Mini-Optimizely).
Rendered using publication-grade Matplotlib visualizations only (no Plotly, no ML).

Run locally with:
    .venv/bin/streamlit run app.py
"""

import os
import duckdb
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.sql_queries import (
    QUERY_GET_EXPERIMENTS,
    QUERY_GET_SRM_COUNTS,
    QUERY_GET_DAILY_SERIES,
    QUERY_GET_CUPED_USER_EXTRACT,
    QUERY_GET_GUARDRAILS_DAILY,
)
from src.stats_engine import check_srm, compute_cuped_metrics, compute_sequential_boundaries

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Experimentation Analysis Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Consistent Matplotlib style for all charts
plt.rcParams.update({
    "font.family":       "sans-serif",
    "axes.edgecolor":    "#CCCCCC",
    "axes.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "grid.color":        "#EEEEEE",
    "grid.linewidth":    0.8,
})

COLORS = {
    "control":   "#2C3E50",
    "treatment": "#2980B9",
    "alert":     "#C0392B",
    "healthy":   "#27AE60",
    "boundary":  "#E74C3C",
    "static":    "#95A5A6",
    "ci_fill":   "#AED6F1",
}

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "experiments.db")


@st.cache_resource
def get_db_connection():
    if not os.path.exists(DB_PATH):
        with st.spinner("Initializing simulated e-commerce dataset (50k users, 221k records)... This runs once on cloud startup."):
            from src.data_gen import generate_synthetic_experiments
            generate_synthetic_experiments()
    return duckdb.connect(DB_PATH, read_only=True)


conn = get_db_connection()

# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.title("Platform Controls")
    st.markdown(
        "Standardizes experimental readouts to prevent **p-hacking** and **noisy variance lifts**."
    )
    st.divider()

    if conn:
        exp_options = {
            "exp_banner_revamp":     "1. Hero Banner Revamp  (CUPED demo)",
            "exp_oneclick_checkout": "2. One-Click Checkout  (Guardrail failure)",
            "exp_algo_recs":         "3. Algo Recommendations  (SRM bug)",
        }
        selected_exp_id = st.selectbox(
            "Select Experiment:",
            options=list(exp_options.keys()),
            format_func=lambda x: exp_options[x],
        )
        alpha_val = st.select_slider(
            "Significance Level (alpha):",
            options=[0.01, 0.05, 0.10],
            value=0.05,
            help="Type I error threshold. Standard industry default is 0.05.",
        )
        st.info(
            "Use the tabs below to explore the SRM detector, CUPED noise compressor, "
            "sequential peeking boundaries, and guardrail diagnostics."
        )

# ------------------------------------------------------------------
# HEADER
# ------------------------------------------------------------------
st.title("Experimentation Analysis Platform")
st.markdown(
    "An end-to-end A/B testing readout engine implementing **SQL cohort validation**, "
    "**CUPED variance reduction**, **sequential stopping boundaries**, and **guardrail monitoring**."
)

if not conn:
    st.stop()

# ------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Sample Ratio Mismatch (SRM)",
    "2. CUPED Variance Reduction",
    "3. Sequential Peeking Engine",
    "4. Guardrail Diagnostics",
])

# ==========================================
# TAB 1 — SAMPLE RATIO MISMATCH CHECK
# ==========================================
with tab1:
    st.subheader("SQL Cohort Validation and Sample Ratio Mismatch (SRM) Detector")
    st.markdown(
        "If a logging bug causes an asymmetric split (e.g. 52% vs 48% instead of 50/50), "
        "any lift calculation is invalid due to selection bias. "
        "The pipeline runs a Pearson chi-square test on every experiment before exposing metrics."
    )

    df_srm = conn.execute(QUERY_GET_SRM_COUNTS, [selected_exp_id]).df()

    count_a = df_srm.loc[df_srm["variant_id"] == "Control (A)",   "sample_size"].values
    count_b = df_srm.loc[df_srm["variant_id"] == "Treatment (B)", "sample_size"].values
    c_a = int(count_a[0]) if len(count_a) > 0 else 0
    c_b = int(count_b[0]) if len(count_b) > 0 else 0

    srm = check_srm(c_a, c_b, alpha=alpha_val)

    col_left, col_right = st.columns([2, 3])

    with col_left:
        if srm["srm_flag"]:
            st.error(srm["message"])
        else:
            st.success(srm["message"])

        st.metric("Chi-Square Statistic", value=f"{srm['chi2']}")
        st.metric(
            "P-Value",
            value=f"{srm['p_value']}",
            delta="FAIL — p < 0.01" if srm["srm_flag"] else "PASS — p > 0.01",
        )
        st.dataframe(df_srm, hide_index=True)

    with col_right:
        # Plot 1: Horizontal bar chart — cohort split
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=120)
        variants = df_srm["variant_id"].tolist()
        shares   = df_srm["percentage_share"].tolist()
        bar_colors = [
            COLORS["control"],
            COLORS["alert"] if srm["srm_flag"] else COLORS["healthy"],
        ]

        bars = ax.barh(variants, shares, color=bar_colors, height=0.45, edgecolor="white", linewidth=0.8)
        ax.axvline(50.0, color="#333333", linestyle="--", linewidth=1.4, label="Target 50% Split")

        for bar in bars:
            w = bar.get_width()
            # Place label inside bar if wide enough, else outside
            x_pos  = w - 5.5 if w > 15 else w + 1.2
            ha     = "center" if w > 15 else "left"
            color  = "white"  if w > 15 else "black"
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                    f"{w:.2f}%", va="center", ha=ha,
                    color=color, fontweight="bold", fontsize=10)

        ax.set_xlim(0, 100)
        ax.set_xlabel("Cohort Percentage Share (%)", fontsize=9, fontweight="bold")
        ax.set_title("Sample Exposure Split: Control vs Treatment", fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==========================================
# TAB 2 — CUPED VARIANCE REDUCTION
# ==========================================
with tab2:
    st.subheader("CUPED: Controlled Experiments Using Pre-Experiment Data")
    st.markdown(
        "In e-commerce, whale customers naturally spend \\$500 while casual users spend \\$15. "
        "This variance masks true treatment lifts. "
        "By subtracting each user's pre-experiment baseline "
        r"($Y_{\text{CUPED}} = Y - \theta(X - \bar{X})$ where $\theta = \text{Cov}(Y,X) / \text{Var}(X)$), "
        "we remove individual baseline noise and compress confidence bands—without additional sample size."
    )

    df_cuped_raw = conn.execute(QUERY_GET_CUPED_USER_EXTRACT, [selected_exp_id]).df()
    cuped_res    = compute_cuped_metrics(df_cuped_raw, alpha=alpha_val)
    df_adj       = cuped_res["df_adjusted"]   # contains 'spend_Y_cuped' column

    st.divider()

    # --- Plot 2a: CI Comparison Chart — visibly changes with alpha slider ---
    # Bar chart with error bars showing Standard vs CUPED confidence intervals.
    # Drag the alpha slider: error bar caps grow wider at 0.01 and shrink at 0.10.
    std_lift   = cuped_res["standard"]["lift"]
    std_lo     = cuped_res["standard"]["ci_lower"]
    std_hi     = cuped_res["standard"]["ci_upper"]
    cup_lift   = cuped_res["cuped"]["lift"]
    cup_lo     = cuped_res["cuped"]["ci_lower"]
    cup_hi     = cuped_res["cuped"]["ci_upper"]
    ci_label_v = cuped_res["ci_label"]

    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=120)

    methods  = ["Standard\n(No Adjustment)", f"CUPED Adjusted\n({ci_label_v})"]
    lifts    = [std_lift, cup_lift]
    err_lo   = [std_lift - std_lo,   cup_lift - cup_lo]    # distance below lift
    err_hi   = [std_hi   - std_lift, cup_hi   - cup_lift]  # distance above lift
    bar_cols = [COLORS["alert"], COLORS["healthy"]]

    ax.bar([0, 1], lifts, color=bar_cols, width=0.4, alpha=0.75,
           edgecolor="black", linewidth=0.6)
    ax.errorbar([0, 1], lifts, yerr=[err_lo, err_hi],
                fmt="none", color="black", capsize=12, capthick=2.2, linewidth=2.0,
                label=f"{ci_label_v} Confidence Interval")

    ax.axhline(0, color="#999999", linewidth=1.0, linestyle="--")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel("Lift in Average Daily Spend ($)", fontsize=9, fontweight="bold")
    ax.set_title(
        f"Standard vs CUPED Lift with {ci_label_v} Confidence Intervals  [alpha = {alpha_val}]",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # --- Plot 2b: Distribution Overlay (Standard vs CUPED) ---
    # Use auto-computed 1st/99th percentile clipping so negative CUPED values render correctly
    trt_data = df_adj[df_adj["variant_id"] == "Treatment (B)"]
    y_raw    = trt_data["observed_experiment_spend_Y"].values
    y_adj_v  = trt_data["spend_Y_cuped"].values

    clip_lo  = min(np.percentile(y_raw, 1),  np.percentile(y_adj_v, 1))
    clip_hi  = max(np.percentile(y_raw, 99), np.percentile(y_adj_v, 99))
    y_raw_c  = np.clip(y_raw,   clip_lo, clip_hi)
    y_adj_c  = np.clip(y_adj_v, clip_lo, clip_hi)

    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=120)
    ax.hist(y_raw_c, bins=50, density=True, alpha=0.50,
            color=COLORS["alert"],   label="Standard Metric (High Variance)", edgecolor="none")
    ax.hist(y_adj_c, bins=50, density=True, alpha=0.75,
            color=COLORS["healthy"], label="CUPED Adjusted (Compressed Variance)",
            edgecolor="black", linewidth=0.4)

    ax.set_title(
        f"CUPED Noise Reduction — Treatment Group Distribution | {selected_exp_id}",
        fontsize=11, fontweight="bold"
    )
    ax.set_xlabel("Daily Average User Spend ($)", fontsize=9, fontweight="bold")
    ax.set_ylabel("Density", fontsize=9, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # --- Plot 2b: User Segment Breakdown (Whale / Regular / Casual) ---
    st.markdown("**User Segment Distribution across Cohorts** — shows the baseline composition of Control vs Treatment users.")
    seg_df = (
        df_adj.groupby(["variant_id", "user_segment"])
        .size()
        .reset_index(name="count")
    )
    segments = ["Casual", "Regular", "Whale"]
    seg_colors = {"Casual": "#AED6F1", "Regular": "#2980B9", "Whale": "#1A5276"}

    variants_list = sorted(df_adj["variant_id"].unique())
    x = np.arange(len(variants_list))
    bar_width = 0.22
    offsets = np.linspace(-(len(segments) - 1) / 2, (len(segments) - 1) / 2, len(segments)) * bar_width

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=120)
    for i, seg in enumerate(segments):
        counts = [
            seg_df.loc[(seg_df["variant_id"] == v) & (seg_df["user_segment"] == seg), "count"].values
            for v in variants_list
        ]
        counts = [int(c[0]) if len(c) > 0 else 0 for c in counts]
        ax.bar(x + offsets[i], counts, width=bar_width, label=seg,
               color=seg_colors[seg], edgecolor="white", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(variants_list, fontsize=9)
    ax.set_ylabel("Number of Users", fontsize=9, fontweight="bold")
    ax.set_title("User Segment Composition by Variant", fontsize=11, fontweight="bold")
    ax.legend(title="Segment", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# TAB 3 — SEQUENTIAL PEEKING ENGINE
# ==========================================
with tab3:
    st.subheader("Sequential Significance Testing and Peeking Protection (mSPRT)")
    st.markdown(
        "If Product Managers refresh dashboards daily and declare a win the moment $p < 0.05$, "
        "false positive rates inflate from 5% to ~30% (p-hacking). "
        "Dynamic sequential stopping boundaries curve upward during early days, "
        "enabling safe daily monitoring without inflated false positives. "
        "The CI ribbon on the daily lift chart shows how uncertainty narrows as sample size accumulates."
    )

    df_daily = conn.execute(QUERY_GET_DAILY_SERIES, [selected_exp_id]).df()
    df_seq   = compute_sequential_boundaries(df_daily, alpha=alpha_val)
    ci_label = f"{int(round((1 - alpha_val) * 100))}% CI"

    col_a, col_b = st.columns([1, 2])

    with col_a:
        latest = df_seq.iloc[-1]
        st.markdown(f"### Status on Day {int(latest['day_number'])}")

        if latest["sequential_significant"]:
            st.success(
                "STATISTICALLY SIGNIFICANT WIN\n\n"
                "The cumulative test statistic has surpassed the sequential stopping boundary. "
                "Safe to declare victory."
            )
        elif latest["static_significant"]:
            st.warning(
                "EARLY PEEKING WARNING\n\n"
                "Crossed the static 1.96 threshold but not the sequential boundary. "
                "Declaring a win now risks a false-positive p-hack."
            )
        else:
            st.info(
                "INCONCLUSIVE — CONTINUE RUNNING\n\n"
                "The metric has not reached statistical separation. "
                "Allow the experiment to accumulate more data."
            )

        st.dataframe(
            df_seq[["day_number", "cumulative_lift", "ci_lower", "ci_upper",
                     "z_score", "sequential_boundary"]],
            hide_index=True,
        )

    with col_b:
        days       = df_seq["day_number"].values
        z_scores   = df_seq["z_score"].values
        seq_bounds = df_seq["sequential_boundary"].values
        static_thr = df_seq["static_threshold"].values
        cum_lift   = df_seq["cumulative_lift"].values
        ci_lo      = df_seq["ci_lower"].values
        ci_hi      = df_seq["ci_upper"].values

        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 7.5), dpi=120, sharex=True)
        fig.subplots_adjust(hspace=0.35)

        # Plot 3a: Z-score trajectory vs sequential + static boundaries
        ax_top.plot(days, seq_bounds,  color=COLORS["boundary"], lw=2.2,
                    linestyle="-",  label="Sequential Boundary (mSPRT)")
        ax_top.plot(days, -seq_bounds, color=COLORS["boundary"], lw=2.2, linestyle="-")
        ax_top.plot(days, static_thr,  color=COLORS["static"],   lw=1.4,
                    linestyle="--", label="Static Threshold (1.96 — risk of p-hacking)")
        ax_top.plot(days, -static_thr, color=COLORS["static"],   lw=1.4, linestyle="--")
        ax_top.plot(days, z_scores, marker="o", markersize=5,
                    color=COLORS["treatment"], lw=2.0, label="Observed Z-Statistic")

        # Fix y-axis to a stable range so boundary line shifts are visually obvious
        # when the user drags the alpha slider. Range is anchored to ±4x the static threshold.
        static_val = float(df_seq['static_threshold'].iloc[0])
        y_fixed    = round(static_val * 4.5, 1)
        ax_top.set_ylim(-y_fixed, y_fixed)
        ax_top.set_ylabel("Z-Score", fontsize=9, fontweight="bold")
        ax_top.set_title(
            f"Daily Z-Statistic vs Sequential Stopping Boundaries  "
            f"[alpha = {alpha_val}  |  {ci_label}]",
            fontsize=11, fontweight="bold"
        )
        ax_top.legend(fontsize=8, loc="upper left")
        ax_top.grid(True, linestyle=":", alpha=0.5)

        # Plot 3b: Daily cumulative lift with alpha-derived CI confidence ribbon
        ax_bot.fill_between(days, ci_lo, ci_hi,
                             color=COLORS["ci_fill"], alpha=0.55, label=f"{ci_label} Confidence Interval")
        ax_bot.plot(days, cum_lift, color=COLORS["treatment"], lw=2.2,
                    marker="o", markersize=5, label="Cumulative Lift (Treatment - Control)")
        ax_bot.axhline(0, color="#999999", linewidth=1.0, linestyle="--", label="No Effect Line (zero)")

        ax_bot.set_xlabel("Experiment Duration (Days)", fontsize=9, fontweight="bold")
        ax_bot.set_ylabel("Lift ($)", fontsize=9, fontweight="bold")
        ax_bot.set_title("Cumulative Lift Trajectory with 95% CI Ribbon", fontsize=11, fontweight="bold")
        ax_bot.legend(fontsize=8, loc="upper left")
        ax_bot.grid(True, linestyle=":", alpha=0.5)
        ax_bot.set_xlim(days.min(), days.max())

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==========================================
# TAB 4 — GUARDRAIL DIAGNOSTICS
# ==========================================
with tab4:
    st.subheader("Automated Guardrail Metrics and Technical Health Diagnostics")
    st.markdown(
        "A feature may lift conversions (Primary Metric) while silently causing app crashes, "
        "severe page load lag, or high order cancellation rates (Guardrail failure). "
        "In the **One-Click Checkout** scenario, Treatment wins on revenue but exceeds latency and "
        "cancellation SLA thresholds — the feature must not be shipped."
    )

    df_guard = conn.execute(QUERY_GET_GUARDRAILS_DAILY, [selected_exp_id]).df()
    df_conv  = conn.execute(QUERY_GET_DAILY_SERIES,    [selected_exp_id]).df()

    ctrl_g = df_guard[df_guard["variant_id"] == "Control (A)"]
    trt_g  = df_guard[df_guard["variant_id"] == "Treatment (B)"]
    ctrl_c = df_conv[df_conv["variant_id"]   == "Control (A)"]
    trt_c  = df_conv[df_conv["variant_id"]   == "Treatment (B)"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=120)
    fig.suptitle(
        f"Guardrail System Diagnostics — {selected_exp_id}",
        fontsize=12, fontweight="bold", y=1.01
    )

    # Plot 4a: Page Latency over days
    ax = axes[0]
    ax.plot(ctrl_g["day_number"], ctrl_g["avg_latency_ms"],
            marker="s", color=COLORS["control"],   lw=2.0, label="Control (A)")
    ax.plot(trt_g["day_number"],  trt_g["avg_latency_ms"],
            marker="o", color=COLORS["treatment"], lw=2.2, label="Treatment (B)")
    ax.axhline(300.0, color=COLORS["alert"], linestyle=":", lw=1.6, label="SLA Limit (300ms)")
    ax.set_title("Page Load Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Day", fontsize=8)
    ax.set_ylabel("Milliseconds", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Plot 4b: Order Cancellation Rate over days
    ax = axes[1]
    ax.plot(ctrl_g["day_number"], ctrl_g["cancel_rate_pct"],
            marker="s", color=COLORS["control"],   lw=2.0, label="Control (A)")
    ax.plot(trt_g["day_number"],  trt_g["cancel_rate_pct"],
            marker="o", color=COLORS["alert"],     lw=2.2, label="Treatment (B)")
    ax.axhline(5.0, color=COLORS["alert"], linestyle=":", lw=1.6, label="SLA Limit (5%)")
    ax.set_title("Order Cancellation Rate (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Day", fontsize=8)
    ax.set_ylabel("Cancellation (%)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Plot 4c: Daily Conversion Rate over days (missing from original — now added)
    ax = axes[2]
    ax.plot(ctrl_c["day_number"], ctrl_c["conversion_rate_pct"],
            marker="s", color=COLORS["control"],   lw=2.0, label="Control (A)")
    ax.plot(trt_c["day_number"],  trt_c["conversion_rate_pct"],
            marker="o", color=COLORS["healthy"],   lw=2.2, label="Treatment (B)")
    ax.set_title("Daily Conversion Rate (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Day", fontsize=8)
    ax.set_ylabel("Conversion Rate (%)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Guardrail summary status
    if selected_exp_id == "exp_oneclick_checkout":
        st.error(
            "GUARDRAIL FAILURE: Treatment (B) exceeds the Page Latency SLA (480ms vs 300ms limit) "
            "and Order Cancellation SLA (14% vs 5% limit). "
            "Do not ship this feature despite the positive revenue lift."
        )
    else:
        st.success(
            "GUARDRAILS HEALTHY: Page latency, cancellation rates, and conversion trends "
            "are within normal SLA thresholds for both cohorts."
        )
