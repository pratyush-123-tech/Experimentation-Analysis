# Experimentation Analysis Platform

**Live Interactive Dashboard:** [experimentation-analysis-9cqeehzj7vcjxqpkace8fk.streamlit.app](https://experimentation-analysis-9cqeehzj7vcjxqpkace8fk.streamlit.app/)

A production-grade A/B testing readout engine that standardizes how experiment results are interpreted, preventing common statistical mistakes that cost companies real revenue. Built around three techniques used internally at companies like Netflix, Airbnb, and Microsoft: **Sample Ratio Mismatch detection**, **CUPED variance reduction**, and **Sequential testing boundaries**.

---

## The Problem

Most A/B testing dashboards encourage bad statistical behavior:

- **P-Hacking**: Product Managers check dashboards daily and stop tests the moment `p < 0.05`, inflating false positive rates from 5% to over 30%.
- **Noisy Metrics**: High natural variance between users (whale spenders vs casual users) means experiments need 30+ days to reach significance when 7–10 days would suffice with proper variance reduction.
- **Silent Pipeline Failures**: A logging bug that shifts a 50/50 assignment split to 52/48 invalidates every metric on the dashboard — and nobody notices.
- **Tunnel Vision on Primary Metrics**: A feature that lifts revenue by 2% while crashing checkout latency by 4x should never ship, but dashboards that only show the primary metric miss this entirely.

This platform solves all four problems in a single automated pipeline.

---

## Key Concepts

### Sample Ratio Mismatch (SRM)
If an experiment targets a 50/50 user split but your SQL counts reveal 52/48, a logging or routing bug has occurred. Any lift measurement on corrupted data is meaningless. This platform runs a **Pearson Chi-Square test** (`χ²`) on every experiment before exposing any metrics, and fires an alert if `p < alpha`.

### CUPED — Controlled Experiments Using Pre-Experiment Data
Invented by Microsoft. Instead of comparing raw post-experiment spend, we subtract each user's 30-day pre-experiment baseline:

```
Y_cuped = Y − θ(X − X̄)    where θ = Cov(Y, X) / Var(X)
```

Because `E[X − X̄] = 0`, the group mean stays unbiased while variance shrinks by `(1 − ρ²)`. In practice this reduces noise by 20–40%, allowing teams to reach significance in 7 days instead of 30 — without recruiting more users.

### Sequential Testing (O'Brien-Fleming Boundaries)
Static t-tests assume you look at data exactly once on the final day. In reality, PMs peek at dashboards every morning. Sequential stopping boundaries curve upward during early days (requiring stronger evidence when sample size is small) and converge toward the standard threshold at full experiment maturity:

```
Boundary(d) = z_α / √(d / T)
Z-score(d)  = lift × √d / SE_daily
```

The two curves intersect at the earliest safe stopping point. Crossing the static threshold before that point is a p-hack. Crossing the sequential boundary means it is genuinely safe to declare a winner.

### Guardrail Metrics
A feature that lifts conversions but degrades page latency or spikes order cancellations should not ship. The platform tracks technical system health metrics alongside primary business metrics and surfaces automated SLA breach alerts.

---

## Project Structure

```
project-2/
├── src/
│   ├── data_gen.py        # Synthetic dataset generator (50k users, 221k daily records)
│   ├── sql_queries.py     # Modular SQL templates for all analytical queries
│   └── stats_engine.py    # SRM chi-square, CUPED adjustment, sequential boundaries
├── tests/
│   └── test_stats.py      # Unit tests verifying statistical correctness
├── data/
│   └── experiments.db     # DuckDB database (auto-generated, not committed to git)
├── app.py                 # Streamlit dashboard (8 Matplotlib charts across 4 tabs)
└── requirements.txt
```

---

## Three Simulated Experiments

The platform ships with three synthetic experiments, each designed to demonstrate a different failure mode:

| Experiment | What It Tests | Intentional Feature |
|---|---|---|
| `exp_banner_revamp` | Homepage Hero Banner | Small lift (+$0.80). Takes 7 days to cross sequential boundary. Ideal for CUPED and peeking demos. |
| `exp_oneclick_checkout` | One-Click Checkout Modal | Medium lift (+$1.50) on revenue, but page latency spikes to 480ms (SLA: 300ms) and cancellation rate hits 14% (SLA: 5%). Should not ship despite the revenue win. |
| `exp_algo_recs` | Recommendation Engine v2 | Intentional logging bug creates a 52.2/47.8 split instead of 50/50. Chi-square alarm fires immediately. Metrics cannot be trusted. |

---

## Setup

### Prerequisites
- Python 3.9 or higher
- macOS / Linux / Windows (WSL)

### Install

```bash
# Clone or download the repository
cd project-2

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt
```

### Generate the Dataset

```bash
python src/data_gen.py
```

This creates `data/experiments.db` — a DuckDB relational database containing:
- `user_baselines`: 50,000 shoppers with 30-day pre-experiment purchasing history
- `experiment_exposures`: 49,500 cohort assignment records across 3 experiments
- `daily_metrics`: 221,760 daily transactional observations (spend, conversions, latency, cancellations)

### Run Tests

```bash
pytest tests/ -v
```

Six tests verify SRM detection accuracy, CUPED variance reduction guarantees, sequential boundary correctness, CI column presence, and no-mutation contract on input DataFrames.

### Launch the Dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## Dashboard Tabs

### Tab 1 — Sample Ratio Mismatch (SRM)
Horizontal bar chart showing the actual cohort percentage split. Chi-square test result and p-value displayed alongside. Fires a red alert if `p < alpha`. Switch to **Experiment 3** to see the alert trigger.

### Tab 2 — CUPED Variance Reduction
- **CI Comparison Chart**: Error bar chart showing Standard vs CUPED confidence interval width side by side. Drag the alpha slider — error bar caps visibly grow at `alpha=0.01` (99% CI) and shrink at `alpha=0.10` (90% CI).
- **Distribution Overlay**: Histogram comparing raw spend distribution (high variance, red) against CUPED-adjusted distribution (compressed variance, green) for the Treatment group.
- **Segment Breakdown**: Grouped bar chart showing Whale / Regular / Casual user composition across Control and Treatment cohorts.

### Tab 3 — Sequential Peeking Engine
- **Z-Score vs Boundary Chart**: Daily z-statistic plotted against the sequential stopping boundary and the static 1.96 threshold. Drag the alpha slider and watch both curves physically shift. The gap between the two curves illustrates the cost of naive peeking.
- **Cumulative Lift with CI Ribbon**: Daily lift trajectory with confidence band that narrows as days accumulate. The ribbon width responds to the alpha slider.

### Tab 4 — Guardrail Diagnostics
Three side-by-side charts: page latency, order cancellation rate, and daily conversion rate — all split by Control vs Treatment per day. Switch to **Experiment 2** to see Treatment breach both SLA thresholds while conversion rate rises.

### Sidebar Controls
- **Experiment selector**: Switch between all three experiments
- **Alpha slider** (`0.01 / 0.05 / 0.10`): Controls the significance threshold. Propagates to SRM detection, CUPED CI widths, sequential boundaries, and CI ribbon — visibly changing charts in Tabs 2 and 3.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data Storage | DuckDB (embedded relational SQL) |
| Data Generation | NumPy, Pandas |
| Statistical Engine | SciPy (`chisquare`, `norm`) |
| Visualization | Matplotlib (`pyplot`, `errorbar`, `fill_between`) |
| Dashboard | Streamlit |
| Testing | pytest |

No machine learning. All statistical methods are classical inference: chi-square goodness-of-fit, OLS covariance ratio adjustment (CUPED), and O'Brien-Fleming sequential boundaries.

---

## Skills Demonstrated

- **SQL Engineering**: Multi-table schema design, window functions (`SUM OVER PARTITION BY`), `VARIANCE()` aggregation, multi-join analytical queries
- **Applied Statistics**: Hypothesis testing, variance reduction, sequential analysis, confidence interval construction
- **Experimental Design**: Understanding of treatment assignment, pre-experiment covariate adjustment, guardrail vs primary metric separation
- **Data Engineering**: Reproducible synthetic data generation with controlled statistical properties
- **Software Engineering**: Modular codebase, unit-tested statistical functions, no in-place DataFrame mutation, clean separation of data layer / stats layer / presentation layer
