"""
Matplotlib & Seaborn visualization module for the Data Visualization Dashboard Project.

Implements all 10 required chart types plus 3 bonus charts and a data-quality
missingness audit chart using one cohesive "Editorial Coastal Analytics" theme:
- Primary Teal:   #0D9488
- Harbor Navy:    #0F2942
- Royal Blue:     #2563EB
- Warm Amber:     #D97706
- Coral Accent:   #E11D48
- Slate Neutral:  #64748B
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# ── Unified Design System Palette ────────────────────────────────────────────
PRIMARY_TEAL = "#0D9488"
LIGHT_TEAL = "#14B8A6"
HARBOR_NAVY = "#0F2942"
ROYAL_BLUE = "#2563EB"
WARM_AMBER = "#D97706"
CORAL_ACCENT = "#E11D48"
VIOLET_ACCENT = "#6366F1"
SLATE_TEXT = "#0F172A"
SLATE_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"
CARD_BG = "#FFFFFF"

PALETTE = [
    PRIMARY_TEAL,
    HARBOR_NAVY,
    ROYAL_BLUE,
    WARM_AMBER,
    CORAL_ACCENT,
    VIOLET_ACCENT,
    "#0891B2",
    "#059669",
    "#64748B",
    "#EA580C",
]

CORR_CMAP = sns.diverging_palette(220, 175, s=85, l=45, as_cmap=True)

CURRENCY_HINTS = ("price", "cost", "revenue", "income", "salary", "amount", "sales")


def apply_global_theme() -> None:
    """Configure consistent Matplotlib & Seaborn styling across every chart."""
    sns.set_theme(style="whitegrid", palette=PALETTE)
    mpl.rcParams.update(
        {
            "figure.facecolor": CARD_BG,
            "axes.facecolor": CARD_BG,
            "savefig.facecolor": CARD_BG,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": SLATE_TEXT,
            "axes.titlepad": 14,
            "axes.labelsize": 10.5,
            "axes.labelcolor": SLATE_MUTED,
            "axes.labelweight": "medium",
            "xtick.color": SLATE_MUTED,
            "ytick.color": SLATE_MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "#F8FAFC",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "Helvetica"],
            "figure.autolayout": False,
        }
    )


apply_global_theme()


def _pretty_label(col: str) -> str:
    """Convert snake_case column name to readable Title Case."""
    replacements = {
        "neighbourhood_group": "Neighbourhood Group",
        "neighbourhood": "Neighbourhood",
        "room_type": "Room Type",
        "price": "Nightly Price ($)",
        "minimum_nights": "Minimum Nights",
        "number_of_reviews": "Total Reviews",
        "number_of_reviews_ltm": "Reviews (Last 12m)",
        "reviews_per_month": "Reviews per Month",
        "availability_365": "Availability (Days/Yr)",
        "calculated_host_listings_count": "Host Listing Count",
        "last_review": "Last Review Date",
        "license_status": "License Status",
        "price_tier": "Price Tier",
        "host_type": "Host Portfolio Type",
        "review_activity": "Review Activity",
        "availability_band": "Availability Band",
        "latitude": "Latitude",
        "longitude": "Longitude",
    }
    return replacements.get(col, col.replace("_", " ").title())


def _is_currency(col: str) -> bool:
    return any(h in col.lower() for h in CURRENCY_HINTS)


def _format_axis(ax: plt.Axes, axis: str, col: str) -> None:
    """Apply clean currency or thousands formatting on numeric axes."""
    if _is_currency(col):
        fmt = mticker.FuncFormatter(lambda x, _: f"${x:,.0f}")
    else:
        fmt = mticker.FuncFormatter(lambda x, _: f"{x:,.0f}" if abs(x) >= 10 else f"{x:,.1f}")
    if axis == "x":
        ax.xaxis.set_major_formatter(fmt)
    else:
        ax.yaxis.set_major_formatter(fmt)


def _empty_figure(title: str, message: str = "No records match the current filters.") -> plt.Figure:
    """Return a clean, styled empty-state figure instead of raising errors."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.set_facecolor("#F8FAFC")
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.5,
        0.54,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=SLATE_TEXT,
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.43,
        message,
        ha="center",
        va="center",
        fontsize=10,
        color=SLATE_MUTED,
        transform=ax.transAxes,
    )
    fig.tight_layout()
    return fig


def _collapse_top_n(series: pd.Series, top_n: int = 6) -> pd.Series:
    """Keep top N categories and aggregate the tail into 'Other' for crisp visuals."""
    counts = series.astype(str).value_counts()
    if len(counts) <= top_n:
        return counts
    head = counts.iloc[: top_n - 1]
    other_sum = int(counts.iloc[top_n - 1 :].sum())
    return pd.concat([head, pd.Series({"Other": other_sum})])


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.0,
        1.02,
        text,
        transform=ax.transAxes,
        fontsize=9.0,
        color=SLATE_MUTED,
        va="bottom",
        ha="left",
    )


# ── 1. PIE CHART (Donut Style) ───────────────────────────────────────────────
def plot_pie_chart(df: pd.DataFrame, cat_col: str, top_n: int = 6) -> plt.Figure:
    """Required Chart #1: Proportional distribution of a categorical column."""
    if df.empty or cat_col not in df.columns:
        return _empty_figure("Pie Chart")

    counts = _collapse_top_n(df[cat_col].dropna(), top_n=top_n)
    if counts.empty:
        return _empty_figure("Pie Chart", f"No data available in '{cat_col}'.")

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    colors = PALETTE[: len(counts)]
    total = int(counts.sum())

    wedges, _texts, autotexts = ax.pie(
        counts.values,
        labels=None,
        colors=colors,
        startangle=135,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.5 else "",
        pctdistance=0.77,
        wedgeprops={"width": 0.44, "edgecolor": CARD_BG, "linewidth": 2.2},
        textprops={"fontsize": 9.2, "fontweight": "bold", "color": "#FFFFFF"},
    )
    for txt, pct in zip(autotexts, counts.values / total * 100):
        if pct < 3.5:
            txt.set_text("")

    ax.text(0, 0.06, f"{total:,}", ha="center", va="center", fontsize=17, fontweight="bold", color=SLATE_TEXT)
    ax.text(0, -0.14, "Records", ha="center", va="center", fontsize=9.2, color=SLATE_MUTED)

    legend_labels = [f"{idx}  ({val:,} • {val / total * 100:.1f}%)" for idx, val in counts.items()]
    ax.legend(
        wedges,
        legend_labels,
        title=_pretty_label(cat_col),
        title_fontsize=9.5,
        loc="center left",
        bbox_to_anchor=(0.94, 0.5),
        frameon=True,
    )
    ax.set_title(
        f"Share by {_pretty_label(cat_col)}",
        loc="left",
        pad=14,
        fontsize=12.8,
        fontweight="bold",
        color=SLATE_TEXT,
    )
    fig.subplots_adjust(left=0.02, right=0.58, top=0.86, bottom=0.06)
    return fig


# ── 2. HISTOGRAM ─────────────────────────────────────────────────────────────
def plot_histogram(df: pd.DataFrame, num_col: str, bins: int = 30, show_kde: bool = True) -> plt.Figure:
    """Required Chart #2: Frequency distribution of a numerical column with mean/median."""
    if df.empty or num_col not in df.columns:
        return _empty_figure("Histogram")

    vals = pd.to_numeric(df[num_col], errors="coerce").dropna()
    if vals.empty:
        return _empty_figure("Histogram", f"No numeric values in '{num_col}'.")

    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=150)
    sns.histplot(
        x=vals,
        bins=bins,
        kde=show_kde and vals.nunique() > 3,
        color=PRIMARY_TEAL,
        alpha=0.72,
        edgecolor=CARD_BG,
        linewidth=0.6,
        line_kws={"linewidth": 2.2, "color": HARBOR_NAVY},
        ax=ax,
    )

    mean_v = float(vals.mean())
    med_v = float(vals.median())
    fmt_v = (lambda v: f"${v:,.0f}") if _is_currency(num_col) else (lambda v: f"{v:,.1f}")

    ax.axvline(mean_v, color=CORAL_ACCENT, linestyle="--", linewidth=1.8, label=f"Mean: {fmt_v(mean_v)}")
    ax.axvline(med_v, color=WARM_AMBER, linestyle="-.", linewidth=1.8, label=f"Median: {fmt_v(med_v)}")

    ax.set_title(f"Distribution of {_pretty_label(num_col)}", loc="left", pad=22)
    _subtitle(ax, f"n = {len(vals):,}  •  Std Dev = {fmt_v(float(vals.std()))}  •  IQR = {fmt_v(float(vals.quantile(0.75) - vals.quantile(0.25)))}")
    ax.set_xlabel(_pretty_label(num_col))
    ax.set_ylabel("Frequency (Listing Count)")
    _format_axis(ax, "x", num_col)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── 3. LINE CHART ────────────────────────────────────────────────────────────
def plot_line_chart(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str | None = None,
    mode: str = "count",
) -> plt.Figure:
    """Required Chart #3: Monthly trend over time (volume or average metric)."""
    if df.empty or date_col not in df.columns:
        return _empty_figure("Line Chart", "No date column detected in dataset.")

    dt_series = pd.to_datetime(df[date_col], errors="coerce")
    valid = df.loc[dt_series.notna()].copy()
    if valid.empty:
        return _empty_figure("Line Chart", "No valid dates match the current filters.")

    valid["_period"] = dt_series.loc[valid.index].dt.to_period("M").dt.to_timestamp()

    if mode == "mean" and metric_col and metric_col in valid.columns:
        ts = valid.groupby("_period")[metric_col].mean().sort_index()
        y_label = f"Average {_pretty_label(metric_col)}"
        title = f"Monthly Average {_pretty_label(metric_col)} Trend"
        fmt_val = (lambda v: f"${v:,.0f}") if _is_currency(metric_col) else (lambda v: f"{v:,.1f}")
    elif mode == "median" and metric_col and metric_col in valid.columns:
        ts = valid.groupby("_period")[metric_col].median().sort_index()
        y_label = f"Median {_pretty_label(metric_col)}"
        title = f"Monthly Median {_pretty_label(metric_col)} Trend"
        fmt_val = (lambda v: f"${v:,.0f}") if _is_currency(metric_col) else (lambda v: f"{v:,.1f}")
    else:
        ts = valid.groupby("_period").size().sort_index()
        y_label = "Number of Listings"
        title = f"Monthly Activity Over {_pretty_label(date_col)}"
        fmt_val = lambda v: f"{v:,.0f}"

    if len(ts) < 2:
        return _empty_figure(title, "Need at least 2 distinct months to draw a trend line.")

    # Smooth lightly if series is very dense (> 36 months)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    ax.plot(ts.index, ts.values, color=PRIMARY_TEAL, linewidth=2.0, alpha=0.88, label="Monthly")
    ax.fill_between(ts.index, ts.values, color=PRIMARY_TEAL, alpha=0.10)

    if len(ts) >= 6:
        roll = ts.rolling(window=min(6, len(ts)), min_periods=1).mean()
        ax.plot(ts.index, roll.values, color=HARBOR_NAVY, linewidth=2.2, linestyle="--", label="6-Mo Rolling Avg")

    # Peak annotation
    peak_idx = ts.idxmax()
    peak_val = float(ts.max())
    ax.scatter([peak_idx], [peak_val], color=CORAL_ACCENT, s=55, zorder=5, edgecolor=CARD_BG, linewidth=1.4)
    ax.annotate(
        f"Peak: {fmt_val(peak_val)}\n({peak_idx.strftime('%b %Y')})",
        xy=(peak_idx, peak_val),
        xytext=(-52, -32) if peak_idx == ts.index[-1] else (10, -28),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=HARBOR_NAVY,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFFBEB", "edgecolor": "#FCD34D"},
        arrowprops={"arrowstyle": "->", "color": WARM_AMBER, "lw": 1.1},
    )

    ax.set_title(title, loc="left", pad=22)
    _subtitle(ax, f"{ts.index.min().strftime('%b %Y')} → {ts.index.max().strftime('%b %Y')}  •  {len(ts):,} months")
    ax.set_xlabel(_pretty_label(date_col))
    ax.set_ylabel(y_label)
    if mode in {"mean", "median"} and metric_col:
        _format_axis(ax, "y", metric_col)
    else:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── 4. BAR CHART ─────────────────────────────────────────────────────────────
def plot_bar_chart(
    df: pd.DataFrame,
    cat_col: str,
    num_col: str,
    agg: str = "median",
    top_n: int = 12,
) -> plt.Figure:
    """Required Chart #4: Sorted comparison of an aggregated numerical metric across categories."""
    if df.empty or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Bar Chart")

    grouped = (
        df.groupby(cat_col, observed=True)[num_col]
        .agg(["mean", "median", "sum", "count"])
        .reset_index()
    )
    if grouped.empty:
        return _empty_figure("Bar Chart")

    metric_col = agg if agg in {"mean", "median", "sum"} else "median"
    top_df = grouped.sort_values(metric_col, ascending=False).head(top_n).copy()
    top_df = top_df.sort_values(metric_col, ascending=True)

    fig, ax = plt.subplots(figsize=(7.6, max(4.2, 0.34 * len(top_df) + 1.4)), dpi=150)
    bar_colors = [PRIMARY_TEAL if i < len(top_df) - 1 else HARBOR_NAVY for i in range(len(top_df))]
    bars = ax.barh(top_df[cat_col].astype(str), top_df[metric_col], color=bar_colors, height=0.66, edgecolor="none")

    max_v = float(top_df[metric_col].max()) if len(top_df) else 1.0
    ax.set_xlim(0, max_v * 1.22 if max_v > 0 else 1.0)
    for bar, val, cnt in zip(bars, top_df[metric_col], top_df["count"]):
        lbl = f"${val:,.0f}" if _is_currency(num_col) else f"{val:,.1f}"
        ax.text(
            val + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{lbl}  (n={int(cnt):,})",
            va="center",
            ha="left",
            fontsize=8.3,
            color=SLATE_TEXT,
            fontweight="medium",
        )

    agg_title = metric_col.capitalize()
    ax.set_title(f"{agg_title} {_pretty_label(num_col)} by {_pretty_label(cat_col)}", loc="left", pad=22)
    _subtitle(ax, f"Showing top {len(top_df)} categories • Highlighted bar indicates highest {agg_title.lower()}")
    ax.set_xlabel(f"{agg_title} {_pretty_label(num_col)}")
    ax.set_ylabel("")
    _format_axis(ax, "x", num_col)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


# ── 5. SCATTER PLOT ──────────────────────────────────────────────────────────
def plot_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: str | None = None,
    max_points: int = 2500,
) -> plt.Figure:
    """Required Chart #5: Relationship between two numeric variables with trendline & Pearson r."""
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure("Scatter Plot")

    cols = [x_col, y_col] + ([hue_col] if hue_col and hue_col in df.columns else [])
    plot_df = df[cols].copy()
    plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
    plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[x_col, y_col])
    if len(plot_df) < 3:
        return _empty_figure("Scatter Plot", "Not enough valid numeric pairs to plot.")

    corr = float(plot_df[x_col].corr(plot_df[y_col]))
    if np.isnan(corr):
        corr = 0.0

    sampled = plot_df.sample(min(len(plot_df), max_points), random_state=42)

    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=150)
    use_hue = hue_col if (hue_col and hue_col in sampled.columns and sampled[hue_col].nunique() <= 8) else None
    sns.scatterplot(
        data=sampled,
        x=x_col,
        y=y_col,
        hue=use_hue,
        palette=PALETTE[: max(1, int(sampled[use_hue].nunique()))] if use_hue else None,
        color=PRIMARY_TEAL if not use_hue else None,
        alpha=0.58,
        s=34,
        edgecolor=CARD_BG,
        linewidth=0.35,
        ax=ax,
    )

    # Overall linear trendline
    if sampled[x_col].nunique() > 1:
        coeffs = np.polyfit(sampled[x_col], sampled[y_col], 1)
        x_line = np.linspace(sampled[x_col].min(), sampled[x_col].max(), 100)
        ax.plot(x_line, np.polyval(coeffs, x_line), color=HARBOR_NAVY, linewidth=2.0, linestyle="--", label="Linear Trend")

    ax.text(
        0.98,
        0.95,
        f"Pearson r = {corr:+.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color=HARBOR_NAVY,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDFA", "edgecolor": "#99F6E4"},
    )

    sample_note = f" (showing {len(sampled):,} of {len(plot_df):,} points)" if len(plot_df) > max_points else f" (n = {len(plot_df):,})"
    ax.set_title(f"{_pretty_label(x_col)} vs. {_pretty_label(y_col)}", loc="left", pad=22)
    _subtitle(ax, f"Relationship & linear trend{sample_note}")
    ax.set_xlabel(_pretty_label(x_col))
    ax.set_ylabel(_pretty_label(y_col))
    _format_axis(ax, "x", x_col)
    _format_axis(ax, "y", y_col)
    if use_hue:
        ax.legend(title=_pretty_label(use_hue), loc="upper left", frameon=True, fontsize=8.5)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── 6. BOX PLOT ──────────────────────────────────────────────────────────────
def plot_box_plot(df: pd.DataFrame, cat_col: str, num_col: str, top_n: int = 8) -> plt.Figure:
    """Required Chart #6: Spread, median, quartiles, and outliers across categories."""
    if df.empty or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Box Plot")

    top_cats = df[cat_col].astype(str).value_counts().head(top_n).index.tolist()
    sub = df.loc[df[cat_col].astype(str).isin(top_cats)].copy()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna(subset=[num_col])
    if sub.empty:
        return _empty_figure("Box Plot")

    order = sub.groupby(cat_col)[num_col].median().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    sns.boxplot(
        data=sub,
        x=cat_col,
        y=num_col,
        order=order,
        hue=cat_col,
        hue_order=order,
        palette=PALETTE[: len(order)],
        legend=False,
        width=0.58,
        linewidth=1.2,
        flierprops={"marker": "o", "markersize": 3.2, "markerfacecolor": CORAL_ACCENT, "alpha": 0.45, "markeredgecolor": "none"},
        ax=ax,
    )
    ax.set_title(f"Spread & Outliers: {_pretty_label(num_col)} by {_pretty_label(cat_col)}", loc="left", pad=22)
    _subtitle(ax, f"Ordered by median • Coral dots denote outlier observations (top {len(order)} groups)")
    ax.set_xlabel(_pretty_label(cat_col))
    ax.set_ylabel(_pretty_label(num_col))
    _format_axis(ax, "y", num_col)
    if len(order) > 4 or max(len(str(x)) for x in order) > 12:
        plt.setp(ax.get_xticklabels(), rotation=24, ha="right")
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── 7. HEATMAP ───────────────────────────────────────────────────────────────
def plot_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> plt.Figure:
    """Required Chart #7: Correlation matrix heatmap of numeric features."""
    cols = [c for c in numeric_cols if c in df.columns]
    cols = [c for c in cols if df[c].nunique(dropna=True) > 1]
    if df.empty or len(cols) < 2:
        return _empty_figure("Correlation Heatmap", "Need at least 2 varying numeric columns.")

    # Cap at 10 columns for readability
    cols = cols[:10]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    labels = [_pretty_label(c).replace(" (Days/Yr)", "").replace(" ($)", "") for c in cols]
    fig, ax = plt.subplots(figsize=(7.8, 5.4), dpi=150)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=CORR_CMAP,
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=1.0,
        linecolor=CARD_BG,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 8.6, "fontweight": "bold"},
        cbar_kws={"shrink": 0.78, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", loc="left", pad=18)
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)
    fig.tight_layout()
    return fig


# ── 8. AREA CHART ────────────────────────────────────────────────────────────
def plot_area_chart(df: pd.DataFrame, date_col: str, hue_col: str | None = None) -> plt.Figure:
    """Required Chart #8: Cumulative trend over time (total or stacked by top categories)."""
    if df.empty or date_col not in df.columns:
        return _empty_figure("Area Chart", "No date column detected in dataset.")

    dt_series = pd.to_datetime(df[date_col], errors="coerce")
    valid = df.loc[dt_series.notna()].copy()
    if valid.empty:
        return _empty_figure("Area Chart", "No valid dates match the current filters.")

    valid["_period"] = dt_series.loc[valid.index].dt.to_period("M").dt.to_timestamp()
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)

    if hue_col and hue_col in valid.columns and 1 < valid[hue_col].nunique() <= 5:
        piv = (
            valid.groupby(["_period", hue_col], observed=True)
            .size()
            .unstack(fill_value=0)
            .sort_index()
            .cumsum()
        )
        if len(piv) < 2:
            return _empty_figure("Area Chart", "Need at least 2 distinct months.")
        col_order = piv.iloc[-1].sort_values(ascending=False).index.tolist()
        piv = piv[col_order]
        ax.stackplot(
            piv.index,
            [piv[c].values for c in col_order],
            labels=col_order,
            colors=PALETTE[: len(col_order)],
            alpha=0.80,
            edgecolor=CARD_BG,
            linewidth=0.6,
        )
        final_total = int(piv.iloc[-1].sum())
        ax.legend(title=_pretty_label(hue_col), loc="upper left", frameon=True)
        _subtitle(ax, f"Cumulative reviewed records broken down by {_pretty_label(hue_col)} • Total: {final_total:,}")
    else:
        cum = valid.groupby("_period").size().sort_index().cumsum()
        if len(cum) < 2:
            return _empty_figure("Area Chart", "Need at least 2 distinct months.")
        ax.fill_between(cum.index, cum.values, color=ROYAL_BLUE, alpha=0.22)
        ax.plot(cum.index, cum.values, color=HARBOR_NAVY, linewidth=2.3, label="Cumulative Records")
        final_total = int(cum.iloc[-1])
        ax.annotate(
            f"{final_total:,}",
            xy=(cum.index[-1], final_total),
            xytext=(-44, 6),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color=HARBOR_NAVY,
        )
        ax.legend(loc="upper left")
        _subtitle(ax, f"Cumulative growth over {_pretty_label(date_col)} • Final total: {final_total:,}")

    ax.set_title(f"Cumulative Listings Over {_pretty_label(date_col)}", loc="left", pad=22)
    ax.set_xlabel(_pretty_label(date_col))
    ax.set_ylabel("Cumulative Listings")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── 9. COUNT PLOT ────────────────────────────────────────────────────────────
def plot_count_plot(df: pd.DataFrame, cat_col: str, top_n: int = 12) -> plt.Figure:
    """Required Chart #9: Seaborn frequency count plot with direct counts and shares."""
    if df.empty or cat_col not in df.columns:
        return _empty_figure("Count Plot")

    vc = df[cat_col].astype(str).value_counts().head(top_n)
    if vc.empty:
        return _empty_figure("Count Plot")

    order = vc.index.tolist()
    sub = df.loc[df[cat_col].astype(str).isin(order)].copy()
    sub[cat_col] = sub[cat_col].astype(str)

    fig, ax = plt.subplots(figsize=(7.6, max(4.2, 0.34 * len(order) + 1.4)), dpi=150)
    sns.countplot(
        data=sub,
        y=cat_col,
        order=order,
        color=PRIMARY_TEAL,
        alpha=0.9,
        edgecolor="none",
        ax=ax,
    )

    total = len(df)
    max_c = int(vc.max())
    ax.set_xlim(0, max_c * 1.24 if max_c > 0 else 1)
    for patch, val in zip(ax.patches, vc.values):
        pct = 100.0 * val / max(total, 1)
        ax.text(
            val + max_c * 0.015,
            patch.get_y() + patch.get_height() / 2,
            f"{int(val):,}  ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=SLATE_TEXT,
            fontweight="medium",
        )

    ax.set_title(f"Listing Frequency by {_pretty_label(cat_col)}", loc="left", pad=22)
    _subtitle(ax, f"Showing top {len(order)} values out of {df[cat_col].nunique():,} unique categories")
    ax.set_xlabel("Record Count")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig


# ── 10. VIOLIN PLOT ──────────────────────────────────────────────────────────
def plot_violin_plot(df: pd.DataFrame, cat_col: str, num_col: str, top_n: int = 6) -> plt.Figure:
    """Required Chart #10: Distribution and probability density across categories."""
    if df.empty or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure("Violin Plot")

    top_cats = df[cat_col].astype(str).value_counts().head(top_n).index.tolist()
    sub = df.loc[df[cat_col].astype(str).isin(top_cats)].copy()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna(subset=[num_col])
    if len(sub) < 5:
        return _empty_figure("Violin Plot", "Need at least 5 observations for density estimation.")

    # Filter out single-row categories so KDE succeeds cleanly
    valid_cats = sub[cat_col].value_counts()
    valid_cats = valid_cats[valid_cats >= 2].index.tolist()
    sub = sub.loc[sub[cat_col].isin(valid_cats)]
    if sub.empty:
        return _empty_figure("Violin Plot", "Each category needs at least 2 records.")

    order = sub.groupby(cat_col)[num_col].median().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    sns.violinplot(
        data=sub,
        x=cat_col,
        y=num_col,
        order=order,
        hue=cat_col,
        hue_order=order,
        palette=PALETTE[: len(order)],
        legend=False,
        inner="quartile",
        cut=0,
        linewidth=1.1,
        alpha=0.82,
        ax=ax,
    )
    ax.set_title(f"Density Distribution: {_pretty_label(num_col)} by {_pretty_label(cat_col)}", loc="left", pad=22)
    _subtitle(ax, "Width represents probability density • Inner dashed lines mark quartiles & median")
    ax.set_xlabel(_pretty_label(cat_col))
    ax.set_ylabel(_pretty_label(num_col))
    _format_axis(ax, "y", num_col)
    if len(order) > 4 or max(len(str(x)) for x in order) > 12:
        plt.setp(ax.get_xticklabels(), rotation=22, ha="right")
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── BONUS 1: BUBBLE CHART (Geographic or Aggregated Market) ─────────────────
def plot_bubble_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    size_col: str,
    hue_col: str | None = None,
    geo_mode: bool = False,
) -> plt.Figure:
    """Bonus Chart: 3-4 variable bubble chart (supports geographic lat/lon view)."""
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure("Bubble Chart")

    plot_df = df.copy()
    plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
    plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    if size_col in plot_df.columns:
        plot_df[size_col] = pd.to_numeric(plot_df[size_col], errors="coerce").fillna(1)
    plot_df = plot_df.dropna(subset=[x_col, y_col])
    if len(plot_df) < 3:
        return _empty_figure("Bubble Chart")

    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)

    if geo_mode:
        sample = plot_df.sample(min(len(plot_df), 3000), random_state=42)
        vmax = float(sample[size_col].quantile(0.95)) if size_col in sample.columns else 1.0
        vmin = float(sample[size_col].min()) if size_col in sample.columns else 0.0
        sc = ax.scatter(
            sample[x_col],
            sample[y_col],
            c=sample[size_col] if size_col in sample.columns else PRIMARY_TEAL,
            s=np.clip(sample[size_col] / max(vmax, 1) * 110, 12, 135) if size_col in sample.columns else 26,
            cmap="viridis",
            vmin=vmin,
            vmax=max(vmax, vmin + 1),
            alpha=0.58,
            edgecolor=CARD_BG,
            linewidth=0.25,
        )
        cbar = fig.colorbar(sc, ax=ax, shrink=0.80, pad=0.02)
        cbar.set_label(_pretty_label(size_col))
        ax.set_title(f"Geographic Bubble Map ({_pretty_label(size_col)})", loc="left", pad=22)
        _subtitle(ax, f"Position = spatial coordinates • Size & color = {_pretty_label(size_col)} (capped at 95th pct)")
    else:
        # Aggregated bubble chart by hue_col / neighbourhood_group for crystal clarity
        if hue_col and hue_col in plot_df.columns and plot_df[hue_col].nunique() <= 25:
            agg_df = (
                plot_df.groupby(hue_col, observed=True)
                .agg(
                    x_val=(x_col, "median"),
                    y_val=(y_col, "mean"),
                    size_val=(size_col, "count") if size_col == x_col or size_col == y_col else (size_col, "mean"),
                    count=(x_col, "size"),
                )
                .reset_index()
            )
            sizes = np.interp(
                agg_df["count"],
                (agg_df["count"].min(), max(agg_df["count"].max(), agg_df["count"].min() + 1)),
                (90, 950),
            )
            ax.scatter(
                agg_df["x_val"],
                agg_df["y_val"],
                s=sizes,
                c=PALETTE[:1] * len(agg_df),
                alpha=0.72,
                edgecolor=HARBOR_NAVY,
                linewidth=1.1,
            )
            for _, row in agg_df.sort_values("count", ascending=False).head(12).iterrows():
                ax.annotate(
                    str(row[hue_col])[:16],
                    (row["x_val"], row["y_val"]),
                    fontsize=7.8,
                    fontweight="bold",
                    color=SLATE_TEXT,
                    ha="center",
                    va="center",
                )
            ax.set_title(f"Segment Bubble View: {_pretty_label(hue_col)}", loc="left", pad=22)
            _subtitle(ax, f"Bubble size = listing volume • X = median {_pretty_label(x_col)} • Y = avg {_pretty_label(y_col)}")
        else:
            sample = plot_df.sample(min(len(plot_df), 1200), random_state=42)
            norm_s = sample[size_col].clip(lower=0)
            s_scaled = np.interp(norm_s, (norm_s.min(), max(norm_s.max(), norm_s.min() + 1)), (18, 280))
            ax.scatter(sample[x_col], sample[y_col], s=s_scaled, color=PRIMARY_TEAL, alpha=0.52, edgecolor=CARD_BG)
            ax.set_title(f"Bubble Plot: {_pretty_label(x_col)} vs. {_pretty_label(y_col)}", loc="left", pad=22)
            _subtitle(ax, f"Bubble size represents {_pretty_label(size_col)}")

    ax.set_xlabel(_pretty_label(x_col))
    ax.set_ylabel(_pretty_label(y_col))
    if not geo_mode:
        _format_axis(ax, "x", x_col)
        _format_axis(ax, "y", y_col)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ── BONUS 2: FUNNEL CHART ────────────────────────────────────────────────────
def plot_funnel_chart(df: pd.DataFrame) -> plt.Figure:
    """Bonus Chart: Listing qualification / market readiness funnel."""
    if df.empty:
        return _empty_figure("Funnel Chart")

    stages: list[tuple[str, int]] = [("Total Filtered Listings", len(df))]

    if "price_was_missing" in df.columns:
        s1 = int((~df["price_was_missing"]).sum())
        stages.append(("With Reported Price", s1))
        base = ~df["price_was_missing"]
    else:
        base = pd.Series(True, index=df.index)

    if "license_status" in df.columns:
        m2 = base & df["license_status"].isin(["Licensed", "Exempt"])
        stages.append(("Licensed or Exempt", int(m2.sum())))
        base = m2

    if "number_of_reviews" in df.columns:
        m3 = base & (pd.to_numeric(df["number_of_reviews"], errors="coerce").fillna(0) > 0)
        stages.append(("Has Guest Reviews", int(m3.sum())))
        base = m3

    if "review_activity" in df.columns:
        m4 = base & (df["review_activity"] == "Active (Last 12m)")
        stages.append(("Active in Last 12m", int(m4.sum())))
        base = m4
    elif "availability_365" in df.columns:
        m4 = base & (pd.to_numeric(df["availability_365"], errors="coerce").fillna(0) > 0)
        stages.append(("Available (>0 days)", int(m4.sum())))

    if len(stages) < 2:
        # Generic quantile funnel fallback
        num_c = df.select_dtypes(include="number").columns
        if len(num_c) > 0:
            col = num_c[0]
            stages.append((f"{col} ≥ P25", int((df[col] >= df[col].quantile(0.25)).sum())))
            stages.append((f"{col} ≥ Median", int((df[col] >= df[col].median()).sum())))
            stages.append((f"{col} ≥ P75", int((df[col] >= df[col].quantile(0.75)).sum())))

    labels = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    top_val = max(vals[0], 1)

    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=150)
    funnel_colors = [HARBOR_NAVY, "#164E63", PRIMARY_TEAL, LIGHT_TEAL, WARM_AMBER][: len(stages)]
    y_pos = list(range(len(stages)))[::-1]

    for i, (y, lbl, v, col) in enumerate(zip(y_pos, labels, vals, funnel_colors)):
        left = -v / 2.0
        ax.barh(y, v, left=left, height=0.62, color=col, edgecolor=CARD_BG, linewidth=1.8, alpha=0.92)
        pct_top = 100.0 * v / top_val
        text_color = "#FFFFFF" if v / top_val > 0.34 else SLATE_TEXT
        x_txt = 0.0 if v / top_val > 0.34 else v / 2.0 + top_val * 0.025
        ha = "center" if v / top_val > 0.34 else "left"
        ax.text(
            x_txt,
            y,
            f"{v:,}  ({pct_top:.1f}%)",
            ha=ha,
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=text_color,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, fontweight="medium", color=SLATE_TEXT)
    ax.set_xticks([])
    ax.set_xlim(-top_val * 0.56, top_val * 0.58)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(False)
    ax.set_title("Listing Quality & Readiness Funnel", loc="left", pad=22)
    _subtitle(ax, "Share of filtered listings passing each successive data & activity milestone")
    fig.tight_layout()
    return fig


# ── BONUS 3: PAIR PLOT ───────────────────────────────────────────────────────
def plot_pair_plot(df: pd.DataFrame, numeric_cols: list[str], hue_col: str | None = None) -> plt.Figure:
    """Bonus Chart: Seaborn Pair Plot over up to 4 numeric features (sampled for speed)."""
    cols = [c for c in numeric_cols if c in df.columns and df[c].nunique(dropna=True) > 2][:4]
    if df.empty or len(cols) < 2:
        return _empty_figure("Pair Plot", "Select at least 2 varying numeric features.")

    use_cols = cols + ([hue_col] if hue_col and hue_col in df.columns and df[hue_col].nunique() <= 5 else [])
    sub = df[use_cols].dropna().copy()
    if len(sub) < 6:
        return _empty_figure("Pair Plot", "Not enough complete records for a pair plot.")

    sample = sub.sample(min(len(sub), 450), random_state=42)
    use_hue = hue_col if (hue_col in sample.columns and sample[hue_col].nunique() <= 5) else None

    g = sns.pairplot(
        sample,
        vars=cols,
        hue=use_hue,
        palette=PALETTE[: int(sample[use_hue].nunique())] if use_hue else None,
        diag_kind="kde",
        corner=True,
        plot_kws={"alpha": 0.55, "s": 22, "edgecolor": "none"},
        diag_kws={"fill": True, "alpha": 0.35},
        height=2.05,
    )
    g.figure.suptitle(
        f"Pairwise Feature Relationships (n = {len(sample):,} sampled)",
        y=1.02,
        fontsize=12.5,
        fontweight="bold",
        color=SLATE_TEXT,
    )
    return g.figure


# ── DATA QUALITY: MISSINGNESS BEFORE vs. AFTER ───────────────────────────────
def plot_missingness_chart(missing_table: pd.DataFrame) -> plt.Figure:
    """Horizontal grouped bar chart comparing missing values Before vs. After cleaning."""
    affected = missing_table.loc[(missing_table["Missing Before"] > 0) | (missing_table["Missing After"] > 0)].copy()
    if affected.empty:
        return _empty_figure("Missing Values Audit", "Zero missing values detected in original dataset.")

    affected = affected.sort_values("Missing Before", ascending=True)
    y = np.arange(len(affected))
    height = 0.36

    fig, ax = plt.subplots(figsize=(7.6, max(3.6, 0.52 * len(affected) + 1.4)), dpi=150)
    b1 = ax.barh(y + height / 2, affected["Missing Before"], height=height, color=CORAL_ACCENT, alpha=0.88, label="Before Cleaning")
    b2 = ax.barh(y - height / 2, affected["Missing After"], height=height, color=PRIMARY_TEAL, alpha=0.92, label="After Cleaning")

    max_v = int(affected["Missing Before"].max())
    ax.set_xlim(0, max_v * 1.24 if max_v > 0 else 1)
    for bar in b1:
        w = bar.get_width()
        if w > 0:
            ax.text(w + max_v * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=8.4, color=CORAL_ACCENT, fontweight="bold")
    for bar in b2:
        w = bar.get_width()
        ax.text(w + max_v * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=8.4, color=PRIMARY_TEAL, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(affected["Column"].astype(str), fontsize=9.8)
    ax.set_xlabel("Number of Missing Cells")
    ax.set_title("Missing Values Audit: Before vs. After Pandas Cleaning", loc="left", pad=22)
    _subtitle(ax, "Note: `last_review` nulls intentionally remain NaT for unreviewed listings")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return fig
