"""
Data loading, Pandas cleaning/preprocessing, schema detection, and linked filtering
for the Data Visualization Dashboard Project.

Built to work out-of-the-box with Inside Airbnb `listings.csv` while gracefully
adapting to any other CSV dataset dropped into the `data/` folder (even with extra
or renamed columns).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass
class SchemaInfo:
    """Dynamically detected column roles so the app adapts to any CSV."""

    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    date_cols: list[str] = field(default_factory=list)
    text_cols: list[str] = field(default_factory=list)
    id_cols: list[str] = field(default_factory=list)

    # Preferred default roles (falls back automatically for arbitrary datasets)
    default_date: str | None = None
    default_category: str | None = None
    default_multiselect: str | None = None
    default_numeric: str | None = None
    default_secondary_numeric: str | None = None
    default_hue: str | None = None
    default_lat: str | None = None
    default_lon: str | None = None
    is_airbnb_schema: bool = False


def list_csv_files(data_dir: Path = DATA_DIR) -> list[Path]:
    """Return sorted CSV files available in the data directory."""
    if not data_dir.exists():
        return []
    return sorted(p for p in data_dir.glob("*.csv") if p.is_file())


def load_raw_data(source: str | Path | Any) -> pd.DataFrame:
    """Load raw CSV data without mutating it (handles UTF-8 and latin-1 fallbacks)."""
    if isinstance(source, (str, Path)):
        try:
            return pd.read_csv(source, low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(source, encoding="latin-1", low_memory=False)
    try:
        source.seek(0)
        return pd.read_csv(source, low_memory=False)
    except UnicodeDecodeError:
        source.seek(0)
        return pd.read_csv(source, encoding="latin-1", low_memory=False)


def _detect_id_columns(df: pd.DataFrame) -> list[str]:
    """Identify ID-like columns that shouldn't be treated as continuous analytics metrics."""
    id_cols: list[str] = []
    for col in df.columns:
        low = col.lower()
        if (
            low == "id"
            or low.endswith("_id")
            or low.startswith("id_")
            or low in {"index", "unnamed: 0"}
        ):
            id_cols.append(col)
    return id_cols


def _try_parse_date_series(series: pd.Series) -> pd.Series | None:
    """Safely parse string/object columns that genuinely look like dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return None
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return None
    sample = non_null.sample(min(len(non_null), 200), random_state=42)
    # Require a date separator so plain numeric strings aren't coerced into timestamps
    looks_dated = sample.str.contains(r"[-/]", regex=True).mean() > 0.8
    if not looks_dated:
        return None
    parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
    if parsed_sample.notna().mean() > 0.8:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    return None


def _compute_iqr_flags(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Return boolean Series flagging values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    valid = series.dropna()
    if len(valid) < 8:
        return pd.Series(False, index=series.index)
    q1 = valid.quantile(0.25)
    q3 = valid.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=series.index)
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def clean_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean raw tabular data using Pandas and return (cleaned_df, audit_report).

    Applies domain-aware cleaning for Inside Airbnb `listings.csv` when those
    columns exist, plus general-purpose cleaning (whitespace trimming, date
    parsing, deduplication audit, median/mode imputation, IQR outlier flagging)
    for any arbitrary CSV.
    """
    df = raw_df.copy()
    raw_rows, raw_cols = df.shape

    # Track missingness before cleaning
    missing_before = df.isna().sum()
    missing_before_total = int(missing_before.sum())
    exact_dups_removed = int(df.duplicated().sum())
    if exact_dups_removed > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    actions: list[dict[str, str]] = []
    if exact_dups_removed > 0:
        actions.append(
            {
                "Step": "Exact Duplicates",
                "Column": "All columns",
                "Action": f"Removed {exact_dups_removed:,} exact duplicate row(s).",
            }
        )
    else:
        actions.append(
            {
                "Step": "Exact Duplicates",
                "Column": "All columns",
                "Action": "Checked all rows — 0 exact duplicates found.",
            }
        )

    # Trim whitespace & collapse embedded newlines in string/object columns
    whitespace_fixed = 0
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            original = df[col].copy()
            non_null_mask = df[col].notna()
            cleaned_vals = (
                df.loc[non_null_mask, col]
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )
            cleaned_vals = cleaned_vals.replace({"": np.nan, "nan": np.nan, "None": np.nan})
            changed = (
                original.loc[non_null_mask].astype(str)
                != cleaned_vals.fillna("").astype(str)
            ).sum()
            whitespace_fixed += int(changed)
            df.loc[non_null_mask, col] = cleaned_vals

    if whitespace_fixed > 0:
        actions.append(
            {
                "Step": "Text Normalization",
                "Column": "Text columns",
                "Action": f"Trimmed whitespace / collapsed newlines across {whitespace_fixed:,} cell(s).",
            }
        )

    # Detect and parse date columns generically (and explicitly for last_review)
    date_cols_parsed: list[str] = []
    for col in df.columns:
        if col.lower() in {"last_review", "date", "order_date", "created_at", "timestamp"} or any(
            tok in col.lower() for tok in ("date", "review", "time")
        ):
            if "reviews_per" in col.lower() or "number_of_reviews" in col.lower():
                continue
            parsed = _try_parse_date_series(df[col])
            if parsed is not None:
                df[col] = parsed
                date_cols_parsed.append(col)

    if date_cols_parsed:
        actions.append(
            {
                "Step": "Date Parsing",
                "Column": ", ".join(date_cols_parsed),
                "Action": "Converted text dates to proper datetime64; preserved unreviewed nulls as NaT.",
            }
        )

    # Domain-specific Inside Airbnb cleaning (safely guarded per column)
    potential_composite_dups = 0
    if {"name", "host_id"}.issubset(df.columns):
        potential_composite_dups = int(df.duplicated(subset=["name", "host_id"]).sum())
        if potential_composite_dups > 0:
            actions.append(
                {
                    "Step": "Composite Duplicate Audit",
                    "Column": "name + host_id",
                    "Action": (
                        f"Flagged {potential_composite_dups:,} listings sharing identical title & host "
                        "(retained as potential multi-unit properties; inspectable in table)."
                    ),
                }
            )
            df["is_duplicate_name_host"] = df.duplicated(
                subset=["name", "host_id"], keep=False
            )

    # Currency-safe numeric conversion for `price`
    if "price" in df.columns:
        if pd.api.types.is_object_dtype(df["price"]) or pd.api.types.is_string_dtype(df["price"]):
            df["price"] = (
                df["price"]
                .astype(str)
                .str.replace(r"[$,\s]", "", regex=True)
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
            )
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df.loc[df["price"] <= 0, "price"] = np.nan
        missing_price = int(df["price"].isna().sum())
        df["price_was_missing"] = df["price"].isna()

        if missing_price > 0:
            group_cols = [c for c in ("neighbourhood_group", "room_type") if c in df.columns]
            if group_cols:
                group_medians = df.groupby(group_cols)["price"].transform("median")
                df["price"] = df["price"].fillna(group_medians)
            if "room_type" in df.columns:
                rt_medians = df.groupby("room_type")["price"].transform("median")
                df["price"] = df["price"].fillna(rt_medians)
            global_med = float(df["price"].median()) if df["price"].notna().any() else 0.0
            df["price"] = df["price"].fillna(global_med)
            actions.append(
                {
                    "Step": "Price Imputation",
                    "Column": "price",
                    "Action": (
                        f"Imputed {missing_price:,} missing/invalid values using "
                        "group median by (neighbourhood_group, room_type); flagged via price_was_missing."
                    ),
                }
            )

        df["price"] = df["price"].round(2)
        df["is_price_outlier"] = _compute_iqr_flags(df["price"])
        n_out = int(df["is_price_outlier"].sum())
        actions.append(
            {
                "Step": "Outlier Flagging",
                "Column": "price",
                "Action": (
                    f"Flagged {n_out:,} IQR outliers (min ${df['price'].min():,.0f}, "
                    f"max ${df['price'].max():,.0f}). Retained with filter control."
                ),
            }
        )

    if "minimum_nights" in df.columns:
        df["minimum_nights"] = pd.to_numeric(df["minimum_nights"], errors="coerce")
        missing_nights = int(df["minimum_nights"].isna().sum())
        if missing_nights > 0:
            if "room_type" in df.columns:
                df["minimum_nights"] = df["minimum_nights"].fillna(
                    df.groupby("room_type")["minimum_nights"].transform("median")
                )
            med_n = float(df["minimum_nights"].median()) if df["minimum_nights"].notna().any() else 1.0
            df["minimum_nights"] = df["minimum_nights"].fillna(med_n)
            actions.append(
                {
                    "Step": "Median Imputation",
                    "Column": "minimum_nights",
                    "Action": f"Imputed {missing_nights:,} missing values using room-type median.",
                }
            )
        df["is_nights_outlier"] = _compute_iqr_flags(df["minimum_nights"])

    if "reviews_per_month" in df.columns:
        df["reviews_per_month"] = pd.to_numeric(df["reviews_per_month"], errors="coerce")
        missing_rpm = int(df["reviews_per_month"].isna().sum())
        if missing_rpm > 0:
            df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)
            actions.append(
                {
                    "Step": "Zero Imputation",
                    "Column": "reviews_per_month",
                    "Action": (
                        f"Filled {missing_rpm:,} missing values with 0.0 "
                        "(corresponding to listings with zero reviews)."
                    ),
                }
            )

    if "license" in df.columns:
        missing_lic = int(df["license"].isna().sum())
        lic_clean = df["license"].astype("string").str.strip()
        upper_lic = lic_clean.str.upper()
        # Standardize casing so str-opli-... merges with STR-OPLI-...
        df["license"] = np.where(
            df["license"].isna(),
            "Unlicensed / Missing",
            np.where(upper_lic == "EXEMPT", "Exempt", upper_lic),
        )
        df["license_status"] = np.where(
            df["license"] == "Unlicensed / Missing",
            "Unlicensed / Missing",
            np.where(df["license"] == "Exempt", "Exempt", "Licensed"),
        )
        actions.append(
            {
                "Step": "Category Standardization",
                "Column": "license → license_status",
                "Action": (
                    f"Unified mixed-case IDs (e.g., str-opli → STR-OPLI), filled {missing_lic:,} "
                    "nulls as 'Unlicensed / Missing', and derived clean `license_status`."
                ),
            }
        )

    if "name" in df.columns:
        df["name"] = df["name"].fillna("Untitled Listing").astype(str)
    if "host_name" in df.columns:
        df["host_name"] = df["host_name"].fillna("Unknown Host").astype(str)

    # Feature engineering (only adds clean, interpretable columns)
    engineered_cols: list[str] = []
    if "price" in df.columns:
        df["price_tier"] = pd.cut(
            df["price"],
            bins=[0, 150, 250, 400, float("inf")],
            labels=["Budget (≤$150)", "Mid-Range ($151–$250)", "Upscale ($251–$400)", "Luxury (>$400)"],
            include_lowest=True,
        ).astype(str)
        engineered_cols.append("price_tier")

    if "calculated_host_listings_count" in df.columns:
        hc = pd.to_numeric(df["calculated_host_listings_count"], errors="coerce").fillna(1)
        df["host_type"] = np.select(
            [hc <= 1, hc <= 4, hc > 4],
            ["Solo Host (1)", "Small Portfolio (2–4)", "Multi-Listing (5+)"],
            default="Solo Host (1)",
        )
        engineered_cols.append("host_type")

    if "last_review" in df.columns and pd.api.types.is_datetime64_any_dtype(df["last_review"]):
        df["review_year"] = df["last_review"].dt.year
        max_date = df["last_review"].max()
        if pd.notna(max_date):
            cutoff_12m = max_date - pd.Timedelta(days=365)
            df["review_activity"] = np.select(
                [df["last_review"].isna(), df["last_review"] >= cutoff_12m],
                ["No Reviews", "Active (Last 12m)"],
                default="Inactive (>12m)",
            )
            engineered_cols.extend(["review_year", "review_activity"])

    if "availability_365" in df.columns:
        avail = pd.to_numeric(df["availability_365"], errors="coerce").fillna(0)
        df["availability_band"] = pd.cut(
            avail,
            bins=[-1, 0, 90, 240, 366],
            labels=["Unavailable (0d)", "Low (1–90d)", "Moderate (91–240d)", "High (241–365d)"],
        ).astype(str)
        engineered_cols.append("availability_band")

    if engineered_cols:
        actions.append(
            {
                "Step": "Feature Engineering",
                "Column": ", ".join(engineered_cols),
                "Action": f"Created {len(engineered_cols)} analytical segments for richer filtering and plotting.",
            }
        )

    # Generic fallback imputation for any other dropped-in CSV columns
    generic_imputed = 0
    raw_col_set = set(raw_df.columns)
    for col in df.columns:
        if col not in raw_col_set:
            continue
        if col in {"price", "minimum_nights", "reviews_per_month", "last_review", "license", "name", "host_name"}:
            continue
        if df[col].isna().sum() > 0:
            n_miss = int(df[col].isna().sum())
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
                generic_imputed += n_miss
            elif not pd.api.types.is_datetime64_any_dtype(df[col]):
                mode_vals = df[col].mode()
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                df[col] = df[col].fillna(fill_val)
                generic_imputed += n_miss

    if generic_imputed > 0:
        actions.append(
            {
                "Step": "Generic Imputation",
                "Column": "Additional columns",
                "Action": f"Filled {generic_imputed:,} remaining null cell(s) using median/mode.",
            }
        )

    # Compute after-cleaning missingness on original columns only for fair apples-to-apples audit
    orig_cols_present = [c for c in raw_df.columns if c in df.columns]
    missing_after_orig = df[orig_cols_present].isna().sum()
    missing_after_total = int(missing_after_orig.sum())

    missing_table = pd.DataFrame(
        {
            "Column": orig_cols_present,
            "Missing Before": [int(missing_before[c]) for c in orig_cols_present],
            "Missing % Before": [
                round(100.0 * float(missing_before[c]) / max(raw_rows, 1), 2)
                for c in orig_cols_present
            ],
            "Missing After": [int(missing_after_orig[c]) for c in orig_cols_present],
            "Dtype After": [str(df[c].dtype) for c in orig_cols_present],
        }
    )

    audit: dict[str, Any] = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "clean_rows": len(df),
        "clean_cols": df.shape[1],
        "missing_before_total": missing_before_total,
        "missing_after_total": missing_after_total,
        "missing_fixed_total": missing_before_total - missing_after_total,
        "exact_dups_removed": exact_dups_removed,
        "potential_composite_dups": potential_composite_dups,
        "whitespace_fixed": whitespace_fixed,
        "price_outliers": int(df["is_price_outlier"].sum()) if "is_price_outlier" in df.columns else 0,
        "nights_outliers": int(df["is_nights_outlier"].sum()) if "is_nights_outlier" in df.columns else 0,
        "date_cols_parsed": date_cols_parsed,
        "engineered_cols": engineered_cols,
        "actions": actions,
        "missing_table": missing_table,
    }
    return df, audit


def detect_schema(df: pd.DataFrame) -> SchemaInfo:
    """Inspect a cleaned DataFrame and infer roles for dynamic filtering and charting."""
    id_cols = _detect_id_columns(df)
    bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    text_cols: list[str] = []

    skip_helper = {"review_year"}
    for col in df.columns:
        if col in id_cols or col in bool_cols or col in date_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if col not in skip_helper:
                numeric_cols.append(col)
        else:
            nunique = int(df[col].nunique(dropna=True))
            if 1 < nunique <= 100:
                categorical_cols.append(col)
            text_cols.append(col)

    is_airbnb = {"room_type", "price", "neighbourhood_group"}.issubset(df.columns)

    default_date = "last_review" if "last_review" in date_cols else (date_cols[0] if date_cols else None)
    default_category = (
        "room_type" if "room_type" in categorical_cols else (categorical_cols[0] if categorical_cols else None)
    )
    default_multiselect = (
        "neighbourhood_group"
        if "neighbourhood_group" in categorical_cols
        else (
            categorical_cols[1]
            if len(categorical_cols) > 1
            else default_category
        )
    )
    default_numeric = "price" if "price" in numeric_cols else (numeric_cols[0] if numeric_cols else None)
    default_secondary_numeric = (
        "reviews_per_month"
        if "reviews_per_month" in numeric_cols
        else (
            next((c for c in numeric_cols if c != default_numeric), default_numeric)
        )
    )
    default_lat = next((c for c in numeric_cols if c.lower() in {"latitude", "lat"}), None)
    default_lon = next((c for c in numeric_cols if c.lower() in {"longitude", "lon", "lng"}), None)

    return SchemaInfo(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        date_cols=date_cols,
        text_cols=text_cols,
        id_cols=id_cols,
        default_date=default_date,
        default_category=default_category,
        default_multiselect=default_multiselect,
        default_numeric=default_numeric,
        default_secondary_numeric=default_secondary_numeric,
        default_hue=default_category,
        default_lat=default_lat,
        default_lon=default_lon,
        is_airbnb_schema=is_airbnb,
    )


def apply_filters(
    df: pd.DataFrame,
    *,
    date_col: str | None = None,
    date_range: tuple[pd.Timestamp | Any, pd.Timestamp | Any] | None = None,
    include_missing_dates: bool = True,
    category_col: str | None = None,
    selected_category: str = "All",
    multiselect_col: str | None = None,
    selected_multi: list[str] | None = None,
    numeric_col: str | None = None,
    numeric_range: tuple[float, float] | None = None,
    secondary_numeric_col: str | None = None,
    secondary_numeric_range: tuple[float, float] | None = None,
    search_query: str = "",
    search_cols: list[str] | None = None,
    exclude_price_outliers: bool = False,
) -> pd.DataFrame:
    """
    Apply all dashboard filters simultaneously and return the synchronized filtered DataFrame.
    """
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    # 1. Date / Time Range Filter
    if date_col and date_col in df.columns and date_range and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        series_dt = df[date_col]
        in_range = series_dt.between(start_dt, end_dt)
        if include_missing_dates:
            mask &= in_range | series_dt.isna()
        else:
            mask &= in_range

    # 2. Category Dropdown Filter (single category or All)
    if category_col and category_col in df.columns and selected_category and selected_category != "All":
        mask &= df[category_col].astype(str) == str(selected_category)

    # 3. Multi-Select Filter
    if multiselect_col and multiselect_col in df.columns and selected_multi is not None:
        if len(selected_multi) == 0:
            mask &= False
        else:
            mask &= df[multiselect_col].astype(str).isin([str(v) for v in selected_multi])

    # 4. Primary Numerical Range Slider
    if numeric_col and numeric_col in df.columns and numeric_range is not None:
        lo, hi = numeric_range
        mask &= df[numeric_col].between(lo, hi)

    # Optional secondary numerical range slider (e.g., minimum_nights or availability)
    if (
        secondary_numeric_col
        and secondary_numeric_col in df.columns
        and secondary_numeric_range is not None
    ):
        lo2, hi2 = secondary_numeric_range
        mask &= df[secondary_numeric_col].between(lo2, hi2)

    # 5. Optional outlier toggle (especially helpful for skewed Airbnb prices)
    if exclude_price_outliers and "is_price_outlier" in df.columns:
        mask &= ~df["is_price_outlier"]

    # 6. Search / Text Filter (case-insensitive substring match across text columns)
    query = search_query.strip()
    if query:
        target_cols = [c for c in (search_cols or df.columns.tolist()) if c in df.columns]
        if target_cols:
            text_mask = pd.Series(False, index=df.index)
            q_lower = query.lower()
            for col in target_cols:
                text_mask |= df[col].astype(str).str.lower().str.contains(q_lower, regex=False, na=False)
            mask &= text_mask

    return df.loc[mask].copy()


def compute_kpis(filtered_df: pd.DataFrame, total_df: pd.DataFrame, schema: SchemaInfo) -> dict[str, Any]:
    """Compute top-level KPI metrics dynamically from the filtered dataset."""
    total_count = len(total_df)
    count = len(filtered_df)
    pct_of_total = (100.0 * count / total_count) if total_count > 0 else 0.0

    num_col = schema.default_numeric
    has_num = num_col is not None and num_col in filtered_df.columns and count > 0

    avg_val = float(filtered_df[num_col].mean()) if has_num else 0.0
    med_val = float(filtered_df[num_col].median()) if has_num else 0.0
    max_val = float(filtered_df[num_col].max()) if has_num else 0.0
    min_val = float(filtered_df[num_col].min()) if has_num else 0.0

    max_ctx = ""
    min_ctx = ""
    if has_num:
        max_row = filtered_df.loc[filtered_df[num_col].idxmax()]
        min_row = filtered_df.loc[filtered_df[num_col].idxmin()]
        ctx_col = "neighbourhood" if "neighbourhood" in filtered_df.columns else schema.default_category
        if ctx_col and ctx_col in filtered_df.columns:
            max_ctx = str(max_row[ctx_col])[:26]
            min_ctx = str(min_row[ctx_col])[:26]

    extra_label = "Avg Availability"
    extra_value = "—"
    extra_sub = ""
    if count > 0:
        if "availability_365" in filtered_df.columns:
            avg_avail = float(filtered_df["availability_365"].mean())
            extra_value = f"{avg_avail:.0f} days"
            if "number_of_reviews" in filtered_df.columns:
                extra_sub = f"Avg {filtered_df['number_of_reviews'].mean():.1f} reviews/listing"
        elif schema.default_secondary_numeric and schema.default_secondary_numeric in filtered_df.columns:
            sc = schema.default_secondary_numeric
            extra_label = f"Avg {sc.replace('_', ' ').title()}"
            extra_value = f"{filtered_df[sc].mean():,.2f}"

    return {
        "count": count,
        "total_count": total_count,
        "pct_of_total": pct_of_total,
        "metric_col": num_col or "value",
        "avg_val": avg_val,
        "med_val": med_val,
        "max_val": max_val,
        "min_val": min_val,
        "max_ctx": max_ctx,
        "min_ctx": min_ctx,
        "extra_label": extra_label,
        "extra_value": extra_value,
        "extra_sub": extra_sub,
    }


def generate_insights(df: pd.DataFrame, schema: SchemaInfo) -> list[dict[str, str]]:
    """Produce concise, data-driven executive insights tailored to the current filtered slice."""
    if df.empty:
        return [
            {
                "title": "No Matching Records",
                "body": "Your current filters exclude every record. Click **Reset All Filters** in the sidebar to restore the view.",
                "tone": "warning",
            }
        ]

    insights: list[dict[str, str]] = []
    num_col = schema.default_numeric

    if schema.is_airbnb_schema:
        # 1. Dominant room type
        rt_counts = df["room_type"].value_counts()
        top_rt = rt_counts.index[0]
        top_rt_pct = 100.0 * rt_counts.iloc[0] / len(df)
        insights.append(
            {
                "title": "Market Composition",
                "body": f"**{top_rt}** dominates the selection at **{top_rt_pct:.1f}%** ({rt_counts.iloc[0]:,} listings), setting the baseline for nightly rates and availability.",
                "tone": "teal",
            }
        )

        # 2. Top-priced neighbourhood group
        ng_med = df.groupby("neighbourhood_group")["price"].agg(["median", "count"])
        ng_med = ng_med[ng_med["count"] >= max(5, int(len(df) * 0.01))]
        if not ng_med.empty:
            priciest_ng = ng_med["median"].idxmax()
            priciest_val = ng_med.loc[priciest_ng, "median"]
            cheapest_ng = ng_med["median"].idxmin()
            cheapest_val = ng_med.loc[cheapest_ng, "median"]
            insights.append(
                {
                    "title": "Geographic Price Spread",
                    "body": f"**{priciest_ng}** leads median pricing at **${priciest_val:,.0f}/night**, while **{cheapest_ng}** is the most affordable at **${cheapest_val:,.0f}/night** ({priciest_val / max(cheapest_val, 1):.1f}× spread).",
                    "tone": "navy",
                }
            )

        # 3. License compliance
        if "license_status" in df.columns:
            lic_pct = 100.0 * (df["license_status"] == "Licensed").mean()
            exempt_pct = 100.0 * (df["license_status"] == "Exempt").mean()
            insights.append(
                {
                    "title": "Regulatory Compliance",
                    "body": f"**{lic_pct:.1f}%** of filtered listings carry an active license and **{exempt_pct:.1f}%** are exempt; the remaining **{max(0.0, 100 - lic_pct - exempt_pct):.1f}%** lack a listed permit ID.",
                    "tone": "amber",
                }
            )

        # 4. Skewness / median vs mean
        mean_p = df["price"].mean()
        med_p = df["price"].median()
        if med_p > 0:
            skew_note = (
                "right-skewed by luxury stays"
                if mean_p > med_p * 1.1
                else "relatively balanced"
            )
            insights.append(
                {
                    "title": "Pricing Distribution",
                    "body": f"Mean price (**${mean_p:,.0f}**) vs. median (**${med_p:,.0f}**) shows the market is **{skew_note}**. Toggle **Exclude IQR Outliers** to inspect core rates.",
                    "tone": "blue",
                }
            )
    else:
        if schema.default_category and schema.default_category in df.columns:
            vc = df[schema.default_category].value_counts()
            insights.append(
                {
                    "title": "Top Segment",
                    "body": f"**{vc.index[0]}** represents **{100.0 * vc.iloc[0] / len(df):.1f}%** of filtered records ({vc.iloc[0]:,} rows).",
                    "tone": "teal",
                }
            )
        if num_col and num_col in df.columns:
            insights.append(
                {
                    "title": "Metric Spread",
                    "body": f"**{num_col}** averages **{df[num_col].mean():,.2f}** (median **{df[num_col].median():,.2f}**, range **{df[num_col].min():,.2f} – {df[num_col].max():,.2f}**).",
                    "tone": "navy",
                }
            )

    return insights
