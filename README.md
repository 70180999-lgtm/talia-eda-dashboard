# UrbanStay Analytics — Seattle Short-Term Rental Dashboard

An interactive, end-to-end **Exploratory Data Analysis (EDA) & Data Visualization Dashboard** built with **Python, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit**.

**Author:** Talia Abbas  
Designed as a portfolio-ready analytics web application for the **Data Visualization Dashboard Project** (Course: *Exploratory Data Analysis*, Instructor: *Ali Hassan Sherazi*, Submission Date: *31 December 2026*).

---

## Dataset Source & License

| Field | Details |
|---|---|
| **Dataset** | Seattle Airbnb Listings (`data/listings.csv`, original downloaded filename preserved) |
| **Snapshot Date** | 20 September 2026 |
| **Size** | **7,657 rows × 19 columns** (1.5 MB CSV) |
| **Date Range** | `2013-12-11` → `2026-09-21` (`last_review`) |
| **Source Portal** | [Inside Airbnb — Get the Data](https://insideairbnb.com/get-the-data/) |
| **Direct CSV URL** | `https://data.insideairbnb.com/united-states/wa/seattle/2026-09-20/visualisations/listings.csv` |
| **License** | **Creative Commons Attribution 4.0 International (CC BY 4.0)** — free to use, share, and adapt with attribution to Inside Airbnb |

> **Schema-Adaptive Design:** Drop any other CSV file (even with extra or renamed columns) into the `data/` folder or upload it using the sidebar **Dataset Source** panel. `filters.py` automatically detects numeric, categorical, date, and text columns without rewriting the app.

---

## Key Features

### All 10 Required Charts (+ 3 Bonus Charts) — Matplotlib & Seaborn
| # | Chart Type | What It Shows |
|---|---|---|
| 1 | **Pie Chart** (Donut) | Proportional distribution of listings by `room_type` (or any selected category) |
| 2 | **Histogram** | Frequency distribution of `price` (or any metric) with KDE curve, mean, and median lines |
| 3 | **Line Chart** | Monthly review activity / average / median price trends with 6-month rolling average & peak marker |
| 4 | **Bar Chart** | Sorted comparison of top 12 neighbourhoods (or districts/years) by median/mean/sum metric |
| 5 | **Scatter Plot** | Relationship between two numeric features with categorical hue, linear trendline & Pearson *r* |
| 6 | **Box Plot** | Quartiles, median, spread, and outlier observations across categories |
| 7 | **Heatmap** | Lower-triangle Pearson correlation matrix across numeric features |
| 8 | **Area Chart** | Cumulative listing growth over time (total or stacked by category) |
| 9 | **Count Plot** | Sorted Seaborn frequency counts with exact counts and percentage labels |
| 10 | **Violin Plot** | Distribution shape and probability density with embedded quartile lines |
| Bonus | **Bubble Chart** | Geographic Seattle lat/lon bubble map **and** aggregated district bubble view |
| Bonus | **Funnel Chart** | Listing readiness funnel (Total → Priced → Licensed/Exempt → Reviewed → Active 12m) |
| Bonus | **Pair Plot** | Seaborn pairwise scatter + KDE matrix over 4 key numerical features |

### All 6 Linked Interactive Sidebar Filters
Every filter updates **all KPI cards, all 10 required charts, all 3 bonus charts, insight cards, and the data table** simultaneously:
1. **Search / Keyword Filter** — case-insensitive search across listing title, host name, neighbourhood, room type, and permit ID
2. **Date / Time Range Filter** — `last_review` date range picker (+ toggle to include/exclude unreviewed listings)
3. **Category Filter** — dropdown for `room_type` (single category or All)
4. **Multi-Select Filter** — pick one or multiple `neighbourhood_group` districts
5. **Numerical Range Slider** — dual-handle range slider for any numeric column (defaults to `price`, plus optional `minimum_nights` slider & **Exclude IQR Price Outliers** toggle)
6. **Reset / Clear All Filters** — one-click button that restores every filter to default

---

## Project Folder Structure

```text
dashboard_project/
├── .streamlit/
│   └── config.toml          # Theme & server configuration
├── data/
│   └── listings.csv         # Original unmodified Inside Airbnb dataset
├── notebooks/
│   └── analysis.ipynb       # Complete Exploratory Data Analysis notebook
├── app.py                   # Main Streamlit web dashboard application
├── charts.py                # Matplotlib & Seaborn plotting functions (10 + 3 bonus)
├── filters.py               # Loading, Pandas cleaning, schema detection & filters
├── requirements.txt         # Python package dependencies
├── .gitignore
└── README.md                # Project documentation
```

---

## Summary of Data Cleaning (Pandas)

The raw Seattle dataset contains real-world data quality issues handled cleanly in `filters.py` and audited visually inside the **Data Quality & Table** tab:

- **Exact Duplicates:** Checked all 7,657 rows (0 exact row duplicates); audited **198 composite `(name, host_id)` matches** and flagged them via `is_duplicate_name_host` rather than dropping potentially distinct multi-unit listings.
- **Missing Values Handled:**
  - `price` (1,132 missing, 14.8%) → imputed using `(neighbourhood_group, room_type)` group median; tracked in `price_was_missing`.
  - `minimum_nights` (90 missing, 1.2%) → imputed using room-type median.
  - `reviews_per_month` (915 missing, 11.9%) → filled with `0.0` (consistent with 0 total reviews).
  - `last_review` (915 missing, 11.9%) → converted to `datetime64`; **intentionally preserved as `NaT`** so unreviewed listings do not receive fabricated dates.
  - `license` (1,244 missing, 16.2%) → standardized mixed-case IDs (`str-opli-...` → `STR-OPLI-...`), labeled nulls `'Unlicensed / Missing'`, and derived clean `license_status` (`Licensed`, `Exempt`, `Unlicensed / Missing`).
- **Text Normalization:** Trimmed whitespace and collapsed embedded newlines across string columns (including 23 messy listing names).
- **Outlier Flagging:** Computed IQR outlier flags (`is_price_outlier`, `is_nights_outlier`) while retaining raw values and providing a sidebar toggle to exclude extreme price outliers (`$23` → `$9,803`, 99th pct `$1,101`).
- **Feature Engineering:** Added `price_tier`, `host_type`, `review_year`, `review_activity`, and `availability_band`.

---

## Main Analytical Insights

1. **Entire Homes Dominate Supply:** *Entire home/apt* accounts for **81.2%** (`6,221` of `7,657`) of Seattle listings, followed by *Private room* (**17.8%**, `1,361`), with *Hotel room* (`46`) and *Shared room* (`29`) representing less than 1%.
2. **Right-Skewed Pricing:** Reported nightly prices span **$23 to $9,803**, with a **median of $225/night** and interquartile range **$142–$334**, showing a strong luxury tail above the 99th percentile ($1,101).
3. **High Regulatory Coverage (with Gaps):** Over 79% of listings hold a city permit ID (`STR-OPLI-*` / `STR-BB-OPLI-*`), 346 (`4.5%`) are marked `Exempt`, and 1,244 (`16.2%`) have missing/unlisted license data.
4. **Geographic Concentration:** *Other neighborhoods* (`1,478`), *Downtown* (`968`), *Central Area* (`648`), *Capitol Hill* (`632`), and *Queen Anne* (`632`) form the core rental inventory across **87 neighbourhoods** and **3,995 unique hosts**.
5. **Active Review Ecosystem:** 6,742 listings (`88.1%`) have guest reviews spanning December 2013 through September 2026; 663 listings (`8.7%`) show `availability_365 = 0` (fully booked or temporarily blocked calendars).

---

## How to Run Locally

### 1. Prerequisites
- Python **3.10+** (3.11 / 3.12 / 3.13 recommended)
- At least **~500 MB** free disk space for Python packages

### 2. Install Dependencies
```bash
cd dashboard_project
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the Dashboard
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

### 4. Run the EDA Notebook
```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## Deploy Free Online (Streamlit Community Cloud)

1. Create a new public GitHub repository and upload the contents of `dashboard_project/` (including `data/listings.csv`, `app.py`, `charts.py`, `filters.py`, `requirements.txt`, and `.streamlit/config.toml`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select your repository, branch (`main`), and main file path `app.py`.
4. Click **Deploy!** — Streamlit Community Cloud builds your environment automatically and gives you a live public `https://<your-app>.streamlit.app` URL ready to submit and demo.

---

## Packaging for Portal Submission

To create the submission `.zip` without cache/virtual environment files:
```powershell
# From the parent folder of dashboard_project
Compress-Archive -Path dashboard_project\app.py, dashboard_project\charts.py, dashboard_project\filters.py, dashboard_project\requirements.txt, dashboard_project\README.md, dashboard_project\data, dashboard_project\notebooks, dashboard_project\.streamlit -DestinationPath dashboard_project_submission.zip -Force
```

---

*Data attribution: Seattle listings data © [Inside Airbnb](https://insideairbnb.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*
