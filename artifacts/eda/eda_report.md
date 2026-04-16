# Retail Sales Dataset EDA

## Project & Data Overview
This project analyzes Ecuadorian retail sales using the Kaggle Store Sales dataset. The goal is to forecast sales, explain trends, and recommend strategies.

### Data Sources
- **train.csv**: Daily sales by store and product family, with promotion counts.
- **test.csv**: Same structure as train, for the 15 days after train ends.
- **stores.csv**: Store metadata (city, state, type, cluster).
- **transactions.csv**: Daily transaction counts per store.
- **oil.csv**: Daily oil price (no weekends/holidays).
- **holidays_events.csv**: Calendar of holidays/events, with transferred/bridge/workday logic.
- **sample_submission.csv**: Submission format.

### Key Field Explanations
- `store_nbr`: Store ID
- `family`: Product category
- `sales`: Target variable (can be fractional)
- `onpromotion`: Number of items on promotion
- `transactions`: Number of receipts per store/day
- `dcoilwtico`: Oil price
- `transactions_missing`: Engineered flag, 1 if transactions was absent before imputation
- `stores_in_state/city/cluster`: Count of stores in the same geography bucket
- `store_age_days`: Days since a store first non-zero-sales date in train
- `is_1st_jan`: 1 when date is Jan 1, else 0
- `is_holiday`: Engineered locale-aware holiday flag
- `is_event_day`: Engineered locale-aware event flag
- `is_makeup_workday`: Engineered flag for Work Day records

## 1) Dataset Granularity & Quality
- **train**: granularity=date x store_nbr x family, rows=3000888, cols=6, date_range=[2013-01-01 to 2017-08-15], missing_cells=0
- **test**: granularity=date x store_nbr x family, rows=28512, cols=5, date_range=[2017-08-16 to 2017-08-31], missing_cells=0
- **stores**: granularity=store_nbr, rows=54, cols=5, date_range=[NA to NA], missing_cells=0
- **transactions**: granularity=date x store_nbr, rows=83488, cols=3, date_range=[2013-01-01 to 2017-08-15], missing_cells=0
- **oil**: granularity=date, rows=1218, cols=2, date_range=[2013-01-01 to 2017-08-31], missing_cells=43
- **holidays**: granularity=event rows by date with locale hierarchy, rows=350, cols=6, date_range=[2012-03-02 to 2017-12-26], missing_cells=0
- **sample_submission**: granularity=id, rows=28512, cols=2, date_range=[NA to NA], missing_cells=0

## 2) Data Preprocessing & Cleaning
- **Missing values:**
  - Oil prices are missing on weekends/holidays. We use linear interpolation to fill these gaps, ensuring every sales day has a valid oil price.
  - Transactions are imputed with a conditional strategy:
    - If `sales <= 1.0`, fill missing transactions with 0 (near-no-demand scenario).
    - Else fill with `median(transactions)` for the same `store_nbr + day_of_week`.
    - Fallbacks are `store_nbr` median and then global median.
  - `transactions_missing` is retained to keep missingness information for modeling.
- **Merging:**
  - All datasets are merged on their natural keys (date, store_nbr, family).
  - For oil, we ensure every sales date has a price by interpolation.
  - Holiday/event flags are locale-aware (National/Regional/Local) using store `state` and `city`.
  - `store_open_date` is computed as first non-zero-sales date per store; rows before open date are removed.
  - Zero-sales rows are retained unless they occur before `store_open_date`.
- **Duplicates:**
  - No duplicates found on key columns in any dataset.

### Detailed `is_holiday` Semantics
`is_holiday` is built from rows where `transferred == False` and type is in `Holiday`, `Additional`, `Bridge`, `Transfer`.
- Why include `Transfer` (with `transferred == False`): this row marks the **effective observed holiday date** after an official move.
- Why exclude rows with `transferred == True`: these are original dates that were moved and typically behave like normal working days.
- Why not include `Work Day` in `is_holiday`: these are payback workdays and conceptually opposite to a holiday; we track them separately in `is_makeup_workday`.
- Why not include `Event` in `is_holiday`: events are not statutory holidays, so they are represented independently as `is_event_day`.

## 3) Merged Dataset & Feature Engineering
- Merged train with stores, transactions, oil, and holiday flags.
- Engineered features: day of week, month, year, is_1st_jan, transactions_missing, stores_in_state, stores_in_city, stores_in_cluster, store_age_days, is_holiday, is_event_day, is_makeup_workday.
- Outputs: merged_train_sample.csv, sales_by_family.csv, sales_by_store.csv, sales_by_dayofweek.csv.

## 4) Exploratory Data Analysis & Key Findings
### Top Sales Drivers (correlation with sales):
- onpromotion: 0.4250
- transactions: 0.2167
- stores_in_city: 0.1154
- stores_in_state: 0.1113
- store_age_days: 0.0747

- **Avg sales with promotion:** 1137.69
- **Avg sales without promotion:** 174.46
- **Avg sales on holiday rows:** 461.29
- **Avg sales on non-holiday rows:** 382.41

- Promotions have the largest impact on sales, followed by transaction volume.
- Oil price and holidays have smaller but nonzero effects.
- Sales spike on holidays and paydays (15th/end of month).
- Earthquake in April 2016 caused a visible sales anomaly.

### Oil vs Sales Correlation
- Row-level correlation (`sales` vs `dcoilwtico`): -0.0615
- Daily-level correlation (daily total sales vs daily average oil): -0.6280
- Daily-level view is often more interpretable because it reduces family-level noise.

### Store Start Date & Store Age
- Per-store start dates saved to `store_start_dates.csv` (54 stores).
- `store_open_date` uses first non-zero-sales date, not first calendar appearance.
- Total pre-open rows removed: 222057.
- `store_age_days` can help capture maturity effects (newly observed vs long-running stores).

### Jan 1 Effect
- Avg sales on Jan 1 rows: 7.86
- Avg sales on non-Jan 1 rows: 387.28
- The Jan 1 dip is explicitly modeled with `is_1st_jan`.

### Store Footprint Features Impact
- corr(sales, stores_in_state): 0.1113
- corr(sales, stores_in_city): 0.1154
- corr(sales, stores_in_cluster): -0.0788

### Missing Transactions Diagnostic
- Rows with missing transactions: 23727
- Missing transactions with near-zero sales (<=1): 20639
- Missing transactions with significant sales (>1): 3088
- Average sales on missing-transactions rows: 100.39
- This confirms why unconditional zero-fill can be misleading for many rows.

### Zero-Sales Row Analysis
- Zero-sales rows: 717073 (25.80% of all rows).
- Zero-sales rows with active promo: 17
- Zero-sales rows with transactions > 0: 696594
- Strict drop candidates (sales=0, no promo, zero tx, no holiday/event/workday): 14502 (0.52% of all rows).
- Decision: do not drop rows based only on zero sales.
- Rows are removed only when `date < store_open_date` (pre-open records).

## 5) Visualizations
Below, key figures are embedded for presentation.

### Daily Total Sales
![Daily Sales](figures/daily_total_sales.png)

### Top Product Families by Sales
![Top Families](figures/top_family_sales.png)

### Average Sales by Store Type
![Store Type](figures/avg_sales_by_store_type.png)

### Promotion Impact
![Promo Impact](figures/promo_vs_no_promo_sales.png)

### Transactions vs Sales
![Transactions vs Sales](figures/transactions_vs_sales.png)

### Oil vs Sales
![Oil vs Sales](figures/oil_vs_sales.png)

### Jan 1 Effect
![Jan 1 Effect](figures/jan1_sales_effect.png)

## 6) Business & Modeling Context
- Oil prices are interpolated to ensure every sales day has a value, as Ecuador's economy is oil-dependent.
- Missing transactions use conditional + hierarchical median imputation, preserving demand signal better than blanket zero-fill.
- Holidays are carefully engineered to avoid transferred/bridge/workday confusion.
- Paydays (15th/end of month) and major events (e.g., 2016 earthquake) are important for modeling.
- All preprocessing steps are designed to avoid target leakage and ensure robust forecasting.

## 7) Actionable Next Steps For Modeling
1. Use time-based validation windows and report RMSLE by horizon (short vs long).
2. Add lag and rolling features with promotion interactions (e.g., lag_7 x promo_flag).
3. Include `transactions_missing` as a feature; it may capture data-quality regimes that affect demand.
4. Add dedicated payday features (`is_payday_15`, `is_payday_eom`) and an earthquake recovery window feature.
5. Model holiday semantics explicitly using `is_holiday`, `is_event_day`, and `is_makeup_workday` instead of one collapsed flag.
6. Compare global model vs store-family segmented models to capture heterogeneous behavior.
7. Calibrate prediction clipping and post-processing by family to reduce RMSLE penalty on low-volume families.

---
*This report is auto-generated. For code and details, see the analysis/eda.py module.*
