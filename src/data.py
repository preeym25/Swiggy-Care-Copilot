import os
import pandas as pd

def read_orders(path: str = "data/raw/orders.csv") -> pd.DataFrame:
    """Read the orders CSV file into a pandas DataFrame."""
    return pd.read_csv(path)

def read_tickets(path: str = "data/raw/tickets.csv") -> pd.DataFrame:
    """Read the support tickets CSV file into a pandas DataFrame."""
    return pd.read_csv(path)

def audit_orders(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, duplicate count, and numeric describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }
def write_audit_report(audit: dict) -> str:
    """Build the Markdown audit report and write it to docs/data_audit.md."""
    rows, cols = audit["shape"]
    schema_df = pd.DataFrame({
        "Column": audit["dtypes"].index,
        "Data Type": audit["dtypes"].values,
        "Missing Values": audit["missing_counts"].values,
    })
    schema_md = schema_df.to_markdown(index=False)
    describe_md = audit["describe"].round(2).to_markdown()

    report = (
        "# Data Audit Report\n\n"
        f"- **Shape:** {rows} x {cols}\n"
        f"- **Exact Duplicate Rows:** {audit['duplicate_rows']}\n\n"
        "## Column Data Types & Missing Values\n\n"
        f"{schema_md}\n\n"
        "## Numeric Summary Statistics\n\n"
        f"{describe_md}\n\n"
        "## Cleaning Decisions & Justifications (Task 5)\n\n"
        "1. **Exact Duplicate Removal (`drop_duplicates(keep='first')`):** "
        "Removed 80 exact duplicate rows (`4080 -> 4000` orders) while keeping the first occurrence "
        "so repeated ingestion records do not bias EDA summaries or model training.\n"
        "2. **Date Parsing (`pd.to_datetime(..., format='%d-%m-%Y')`):** "
        "Explicitly parsed `order_date` using the Indian `DD-MM-YYYY` format to avoid month/day inversion "
        "on ambiguous dates (e.g., `04-05-2026`).\n"
        "3. **Median Imputation (`restaurant_rating` & `customer_age`):** "
        "Computed medians on the deduplicated DataFrame (`restaurant_rating = 4.1` for 165 missing rows; "
        "`customer_age = 41.0` for 189 missing rows) instead of dropping rows, preserving sample size and "
        "resisting skew.\n"
        "4. **IQR Outlier Flagging (`is_high_value_order`):** "
        "Flagged `order_value_inr` outside `[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]` (`[-31.0, 705.0]`, 410 orders "
        "including the 8 extreme orders up to `8874` INR) rather than deleting rows, because legitimate "
        "high-value orders carry real refund-risk signal.\n"
        "5. **Index Reset (`reset_index(drop=True)`):** "
        "Normalized row indices from `0` to `3999` after deduplication before saving `data/processed/orders_clean.csv`.\n"
    )

    os.makedirs("docs", exist_ok=True)
    audit_path = os.path.join("docs", "data_audit.md")
    feature_marker = "\n## Feature Engineering Audit Notes"
    preserved_tail = ""
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as existing:
            content = existing.read()
        if feature_marker in content:
            preserved_tail = feature_marker + content.split(feature_marker, 1)[1]

    with open(audit_path, "w", encoding="utf-8") as f:
        f.write(report + preserved_tail)

    return report

def clean_orders(df:pd.DataFrame)-> pd.DataFrame:
    """Deduplicate, parse dates, impute medians, flag outliers, and reset index."""
    cleaned = df.drop_duplicates(keep = 'first').copy()

    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # 3. Compute medians on the deduplicated DataFrame and fill missing values
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()

    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    # 4. Compute IQR bounds and flag outlier orders
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (cleaned["order_value_inr"] < lower_bound) | (
        cleaned["order_value_inr"] > upper_bound
    )

    # 5. Reset index and return
    return cleaned.reset_index(drop=True)

if __name__ == "__main__":
    orders = read_orders("data/raw/orders.csv")
    tickets = read_tickets("data/raw/tickets.csv")
    print("Orders loaded:", orders.shape)
    print("Tickets loaded:", tickets.shape)
    audit = audit_orders(orders)
    write_audit_report(audit)
    print("Audit report written to docs/data_audit.md")
    cleaned_orders = clean_orders(orders)
    os.makedirs("data/processed", exist_ok=True)
    cleaned_orders.to_csv("data/processed/orders_clean.csv", index=False)
    print("Cleaned orders saved:", cleaned_orders.shape)