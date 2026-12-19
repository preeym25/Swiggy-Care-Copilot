"""Feature engineering pipeline for Swiggy-Care-Copilot. Run: python -m src.features"""
import os
import numpy as np
import pandas as pd

DISTANCE_BIN_EDGES = [0.0, 2.0, 5.0, 8.0, float("inf")]
DISTANCE_BIN_LABELS = ["0-2km", "2-5km", "5-8km", "8km+"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
ONE_HOT_COLUMNS = [
    "city",
    "city_tier",
    "cuisine_category",
    "payment_mode",
    "weather",
]
FEATURE_AUDIT_HEADING = "## Feature Engineering Audit Notes (Task 6)"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build unscaled model features while retaining IDs and refund_requested."""
    out = df.copy()

    # Date-time features
    order_dt = pd.to_datetime(out["order_date"])
    out["order_month"] = order_dt.dt.month
    out["order_dayofweek"] = order_dt.dt.day_of_week
    out["is_weekend"] = (order_dt.dt.day_of_week >= 5).astype(int)
    out["is_peak_hour"] = out["order_hour"].between(19, 22).astype(int)
    out = out.drop(columns=["order_date"])

    # Delivery delay and order value efficiency features
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = (
        out["delay_min"] / out["promised_eta_min"].replace(0, np.nan)
    ).fillna(0.0).round(4)
    out["value_per_item"] = (
        out["order_value_inr"] / out["items_count"].replace(0, np.nan)
    ).fillna(0.0).round(2)

    # Distance bands
    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_BIN_EDGES,
        labels=DISTANCE_BIN_LABELS,
        include_lowest=True,
    )

    # Explicit ordinal encoding for membership level
    unknown_levels = set(out["membership_level"].dropna()) - set(MEMBERSHIP_MAP)
    if unknown_levels:
        raise ValueError(f"Unexpected membership_level values: {sorted(unknown_levels)}")
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP).astype(int)
    out = out.drop(columns=["membership_level"])

    if "is_high_value_order" in out.columns:
        out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    # One-hot encode nominal and binned categoricals; keep IDs and target unscaled
    out = pd.get_dummies(out, columns=ONE_HOT_COLUMNS, dtype=int)
    return out


def append_feature_audit_notes(audit_path: str = os.path.join("docs", "data_audit.md")) -> None:
    """Write or update the Task 6 feature engineering audit notes in docs/data_audit.md."""
    notes = (
        f"{FEATURE_AUDIT_HEADING}\n\n"
        "- **Distance Bin Edges (`distance_band`):** `delivery_distance_km` (observed range `0.4`–`14.0` km) "
        "is binned with edges `[0.0, 2.0, 5.0, 8.0, inf]` into `0-2km` (hyperlocal), `2-5km` (standard), "
        "`5-8km` (extended), and `8km+` (long-haul), retained as the `distance_band` column in "
        "`orders_features.csv` and one-hot encoded during Part B modelling.\n"
        "- **Why Alphabetical Encoding Fails (`membership_level_code`):** Alphabetical encoding (such as default "
        "`LabelEncoder`) maps `Basic -> 0`, `Gold -> 1`, `Silver -> 2`, which places `Gold` between `Basic` and "
        "`Silver` and breaks true tier order (`Basic < Silver < Gold`). Explicit ordinal mapping "
        "(`Basic: 0, Silver: 1, Gold: 2`) preserves tier ordering.\n"
        "- **Why Scaling Waits Until Part B:** Fitting scalers (e.g., `StandardScaler`) before the train/test split "
        "leaks test-set mean and variance into training features. Unscaled numeric features and retained IDs "
        "(`order_id`, `customer_id`) plus target (`refund_requested`) are saved so Part B fits scaling inside "
        "the training pipeline only.\n"
        "- **Known Simplification:** Part A median imputation (`restaurant_rating`, `customer_age`) and IQR outlier "
        "fences (`is_high_value_order`) are computed across the full deduplicated dataset rather than per-fold, "
        "`membership_level_code` treats tier gaps (`0, 1, 2`) as equidistant, and `customer_id` is retained "
        "without customer-level temporal aggregates (requiring group/time-aware splitting in Part B).\n"
    )

    os.makedirs(os.path.dirname(audit_path), exist_ok=True)
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as f:
            existing = f.read()
        if FEATURE_AUDIT_HEADING in existing:
            updated = existing.split(FEATURE_AUDIT_HEADING, 1)[0].rstrip() + "\n\n" + notes
        else:
            updated = existing.rstrip() + "\n\n" + notes
    else:
        updated = notes

    with open(audit_path, "w", encoding="utf-8") as f:
        f.write(updated)


if __name__ == "__main__":
    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    out_path = os.path.join("data", "processed", "orders_features.csv")
    orders_clean = pd.read_csv(clean_path)
    orders_features = build_features(orders_clean)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    orders_features.to_csv(out_path, index=False)
    append_feature_audit_notes()
    print("Features saved:", orders_features.shape)
    print("Feature audit notes updated in docs/data_audit.md")
