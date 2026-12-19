"""Customer segmentation pipeline for Swiggy-Care-Copilot. Run: python -m src.segments"""
import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
CHOSEN_K = 3


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders to one row per customer_id with segmentation features."""
    return orders_df.groupby("customer_id", as_index=False)[SEGMENT_FEATURES].first()


def evaluate_kmeans_range(
    customer_df: pd.DataFrame, k_values: range = range(2, 7)
) -> tuple[pd.DataFrame, StandardScaler, pd.DataFrame]:
    """Standardise customer features and compute K-Means inertia and silhouette for K=2..6."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customer_df[SEGMENT_FEATURES])
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        rows.append({
            "K": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette": round(float(silhouette_score(scaled, labels)), 4),
        })
    return pd.DataFrame(rows), scaler, pd.DataFrame(scaled, columns=SEGMENT_FEATURES)


def _name_clusters(customer_df: pd.DataFrame, labels) -> dict[int, str]:
    """Assign interpretable business names to K=3 clusters based on centroid profiles."""
    tmp = customer_df.copy()
    tmp["cluster"] = labels
    means = tmp.groupby("cluster")[SEGMENT_FEATURES].mean()
    high_value_id = int(means["avg_order_value_inr"].idxmax())
    remaining = [c for c in means.index if c != high_value_id]
    loyal_id = int(means.loc[remaining, "orders_last_90d"].idxmax())
    new_occ_id = [c for c in remaining if c != loyal_id][0]
    return {
        loyal_id: "Loyal Regulars",
        high_value_id: "High-Value",
        int(new_occ_id): "New Occasional",
    }


def fit_segments(
    orders_features_path: str = os.path.join("data", "processed", "orders_features.csv"),
    orders_model_path: str = os.path.join("data", "processed", "orders_model.csv"),
    customer_segments_path: str = os.path.join("data", "processed", "customer_segments.csv"),
    segmenter_path: str = os.path.join("models", "segmenter.pkl"),
) -> dict:
    """Fit K=3 customer segments, join onto orders, and save artifacts."""
    orders_df = pd.read_csv(orders_features_path)
    customer_df = build_customer_table(orders_df)

    k_table, scaler, scaled_df = evaluate_kmeans_range(customer_df)
    final_km = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
    labels = final_km.fit_predict(scaled_df.to_numpy())
    cluster_names = _name_clusters(customer_df, labels)

    customer_df["segment"] = [cluster_names[int(lbl)] for lbl in labels]
    customer_segments = customer_df[["customer_id", "segment"]].copy()

    orders_model = orders_df.merge(customer_segments, on="customer_id", how="left")

    # Profile table per segment
    cust_counts = customer_df.groupby("segment")["customer_id"].count().rename("customers")
    cust_means = customer_df.groupby("segment")[SEGMENT_FEATURES].mean().round(2)
    order_refunds = orders_model.groupby("segment")["refund_requested"].mean().round(4).rename("refund_rate")
    profile_df = pd.concat([cust_counts, cust_means, order_refunds], axis=1).reset_index()
    profile_df = profile_df.sort_values("customers", ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(orders_model_path), exist_ok=True)
    os.makedirs(os.path.dirname(segmenter_path), exist_ok=True)
    orders_model.to_csv(orders_model_path, index=False)
    customer_segments.to_csv(customer_segments_path, index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": final_km,
            "cluster_names": cluster_names,
            "feature_cols": SEGMENT_FEATURES,
        },
        segmenter_path,
    )

    return {
        "n_customers": len(customer_df),
        "n_orders": len(orders_model),
        "k_table": k_table,
        "profile_df": profile_df,
    }


if __name__ == "__main__":
    res = fit_segments()
    print(f"Customers segmented: {res['n_customers']} | Orders saved: {res['n_orders']}")
    print("\nK-Means evaluation (K=2..6):")
    print(res["k_table"].to_markdown(index=False))
    print("\nSegment profiles (K=3):")
    print(res["profile_df"].to_markdown(index=False))
