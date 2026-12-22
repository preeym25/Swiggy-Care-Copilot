"""Model loading and single/batch inference for Swiggy-Care-Copilot."""
import os
import joblib
import numpy as np
import pandas as pd

from src.features import build_features

RISK_THRESHOLD = 0.2
MODEL_PATHS = {
    "v1": os.path.join("models", "model_v1.pkl"),
    "v2": os.path.join("models", "model_v2.pkl"),
}
SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")

_MODEL_CACHE: dict[str, object] = {}
_SEGMENT_LOOKUP_CACHE: dict[str, dict[str, str]] = {}
_SEGMENTER_CACHE: dict[str, dict] = {}


def load_model(version: str = "v2"):
    """Load a serialized refund-risk model ('v1' or 'v2') via joblib."""
    key = version.lower().strip()
    if key not in MODEL_PATHS:
        raise ValueError(f"Unknown model version '{version}'. Expected one of {sorted(MODEL_PATHS)}.")
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = joblib.load(MODEL_PATHS[key])
    return _MODEL_CACHE[key]


def _load_segment_lookup(segments_path: str = SEGMENTS_PATH) -> dict[str, str]:
    """Load customer_id -> segment lookup table."""
    if segments_path not in _SEGMENT_LOOKUP_CACHE:
        seg_df = pd.read_csv(segments_path)
        _SEGMENT_LOOKUP_CACHE[segments_path] = dict(zip(seg_df["customer_id"], seg_df["segment"]))
    return _SEGMENT_LOOKUP_CACHE[segments_path]


def _infer_missing_segments(df: pd.DataFrame, segmenter_path: str = SEGMENTER_PATH) -> pd.Series:
    """Fallback to the saved K-Means segmenter for unseen customer_ids."""
    if segmenter_path not in _SEGMENTER_CACHE:
        _SEGMENTER_CACHE[segmenter_path] = joblib.load(segmenter_path)
    bundle = _SEGMENTER_CACHE[segmenter_path]
    cols = bundle["feature_cols"]
    scaled = bundle["scaler"].transform(df[cols])
    clusters = bundle["kmeans"].predict(scaled)
    names = bundle["cluster_names"]
    return pd.Series([names[int(c)] for c in clusters], index=df.index)


def prepare_model_features(
    orders_df: pd.DataFrame,
    feature_columns: list[str],
    segments_path: str = SEGMENTS_PATH,
    segmenter_path: str = SEGMENTER_PATH,
) -> pd.DataFrame:
    """Transform cleaned order rows into the exact feature matrix expected by the trained model."""
    df = orders_df.copy()
    if "is_high_value_order" not in df.columns and "order_value_inr" in df.columns:
        # Fallback if a raw/minimal order dict omits the Part A IQR flag
        df["is_high_value_order"] = False

    if "delay_min" not in df.columns or "distance_band" not in df.columns:
        featured = build_features(df)
    else:
        featured = df

    if "segment" not in featured.columns:
        seg_map = _load_segment_lookup(segments_path)
        featured["segment"] = featured["customer_id"].map(seg_map)
        missing_mask = featured["segment"].isna()
        if missing_mask.any():
            featured.loc[missing_mask, "segment"] = _infer_missing_segments(
                featured.loc[missing_mask], segmenter_path
            )

    encoded = pd.get_dummies(featured, columns=["segment", "distance_band"], dtype=int)
    return encoded.reindex(columns=feature_columns, fill_value=0)


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Return refund-risk probability for a single cleaned order dictionary."""
    model = load_model(version)
    feature_columns = list(model.feature_names_in_)
    row_df = pd.DataFrame([order_dict])
    X = prepare_model_features(row_df, feature_columns)
    prob = float(model.predict_proba(X)[0, 1])
    return prob


def predict_batch(
    input_csv: str,
    output_csv: str | None = None,
    version: str = "v2",
) -> pd.DataFrame:
    """Score a CSV of cleaned orders, optionally save predictions, and return results DataFrame."""
    model = load_model(version)
    feature_columns = list(model.feature_names_in_)
    raw_df = pd.read_csv(input_csv)
    X = prepare_model_features(raw_df, feature_columns)
    probs = model.predict_proba(X)[:, 1].astype(float)
    flags = (probs >= RISK_THRESHOLD).astype(bool)

    result = pd.DataFrame({
        "order_id": raw_df["order_id"] if "order_id" in raw_df.columns else np.arange(len(raw_df)),
        "customer_id": raw_df["customer_id"] if "customer_id" in raw_df.columns else "",
        "risk_probability": probs,
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": flags,
    })

    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        result.to_csv(output_csv, index=False)

    return result
