"""Agent tool functions for order lookup, delay compensation, refund risk, and policy search."""
import os
import re
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")

_ORDERS_DF = None


def _get_orders_df() -> pd.DataFrame:
    global _ORDERS_DF
    if _ORDERS_DF is None:
        _ORDERS_DF = pd.read_csv(ORDERS_CLEAN_PATH)
    return _ORDERS_DF


def _validate_and_fetch_row(order_id: str) -> tuple[pd.Series | None, dict | None]:
    cleaned_id = str(order_id).strip().upper()
    if not ORDER_ID_PATTERN.match(cleaned_id):
        return None, {
            "error": (
                f"Malformed order ID '{order_id}'. "
                "Order IDs must start with 'ORD' followed by exactly 6 digits (e.g. ORD000266)."
            )
        }
    df = _get_orders_df()
    match = df[df["order_id"] == cleaned_id]
    if match.empty:
        return None, {"error": f"Order '{cleaned_id}' was not found."}
    return match.iloc[0], None


def get_order_details(order_id: str) -> dict:
    """Look up an order in data/processed/orders_clean.csv and return key delivery and billing fields."""
    row, err = _validate_and_fetch_row(order_id)
    if err is not None:
        return err

    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to compute late-delivery wallet credit (30+ min -> 50 INR, 60+ min -> 100 INR)."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build Part A features for an order, run model_v2.pkl, and return risk probability and flag."""
    row, err = _validate_and_fetch_row(order_id)
    if err is not None:
        return err

    order_dict = row.drop(labels=["refund_requested"]).to_dict()
    prob = float(predict_one(order_dict, version="v2"))
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Retrieve the top-3 policy handbook sections matching the query using Part D RAG."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": [
            {
                "chunk_id": r["chunk_id"],
                "text": r["text"],
                "score": round(float(r["score"]), 4),
            }
            for r in results
        ],
    }
