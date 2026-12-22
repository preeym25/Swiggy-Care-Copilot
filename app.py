"""FastAPI serving layer for Swiggy-Care-Copilot (Part F).
Start locally: uvicorn app:app --host 127.0.0.1 --port 8000
"""
from datetime import datetime
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(
    title="Swiggy Care Copilot API",
    version="1.0.0",
    description="Refund-risk scoring, ticket triage, and grounded care agent API.",
)

SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: str = Field(..., min_length=1)
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., ge=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False

    @field_validator("order_date")
    @classmethod
    def _validate_order_date(cls, value: str) -> str:
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                datetime.strptime(value, fmt)
                return value
            except ValueError:
                continue
        raise ValueError("order_date must be YYYY-MM-DD or DD-MM-YYYY")


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ticket_text must not be empty or whitespace-only")
        return value.strip()


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return value.strip()


@app.get("/health")
def health() -> dict:
    """Return service health and active refund-risk model version."""
    return {
        "status": "ok",
        "model_version": "v2",
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(payload: OrderRiskRequest) -> dict:
    """Predict refund-risk probability and high-risk flag for a single cleaned order."""
    prob = predict_one(payload.model_dump(), version="v2")
    return {
        "order_id": payload.order_id,
        "customer_id": payload.customer_id,
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage_ticket(payload: TriageRequest) -> dict:
    """Classify incoming support ticket text into a routing category and confidence."""
    category, confidence = classify_ticket(payload.ticket_text)
    return {
        "category": category,
        "confidence": confidence,
    }


@app.post("/ask")
def ask_agent(payload: AskRequest) -> dict:
    """Run the Part E care agent for a message using per-session Memory."""
    session = SESSIONS.setdefault(payload.session_id, Memory())
    result = run_agent(payload.message, session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "category": result["category"],
        "confidence": result["confidence"],
        "tools_called": result["tools_called"],
        "trace": result["trace"],
    }
