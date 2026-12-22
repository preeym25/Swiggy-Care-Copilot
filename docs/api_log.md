# API Request Log & Inference Benchmark (Part F)

## 1. Server Start-Up Command

Run from inside `Swiggy-Care-Copilot` with `.venv` activated:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

### Health Check (`GET /health`, `HTTP 200`, `45.94 ms`)

```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## 2. Real Endpoint Request & Response Logs

### `POST /predict-risk`

#### Call 1 — Valid late order (ORD000266) (`HTTP 200`, `2883.86 ms`)

**Request JSON:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

**Response JSON:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "risk_probability": 0.8531,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

#### Call 2 — Valid on-time order (ORD000002) (`HTTP 200`, `74.18 ms`)

**Request JSON:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

**Response JSON:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "risk_probability": 0.0841,
  "risk_threshold": 0.2,
  "is_high_risk": false
}
```

#### Call 3 — Invalid payload (negative order_value_inr) (`HTTP 422`, `8.23 ms`)

**Request JSON:**
```json
{
  "order_id": "ORD999000",
  "customer_id": "C0001",
  "order_date": "2026-05-01",
  "order_hour": 19,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": -150,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 45,
  "restaurant_rating": 4.2,
  "customer_age": 30,
  "customer_tenure_days": 200,
  "orders_last_90d": 10,
  "avg_order_value_inr": 300
}
```

**Response JSON:**
```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -150,
      "ctx": {
        "gt": 0.0
      }
    }
  ]
}
```

### `POST /triage`

#### Call 1 — Late delivery complaint (`HTTP 200`, `2112.52 ms`)

**Request JSON:**
```json
{
  "ticket_text": "my order has not arrived and it is late"
}
```

**Response JSON:**
```json
{
  "category": "late_delivery",
  "confidence": 0.911
}
```

#### Call 2 — Payment failure complaint (`HTTP 200`, `65.25 ms`)

**Request JSON:**
```json
{
  "ticket_text": "money debited from my upi account but order not placed"
}
```

**Response JSON:**
```json
{
  "category": "payment_failure",
  "confidence": 0.9446
}
```

#### Call 3 — Invalid payload (whitespace-only ticket_text) (`HTTP 422`, `6.03 ms`)

**Request JSON:**
```json
{
  "ticket_text": "   "
}
```

**Response JSON:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text must not be empty or whitespace-only",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

### `POST /ask`

#### Call 1 — Order delay compensation (ORD000266) (`HTTP 200`, `1060.53 ms`)

**Request JSON:**
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "demo_1"
}
```

**Response JSON:**
```json
{
  "session_id": "demo_1",
  "answer": "Order ORD000266 had promised ETA 30 min and actual delivery 134 min, resulting in a delay of 104 minutes. Under policy P01, the delay compensation is INR 100 (refund risk 0.8531, high risk: True). [P01]",
  "category": "wrong_or_missing_item",
  "confidence": 0.4801,
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "Ticket classified as 'wrong_or_missing_item' (0.48) with order ID ORD000266 (explicitly in message); look up order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "customer_id": "C0861",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 found; check P01 delay compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Estimate refund-risk probability for valid order ORD000266.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8531,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

#### Call 2 — Policy follow-up (same session) (`HTTP 200`, `268.89 ms`)

**Request JSON:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo_1"
}
```

**Response JSON:**
```json
{
  "session_id": "demo_1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "category": "refund_status",
  "confidence": 0.9146,
  "tools_called": [
    "search_policy"
  ],
  "trace": [
    {
      "thought": "Ticket classified as 'refund_status' (0.91) with no order ID; search policy handbook via RAG.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "chunk_id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.7222
          },
          {
            "chunk_id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.379
          },
          {
            "chunk_id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.3724
          }
        ]
      }
    }
  ]
}
```

#### Call 3 — Invalid payload (empty message) (`HTTP 422`, `5.97 ms`)

**Request JSON:**
```json
{
  "message": "",
  "session_id": "demo_1"
}
```

**Response JSON:**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## 3. Batch vs Real-Time Inference Benchmark (`src/predict.py`)

- **Consistency check (first 20 orders in memory):** Max absolute difference between `predict_one` and `predict_batch` = `0.00e+00` (`< 1e-9`).

| Mode                                        |   Orders Scored |   Total Time (ms) |   Per-Order Time (ms) |
|:--------------------------------------------|----------------:|------------------:|----------------------:|
| Real-time (`predict_one`, 100 calls)        |             100 |            930.51 |                9.3051 |
| Batch (`predict_batch`, all cleaned orders) |            4000 |             55.6  |                0.0139 |

**When to use each mode:** Real-time `predict_one` (~9.31 ms/order) fits live synchronous triggers such as `/predict-risk`, `/ask`, or an immediate post-delivery proactive care alert when a single order completes. Batch `predict_batch` (~0.0139 ms/order, 669x faster per order via vectorized pandas and XGBoost scoring) fits scheduled offline workloads such as nightly high-risk order audits for human review under Policy P12 and daily analytics reporting.
