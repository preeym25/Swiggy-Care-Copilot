# Swiggy-Care-Copilot

## Overview

Swiggy-Care-Copilot is a food-delivery customer care and refund-risk copilot workspace built around a synthetic Swiggy-style care dataset. It includes deterministic synthetic data generation (`orders.csv`, `tickets.csv`, and `policies.md`), data loading/auditing/cleaning utilities, and placeholder scaffolding for feature engineering and the application service.

## Setup

1. Navigate to the repository root (`Swiggy-Care-Copilot`):

   ```powershell
   cd Swiggy-Care-Copilot
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   - **Windows Command Prompt:** `.venv\Scripts\activate.bat`
   - **Git Bash:** `source .venv/Scripts/activate`
   - **macOS / Linux:** `source .venv/bin/activate`

3. Install the pinned dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## How to reproduce

Run all commands from inside `Swiggy-Care-Copilot` with `.venv` activated:

1. Generate the raw synthetic dataset (`SEED = 2604`) into `data/raw/`:

   ```powershell
   python src/generate_data.py
   ```

   This writes:
   - `data/raw/orders.csv` (4,080 rows including 80 exact duplicate rows, missing `customer_age` / `restaurant_rating` values, and 8 injected order-value outliers)
   - `data/raw/tickets.csv` (900 support tickets across 6 categories)
   - `data/raw/policies.md` (Care Policy Handbook, `P01`–`P12`)

2. Verify data loading, audit, and cleaning:

   ```powershell
   python -m src.data
   ```

3. Build engineered features (`data/processed/orders_features.csv`):

   ```powershell
   python -m src.features
   ```

4. Build K-Means customer segments (`data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`):

   ```powershell
   python -m src.segments
   ```

5. Train, tune, and evaluate refund-risk models (`models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`, `docs/modelling_report.md`):

   ```powershell
   python -m src.train
   ```

6. Clean tickets, train TF-IDF and MiniLM + PyTorch ticket classifiers, and write the text report (`models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt`, `docs/text_report.md`):

   ```powershell
   python -m src.text
   ```

7. Build and evaluate the policy chunk store (`data/processed/policy_store.json`):

   ```powershell
   python -m src.rag
   ```

8. Run the policy RAG hallucination check and write `docs/rag_report.md`:

   ```powershell
   python -m src.llm
   ```

9. Run the Part E care agent scripted session and scenario evaluation (`docs/agent_report.md`):

   ```powershell
   python -m src.agent
   ```

## Repository layout

```text
Swiggy-Care-Copilot/
├── README.md                 # Project documentation
├── requirements.txt          # Pinned Python dependencies (pip freeze)
├── app.py                    # Application entrypoint (placeholder)
├── data/
│   ├── raw/                  # Committed synthetic raw dataset & policy handbook
│   │   ├── orders.csv
│   │   ├── policies.md
│   │   └── tickets.csv
│   └── processed/            # Output directory for cleaned/processed data
├── src/
│   ├── data.py               # CSV readers, audit_orders(), and clean_orders()
│   ├── features.py           # Feature engineering module (placeholder)
│   └── generate_data.py      # Reproducible synthetic dataset generator
├── docs/                     # Project documentation
├── models/                   # Saved model artifacts
├── notebooks/                # Exploratory notebooks
└── prompts/                  # Prompt templates
```

## Versions used

- **Python:** `3.15.2`
- **pip:** `26.2.2`
- **Core libraries** (full pinned list in `requirements.txt`):
  - `pandas==3.1.2`
  - `numpy==2.5.5`
  - `scikit-learn==1.10.0`
  - `scipy==1.18.1`
  - `xgboost==3.4.1`
  - `torch==2.15.0`
  - `transformers==5.27.1`
  - `sentence-transformers==6.3.0`
  - `fastapi==0.168.0`
  - `uvicorn==0.56.0`
  - `pydantic==2.14.4`
