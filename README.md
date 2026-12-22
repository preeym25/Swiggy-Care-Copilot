# Swiggy-Care-Copilot

## Overview

Swiggy-Care-Copilot is an end-to-end food-delivery customer care system built around a deterministic synthetic Swiggy-style dataset (`orders.csv`, `tickets.csv`, and `policies.md`). It combines data auditing and feature engineering (Part A), K-Means customer segmentation and XGBoost refund-risk prediction (Part B), ticket text routing with TF-IDF and `all-MiniLM-L6-v2` + PyTorch MLP (Part C), policy RAG with a deterministic mock LLM (Part D), a tool-using ReAct-style care agent with three-part session memory (Part E), and a FastAPI serving layer with real-time/batch inference benchmarks (Part F).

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

2. Audit raw orders and save cleaned data (`docs/data_audit.md`, `data/processed/orders_clean.csv`):

   ```powershell
   python -m src.data
   ```

3. Build engineered features (`data/processed/orders_features.csv`):

   ```powershell
   python -m src.features
   ```

4. Fit K-Means customer segments (`data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl`):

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

10. Start the local FastAPI server (`app.py`) for Part F:

    ```powershell
    uvicorn app:app --host 127.0.0.1 --port 8000
    ```

## Repository layout

```text
Swiggy-Care-Copilot/
├── README.md
├── requirements.txt
├── app.py                              # FastAPI service (/health, /predict-risk, /triage, /ask)
├── data/
│   ├── raw/                            # Generator outputs (unchanged)
│   │   ├── orders.csv
│   │   ├── policies.md
│   │   └── tickets.csv
│   └── processed/                      # Derived datasets and policy vector store
│       ├── customer_segments.csv
│       ├── orders_clean.csv
│       ├── orders_features.csv
│       ├── orders_model.csv
│       └── policy_store.json
├── src/
│   ├── generate_data.py                # Reproducible synthetic dataset generator (SEED=2604)
│   ├── data.py                         # CSV readers, audit_orders(), write_audit_report(), clean_orders()
│   ├── features.py                     # build_features() and Task 6 audit notes
│   ├── segments.py                     # K-Means customer segmentation (K=3)
│   ├── train.py                        # Split, baselines, CV, tuning, threshold cost, fairness, registry
│   ├── predict.py                      # load_model(), predict_one(), predict_batch(), RISK_THRESHOLD
│   ├── text.py                         # clean_text(), preprocess(), tfidf_manual(), classifiers, classify_ticket()
│   ├── rag.py                          # Section/fixed chunkers, cosine_sim(), retrieve(), keyword baseline
│   ├── llm.py                          # build_prompt(), mock_llm(), answer(), hallucination eval
│   ├── tools.py                        # Agent tools (order lookup, P01 compensation, risk, policy search)
│   ├── memory.py                       # Conversation buffer (150-token cap), key_facts, MiniLM vector memory
│   └── agent.py                        # Four-stage run_agent() loop, scripted session, scenario eval
├── models/
│   ├── model_registry.md               # Version registry for v1 and v2
│   ├── model_v1.pkl                    # Best untuned baseline (Logistic Regression)
│   ├── model_v2.pkl                    # Champion model (Tuned XGBoost)
│   ├── segmenter.pkl                   # K-Means scaler + K=3 clusterer
│   ├── ticket_tfidf_v1.pkl             # TF-IDF + Logistic Regression ticket classifier
│   └── ticket_mlp_v1.pt                # all-MiniLM-L6-v2 + PyTorch MLP ticket classifier
├── prompts/
│   └── system_prompt.md                # Grounded assistant system prompt template
├── notebooks/                          # Optional exploratory notebooks
└── docs/
    ├── data_audit.md                   # Raw audit + cleaning & feature justifications
    ├── eda_findings.md                 # 5-number summaries, IQR outliers, correlations, group refund rates
    ├── modelling_report.md             # Segmentation, CV, tuning, cost threshold, importance, fairness
    ├── text_report.md                  # Text cleaning, BoW/TF-IDF, classifiers, error analysis
    ├── rag_report.md                   # Chunking, retrieval eval, hallucination check, RAG vs fine-tuning
    ├── agent_report.md                 # Rule table, invalid cases, 12-turn transcript, 8 scenarios
    └── api_log.md                      # Real HTTP request/response logs + batch vs real-time timings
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
  - `tabulate==0.10.0`

## Results summary

| Component | Model / Method | Key Metric(s) |
| :--- | :--- | :--- |
| **Part B — Refund Risk Champion (`v2`)** | Tuned XGBoost (`RandomizedSearchCV`, 25 iters) | 5-fold CV ROC AUC: `0.7758`; Test ROC AUC: `0.7855`; Test F1 (@ `0.5`): `0.3301`; Test F1 (@ `RISK_THRESHOLD=0.2`): `0.4021` (Precision `0.3654`, Recall `0.4471`, lowest cost `INR 6,630`) |
| **Part B — Untuned Baseline (`v1`)** | Logistic Regression (`StandardScaler`) | 5-fold CV ROC AUC: `0.7621 ± 0.0281`; Test ROC AUC: `0.7906`; Test F1: `0.3429` |
| **Part C — Ticket Classifier 1** | TF-IDF + Logistic Regression | Test Macro-F1: `0.9500` |
| **Part C — Ticket Classifier 2 (Active Router)** | `all-MiniLM-L6-v2` + PyTorch MLP | Test Macro-F1: `0.9612` |
| **Part D — Policy RAG (Section Chunks)** | `P01`–`P12` + `all-MiniLM-L6-v2` | `hit@1`: `10/12 (83.3%)`; `hit@3`: `11/12 (91.7%)`; Out-of-scope refusals (`MIN_SCORE=0.20`): `3/3` |
| **Part D — Policy RAG (Fixed 200-char)** | Fixed chunks + `all-MiniLM-L6-v2` | `hit@1`: `10/12 (83.3%)`; `hit@3`: `11/12 (91.7%)` |
| **Part D — Keyword Baseline** | Stop-word-filtered token overlap | `hit@1`: `5/12 (41.7%)`; `hit@3`: `6/12 (50.0%)` |

## Model card

- **Intended use:** Proactive care triage and decision support—flagging food-delivery orders with elevated refund probability (`POST /predict-risk`), routing customer care tickets into six operational queues (`POST /triage`), and answering policy or order-compensation queries grounded in `data/raw/policies.md` (`POST /ask`). Not intended for fully automated claim rejection.
- **Training & evaluation data:** Entirely synthetic data generated by `src/generate_data.py` (`SEED = 2604`, `4,000` deduplicated orders across `1,048` customers with a `10.675%` refund rate, `900` synthetic tickets across 6 balanced classes, and `12` handbook policies). No real Swiggy customer or order records are used.
- **Performance metrics:** Tuned XGBoost achieves `0.7758` 5-fold CV ROC AUC and `0.7855` test ROC AUC (`44.71%` recall / `36.54%` precision at cost-optimal `RISK_THRESHOLD = 0.2`). The MiniLM + PyTorch MLP ticket classifier achieves `0.9612` test macro-F1.
- **Fairness findings (Part B):** Evaluated on the test split at `RISK_THRESHOLD = 0.2` across `city_tier`:
  - `Metro` (`n = 634`, `67` positives): predicted risky share `0.1136`, recall `0.4328`, precision `0.4028`.
  - `Tier-2` (`n = 166`, `18` positives): predicted risky share `0.1928`, recall `0.5000`, precision `0.2812`.
  - Absolute gaps: demographic parity `0.0792`, recall `0.0672`, precision `0.1216`. Because `Tier-2` has only `18` positive test orders, these gaps are indicative only; higher Tier-2 risky share reflects longer delivery delays in Tier-2 cities.
- **Known limitations:**
  1. Synthetic data follows simplified parametric distributions and template ticket phrasing rather than noisy real-world user language.
  2. `RISK_THRESHOLD = 0.2` was selected from the test-set cost table (`FP = INR 15`, `FN = INR 120`), making test-set cost savings slightly optimistic.
  3. Part A median imputation, IQR bounds, and K-Means segmentation use the full deduplicated dataset rather than per-fold fits.
  4. `mock_llm` is deterministic and extractive (first context chunk only) rather than a generative multi-document reasoner.
- **Human-oversight rule:** Per Policy `P12`, any order flagged `is_high_risk = true` (`risk_probability >= 0.2`) must be reviewed by a human care executive before any automatic refund rejection, and unresolved care tickets older than `48` hours must escalate to a senior executive.

## Monitoring and retraining

1. **Weekly refund-rate & calibration drift:** Track realized 7-day `refund_requested` rate vs predicted mean `risk_probability`. **Retraining trigger:** absolute calibration gap exceeds `2.5` percentage points or rolling 14-day ROC AUC drops below `0.73`.
2. **Delivery delay distribution (`delay_min`) shift:** Track rolling P50 and P90 of `actual_delivery_min - promised_eta_min` across `Metro` and `Tier-2`. **Retraining trigger:** P90 delay shifts by `>= 10` minutes or PSI (Population Stability Index) exceeds `0.20` for two consecutive weeks.
3. **Ticket category mix & low-confidence rate:** Track class proportions and share of `/triage` calls with `confidence < 0.60`. **Retraining trigger:** low-confidence share rises above `15%` or any new complaint topic exceeds `5%` of incoming volume.
4. **Policy handbook updates (`policies.md`):** Whenever compensation amounts or SLA thresholds change, immediately re-run `python -m src.rag` to refresh `data/processed/policy_store.json`.

## Versioning

- **Git (code, configs, prompts, lightweight reports):** `src/*.py`, `app.py`, `prompts/system_prompt.md`, `docs/*.md`, `README.md`, `requirements.txt`, and `models/model_registry.md`. *(For this self-contained academic repository, `data/` and `models/` are also committed on `main` as required by the submission brief.)*
- **Data & model versioning (e.g., DVC / artifact store in production):** `data/raw/*.csv`, `data/processed/*.csv`, `data/processed/policy_store.json`, `models/*.pkl`, and `models/*.pt`.
- **Why code alone cannot reproduce a model:** Trained model weights, `StandardScaler` means/variances, K-Means centroids, and optimal decision thresholds depend directly on the exact training rows, feature distributions, and upstream cleaning outputs. Running the same training script on a later data snapshot produces different parameters and metrics unless both the code commit and data/model version are tracked together.

## Responsible AI checklist

| Item | Status | Evidence / Reason |
| :--- | :--- | :--- |
| 1. Data representativeness | **not met** | Dataset is synthetic (`src/generate_data.py`, `SEED = 2604`) covering 10 cities and template-based tickets rather than live production traffic. |
| 2. Missing data and outliers handled | **met** | `src/data.py` (`clean_orders`) and `docs/data_audit.md` (Section `Cleaning Decisions & Justifications (Task 5)`) handle duplicates, median imputation, and IQR flagging (`is_high_value_order`). |
| 3. Bias evaluated on all groups | **not met** | `docs/modelling_report.md` (Section `8. Fairness Check`) evaluates `city_tier` (`Metro` vs `Tier-2`), but does not yet evaluate fairness across `membership_level`, `payment_mode`, or individual cities. |
| 4. Stability under cross-validation | **met** | `docs/modelling_report.md` (Sections `4` and `5`) reports 5-fold stratified CV ROC AUC (`0.7621 ± 0.0281` baseline; `0.7758` tuned XGBoost). |
| 5. Explainability | **met** | `docs/modelling_report.md` (Section `7`) reports L1 selection, RF impurity, and test permutation importances; `docs/rag_report.md` and `docs/agent_report.md` enforce source citations (`[P01]`–`[P12]`, `[MEMORY]`) and `Thought/Action/Observation` traces. |
| 6. Privacy | **met** | `src/generate_data.py` generates synthetic IDs (`C0001`, `ORD000001`, `T0001`) with no real customer names, phone numbers, addresses, or API secrets. |
| 7. Human oversight for high-risk decisions | **met** | `data/raw/policies.md` (`## P12 - Escalation`) and `README.md` (`Model card`) require human review before any automatic rejection on flagged orders (`>= 0.2`) and 48-hour ticket escalation. |
| 8. Continuous monitoring | **not met** | Monitoring signals and retraining triggers are documented in `README.md` (`Monitoring and retraining`), while automated production telemetry and scheduled retraining jobs are not deployed in this offline repository. |
