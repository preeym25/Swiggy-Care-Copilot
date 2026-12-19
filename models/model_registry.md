# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|:--------|:----------|:-------------------|:-----------|:--------------------|-------------:|--------:|:-----|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression (untuned baseline) | `StandardScaler + LogisticRegression(max_iter=1000, random_state=42)` | 0.7906 | 0.3429 | 2026-12-19 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost (champion) | `subsample=1.0, reg_lambda=1.0, n_estimators=150, min_child_weight=5, max_depth=2, learning_rate=0.05, colsample_bytree=0.85` | 0.7855 | 0.3301 | 2026-12-19 |
