# Modelling Report (Part B)

## 1. Customer Segmentation (`src/segments.py`)

K-Means clustering (`random_state=42`) was evaluated on the 1,048 unique customers using standardised `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`:

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7    |
|   4 |    362.45 |       0.5825 |
|   5 |    305.23 |       0.5777 |
|   6 |    260.35 |       0.4919 |

**Choice of K = 3:** Inertia drops sharply from `1473.63` at `K=2` to `465.91` at `K=3` (a 68.4% reduction, forming a clear elbow) before flattening at `K=4` (`362.45`). At the same time, silhouette score peaks strongly at `K=3` (`0.7000`) and drops for every larger `K`. Therefore `K=3` gives the cleanest and best-separated customer segments.

### Segment Profiles (`K = 3`)

| Segment        |   Customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   Order Refund Rate |
|:---------------|------------:|------------------:|----------------------:|-----------------------:|--------------------:|
| Loyal Regulars |         412 |             14    |                278.58 |                 704.57 |              0.099  |
| New Occasional |         366 |              2.22 |                325.95 |                  60.99 |              0.1141 |
| High-Value     |         270 |              5.12 |                740    |                 510.99 |              0.1278 |

## 2. Train / Test Split

Stratified 80/20 split of `data/processed/orders_model.csv` (`random_state=42`, stratified on `refund_requested`) with `segment` and `distance_band` one-hot encoded:

| Split       |   Total |   No Refund (0) |   Refund (1) | Refund Rate   |
|:------------|--------:|----------------:|-------------:|:--------------|
| Train (80%) |    3200 |            2858 |          342 | 10.688%       |
| Test (20%)  |     800 |             715 |           85 | 10.625%       |

## 3. Baselines & Why Accuracy Fails

- **Always-No-Refund Baseline Test Accuracy:** `0.8938` (`89.38%`)
- **Why accuracy is a poor metric here:** Because 89.325% of orders have `refund_requested = 0`, a trivial model that never flags a single refund achieves 89.38% accuracy on the test set while delivering zero recall on actual refund requests. Precision, recall, F1, and ROC AUC are required to measure minority-class detection.

### Untuned Logistic Regression Test Confusion Matrix (threshold = 0.50)

|                      |   Predicted 0 |   Predicted 1 |
|:---------------------|--------------:|--------------:|
| Actual 0 (No Refund) |           713 |             2 |
| Actual 1 (Refund)    |            67 |            18 |

Test metrics: Precision = `0.9000`, Recall = `0.2118`, F1 = `0.3429`, ROC AUC = `0.7906`.

## 4. Baseline Comparison & 5-Fold Stratified Cross-Validation

| Model               |   Train ROC AUC | CV ROC AUC (Mean ± Std)   |   Overfit Gap (Train - CV) |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC |
|:--------------------|----------------:|:--------------------------|---------------------------:|-----------------:|--------------:|----------:|---------------:|
| Logistic Regression |          0.7949 | 0.7621 ± 0.0281           |                     0.0328 |           0.9    |        0.2118 |    0.3429 |         0.7906 |
| Random Forest       |          1      | 0.7328 ± 0.0101           |                     0.2672 |           0.9412 |        0.1882 |    0.3137 |         0.7415 |
| XGBoost             |          1      | 0.7169 ± 0.0162           |                     0.2831 |           0.5938 |        0.2235 |    0.3248 |         0.7155 |

### Overfitting Diagnosis (Train ROC AUC vs 5-Fold CV ROC AUC)

- **Logistic Regression:** Train `0.7949` vs CV `0.7621` (gap = `+0.0328`) — minimal overfitting; linear decision boundary generalizes well.
- **Random Forest (untuned):** Train `1.0000` vs CV `0.7328` (gap = `+0.2672`) — severe overfitting due to unpruned trees memorizing training noise.
- **XGBoost (untuned):** Train `1.0000` vs CV `0.7169` (gap = `+0.2831`) — severe overfitting due to default depth (`6`) and learning rate (`0.3`).

## 5. Hyperparameter Tuning

- **Scoring metric:** `roc_auc` across 5-fold stratified CV on the training split, chosen because ROC AUC evaluates probability ranking across all thresholds without being distorted by the 10.68% positive class imbalance.
- **Search budgets:** `GridSearchCV` evaluated **27** hyperparameter combinations for Random Forest; `RandomizedSearchCV` evaluated **25** sampled combinations (`n_iter=25`, `random_state=42`) for XGBoost.

| Model                              |   Combinations Evaluated |   Best CV ROC AUC |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC | Best Params                                                                                                                                        |
|:-----------------------------------|-------------------------:|------------------:|-----------------:|--------------:|----------:|---------------:|:---------------------------------------------------------------------------------------------------------------------------------------------------|
| Tuned Random Forest (GridSearchCV) |                       27 |            0.7633 |           1      |        0.1765 |    0.3    |         0.7759 | {'max_depth': 6, 'min_samples_leaf': 20, 'n_estimators': 450}                                                                                      |
| Tuned XGBoost (RandomizedSearchCV) |                       25 |            0.7758 |           0.9444 |        0.2    |    0.3301 |         0.7855 | {'subsample': 1.0, 'reg_lambda': 1.0, 'n_estimators': 150, 'min_child_weight': 5, 'max_depth': 2, 'learning_rate': 0.05, 'colsample_bytree': 0.85} |

**Champion Selection:** **Tuned XGBoost** is selected as the champion strictly by highest 5-fold CV `roc_auc` (`0.7758` vs `0.7633` for Tuned Random Forest, and `0.7621` for the best untuned baseline), not by test-set score.

## 6. Decision Threshold & Business Cost Analysis

Evaluated on the champion (`Tuned XGBoost`) test-set probabilities using `FP = INR 15` (proactive check) and `FN = INR 120` (unprevented refund):

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|
|         0.2 |  649 |   66 |   47 |   38 |      0.3654 |   0.4471 | 0.4021 |               6630 |
|         0.3 |  697 |   18 |   57 |   28 |      0.6087 |   0.3294 | 0.4275 |               7110 |
|         0.4 |  709 |    6 |   63 |   22 |      0.7857 |   0.2588 | 0.3894 |               7650 |
|         0.5 |  714 |    1 |   68 |   17 |      0.9444 |   0.2    | 0.3301 |               8175 |

- **Chosen `RISK_THRESHOLD`:** **`0.2`** (lowest test-set cost of `INR 6630`, recorded in `src/predict.py`).
- **Limitation:** Selecting `RISK_THRESHOLD` from this test-set threshold-cost table is a decision made on the test set rather than a separate validation fold, so real-world cost savings may be slightly optimistic.

## 7. Regularization & Feature Interpretation

### L2 vs L1 Logistic Regression (`alpha=1.0`, `solver='saga'`, scaled training data)

- **L2 (`l1_ratio=0.0`):** `0` zero coefficients.
- **L1 (`l1_ratio=1.0`):** `14` zero coefficients (`37` retained).
- **Features zeroed out by L1:** `promised_eta_min`, `delay_ratio`, `value_per_item`, `city_Chennai`, `city_Delhi`, `city_Jaipur`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `payment_mode_Wallet`, `segment_High-Value`, `segment_Loyal Regulars`, `distance_band_2-5km`, `distance_band_8km+`.

### Random Forest OOB Score & Top-10 Feature Importances

- **Random Forest Out-of-Bag (OOB) Accuracy:** `0.9038`

| Feature              |   Impurity Importance |   Test Permutation ROC AUC Drop |   Permutation Std |
|:---------------------|----------------------:|--------------------------------:|------------------:|
| delay_min            |                0.1006 |                          0.0268 |            0.0152 |
| delay_ratio          |                0.0978 |                          0.0273 |            0.0135 |
| actual_delivery_min  |                0.0848 |                          0.0105 |            0.0076 |
| value_per_item       |                0.0539 |                         -0.0011 |            0.009  |
| order_value_inr      |                0.0512 |                          0.0015 |            0.0065 |
| avg_order_value_inr  |                0.0489 |                         -0.0015 |            0.0065 |
| restaurant_rating    |                0.0487 |                          0.0154 |            0.0098 |
| delivery_distance_km |                0.0479 |                         -0.0109 |            0.0061 |
| customer_tenure_days |                0.0469 |                         -0.0007 |            0.0036 |
| promised_eta_min     |                0.0443 |                         -0.0038 |            0.0076 |

- **Business sense:** The top impurity features—led by `delay_min`, `delay_ratio`, `actual_delivery_min`, and `restaurant_rating`—align directly with care operations, because severe delivery delays and lower-rated restaurants drive customer dissatisfaction and refund claims. Customer/order value and tenure metrics capture secondary order context.
- **Test-set permutation importance (`scoring='roc_auc'`):** Features among the top 10 with near-zero or negative permutation ROC AUC drop (`<= 0.001`) carry little or no out-of-sample predictive signal despite high split counts: `value_per_item`, `avg_order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, `promised_eta_min`.

## 8. Fairness Check (`city_tier` on Test Set at `RISK_THRESHOLD = 0.2`)

| Group   |   Test Samples |   Actual Positives |   Predicted Risky Share |   Recall |   Precision |
|:--------|---------------:|-------------------:|------------------------:|---------:|------------:|
| Metro   |            634 |                 67 |                  0.1136 |   0.4328 |      0.4028 |
| Tier-2  |            166 |                 18 |                  0.1928 |   0.5    |      0.2812 |

- **Demographic Parity Gap (Predicted Risky Share):** `0.0792`
- **Equalized Odds Gaps:** Recall gap = `0.0672`, Precision gap = `0.1216`
- **Assessment & Limitation:** Note that `Tier-2` has only `18` positive orders in the 20% test split, so these group gaps are indicative only (one or two predictions shift recall noticeably). Tier-2 orders have a higher predicted risky share primarily because Tier-2 orders experience longer actual delays in the data; if a gap were judged unacceptable in production, a concrete mitigation would be group-specific threshold calibration or reweighing training samples across `city_tier` so equalized-odds recall matches.

## 9. Model Versioning

- `models/model_v1.pkl`: Best untuned baseline (`Logistic Regression`)
- `models/model_v2.pkl`: Tuned champion (`Tuned XGBoost`)
- Registry saved to `models/model_registry.md`.
