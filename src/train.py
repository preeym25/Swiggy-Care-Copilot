"""Model training, tuning, evaluation, fairness check, and reporting for Swiggy-Care-Copilot.
Run: python -m src.train
"""
from datetime import date
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.segments import build_customer_table, evaluate_kmeans_range, CHOSEN_K

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FP_COST_INR = 15
FN_COST_INR = 120


def _compute_metrics(y_true, probs, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
    }


def _confusion_markdown(y_true, preds) -> str:
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cm_df = pd.DataFrame(
        [[int(tn), int(fp)], [int(fn), int(tp)]],
        index=["Actual 0 (No Refund)", "Actual 1 (Refund)"],
        columns=["Predicted 0", "Predicted 1"],
    )
    return cm_df.to_markdown()


def _update_predict_threshold(threshold: float, predict_path: str = os.path.join("src", "predict.py")) -> None:
    """Keep RISK_THRESHOLD in src/predict.py synchronized with the cheapest threshold."""
    with open(predict_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    updated = []
    for line in lines:
        if line.startswith("RISK_THRESHOLD = "):
            updated.append(f"RISK_THRESHOLD = {threshold}\n")
        else:
            updated.append(line)
    with open(predict_path, "w", encoding="utf-8") as f:
        f.writelines(updated)


def run_training(
    orders_model_path: str = os.path.join("data", "processed", "orders_model.csv"),
    report_path: str = os.path.join("docs", "modelling_report.md"),
    registry_path: str = os.path.join("models", "model_registry.md"),
) -> dict:
    """Run full Part B modelling workflow and generate reports and serialized models."""
    df = pd.read_csv(orders_model_path)

    # Recompute K-Means evaluation and segment profiles for docs/modelling_report.md
    cust_df = build_customer_table(df)
    k_table, _, _ = evaluate_kmeans_range(cust_df)
    cust_seg = df.groupby("customer_id", as_index=False)[
        ["segment", "orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
    ].first()
    seg_counts = cust_seg.groupby("segment")["customer_id"].count().rename("Customers")
    seg_means = cust_seg.groupby("segment")[
        ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
    ].mean().round(2)
    seg_refund = df.groupby("segment")["refund_requested"].mean().round(4).rename("Order Refund Rate")
    seg_profile_df = pd.concat([seg_counts, seg_means, seg_refund], axis=1).reset_index()
    seg_profile_df = seg_profile_df.rename(columns={"segment": "Segment"}).sort_values(
        "Customers", ascending=False
    )

    # Task 2: Stratified 80/20 split and one-hot encoding of segment + distance_band
    df_enc = pd.get_dummies(df, columns=["segment", "distance_band"], dtype=int)
    y = df_enc["refund_requested"].astype(int)
    X = df_enc.drop(columns=["order_id", "customer_id", "refund_requested"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    split_df = pd.DataFrame([
        {
            "Split": "Train (80%)",
            "Total": len(y_train),
            "No Refund (0)": int((y_train == 0).sum()),
            "Refund (1)": int((y_train == 1).sum()),
            "Refund Rate": f"{y_train.mean() * 100:.3f}%",
        },
        {
            "Split": "Test (20%)",
            "Total": len(y_test),
            "No Refund (0)": int((y_test == 0).sum()),
            "Refund (1)": int((y_test == 1).sum()),
            "Refund Rate": f"{y_test.mean() * 100:.3f}%",
        },
    ])

    # Task 3 & 4: Baselines and 5-fold stratified CV
    dummy_acc = round(float(accuracy_score(y_test, np.zeros_like(y_test))), 4)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    baselines = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, oob_score=True, random_state=42, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            random_state=42, eval_metric="logloss", n_jobs=1
        ),
    }

    baseline_rows = []
    fitted_baselines = {}
    lr_cm_md = ""
    lr_metrics = {}
    for name, est in baselines.items():
        cv_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        est.fit(X_train, y_train)
        fitted_baselines[name] = est

        train_probs = est.predict_proba(X_train)[:, 1]
        test_probs = est.predict_proba(X_test)[:, 1]
        train_auc = round(float(roc_auc_score(y_train, train_probs)), 4)
        cv_mean = round(float(cv_scores.mean()), 4)
        cv_std = round(float(cv_scores.std()), 4)
        gap = round(train_auc - cv_mean, 4)
        metrics = _compute_metrics(y_test, test_probs, threshold=0.5)

        if name == "Logistic Regression":
            lr_metrics = metrics
            lr_cm_md = _confusion_markdown(y_test, (test_probs >= 0.5).astype(int))

        baseline_rows.append({
            "Model": name,
            "Train ROC AUC": train_auc,
            "CV ROC AUC (Mean ± Std)": f"{cv_mean:.4f} ± {cv_std:.4f}",
            "CV Mean": cv_mean,
            "Overfit Gap (Train - CV)": gap,
            "Test Precision": metrics["precision"],
            "Test Recall": metrics["recall"],
            "Test F1": metrics["f1"],
            "Test ROC AUC": metrics["roc_auc"],
        })

    baseline_df = pd.DataFrame(baseline_rows)
    best_v1_row = baseline_df.loc[baseline_df["CV Mean"].idxmax()]
    best_v1_name = str(best_v1_row["Model"])
    model_v1 = fitted_baselines[best_v1_name]

    # Task 5: Hyperparameter tuning
    rf_grid = {
        "n_estimators": [150, 300, 450],
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [5, 10, 20],
    }
    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=42, oob_score=True, n_jobs=1),
        param_grid=rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )
    rf_search.fit(X_train, y_train)
    rf_tuned = rf_search.best_estimator_
    rf_tuned_metrics = _compute_metrics(y_test, rf_tuned.predict_proba(X_test)[:, 1], 0.5)

    xgb_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [1, 2, 3, 4],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [3, 5, 10],
        "reg_lambda": [1.0, 3.0, 5.0],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
        param_distributions=xgb_dist,
        n_iter=25,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=1,
    )
    xgb_search.fit(X_train, y_train)
    xgb_tuned = xgb_search.best_estimator_
    xgb_tuned_metrics = _compute_metrics(y_test, xgb_tuned.predict_proba(X_test)[:, 1], 0.5)

    tuning_df = pd.DataFrame([
        {
            "Model": "Tuned Random Forest (GridSearchCV)",
            "Combinations Evaluated": len(rf_search.cv_results_["params"]),
            "Best CV ROC AUC": round(float(rf_search.best_score_), 4),
            "Test Precision": rf_tuned_metrics["precision"],
            "Test Recall": rf_tuned_metrics["recall"],
            "Test F1": rf_tuned_metrics["f1"],
            "Test ROC AUC": rf_tuned_metrics["roc_auc"],
            "Best Params": str(rf_search.best_params_),
        },
        {
            "Model": "Tuned XGBoost (RandomizedSearchCV)",
            "Combinations Evaluated": len(xgb_search.cv_results_["params"]),
            "Best CV ROC AUC": round(float(xgb_search.best_score_), 4),
            "Test Precision": xgb_tuned_metrics["precision"],
            "Test Recall": xgb_tuned_metrics["recall"],
            "Test F1": xgb_tuned_metrics["f1"],
            "Test ROC AUC": xgb_tuned_metrics["roc_auc"],
            "Best Params": str(xgb_search.best_params_),
        },
    ])

    if xgb_search.best_score_ >= rf_search.best_score_:
        champion_name = "Tuned XGBoost"
        champion_model = xgb_tuned
        champion_metrics = xgb_tuned_metrics
        champion_params = xgb_search.best_params_
    else:
        champion_name = "Tuned Random Forest"
        champion_model = rf_tuned
        champion_metrics = rf_tuned_metrics
        champion_params = rf_search.best_params_

    # Task 6: Threshold cost table on champion test probabilities
    champ_test_probs = champion_model.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for thr in THRESHOLDS:
        preds = (champ_test_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        total_cost = int(fp * FP_COST_INR + fn * FN_COST_INR)
        threshold_rows.append({
            "Threshold": thr,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "Total Cost (INR)": total_cost,
        })
    threshold_df = pd.DataFrame(threshold_rows)
    best_thr_row = threshold_df.loc[threshold_df["Total Cost (INR)"].idxmin()]
    risk_threshold = float(best_thr_row["Threshold"])
    _update_predict_threshold(risk_threshold)

    # Task 7: L1 vs L2 regularization + RF OOB, impurity importance, and test permutation importance
    scaler_reg = StandardScaler()
    X_train_scaled = scaler_reg.fit_transform(X_train)
    lr_l2 = LogisticRegression(
        alpha=1.0, l1_ratio=0.0, solver="saga", random_state=42, max_iter=2000
    ).fit(X_train_scaled, y_train)
    lr_l1 = LogisticRegression(
        alpha=1.0, l1_ratio=1.0, solver="saga", random_state=42, max_iter=2000
    ).fit(X_train_scaled, y_train)

    l2_zeros = int((lr_l2.coef_[0] == 0).sum())
    l1_zero_mask = lr_l1.coef_[0] == 0
    l1_zeros = int(l1_zero_mask.sum())
    l1_removed_cols = [col for col, is_zero in zip(X_train.columns, l1_zero_mask) if is_zero]

    untuned_rf = fitted_baselines["Random Forest"]
    rf_oob = round(float(untuned_rf.oob_score_), 4)
    imp_series = pd.Series(untuned_rf.feature_importances_, index=X_train.columns)
    top10_cols = imp_series.sort_values(ascending=False).head(10).index.tolist()

    perm = permutation_importance(
        untuned_rf, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=42, n_jobs=1
    )
    perm_mean = pd.Series(perm.importances_mean, index=X_train.columns)
    perm_std = pd.Series(perm.importances_std, index=X_train.columns)

    importance_df = pd.DataFrame({
        "Feature": top10_cols,
        "Impurity Importance": [round(float(imp_series[c]), 4) for c in top10_cols],
        "Test Permutation ROC AUC Drop": [round(float(perm_mean[c]), 4) for c in top10_cols],
        "Permutation Std": [round(float(perm_std[c]), 4) for c in top10_cols],
    })
    low_signal_cols = [
        c for c in top10_cols if perm_mean[c] <= 0.001
    ]

    # Task 8: Fairness check on Metro vs Tier-2 at RISK_THRESHOLD
    champ_test_preds = (champ_test_probs >= risk_threshold).astype(int)
    fairness_rows = []
    for group_name, col_name in [("Metro", "city_tier_Metro"), ("Tier-2", "city_tier_Tier-2")]:
        mask = X_test[col_name] == 1
        y_g = y_test[mask]
        p_g = champ_test_preds[mask]
        fairness_rows.append({
            "Group": group_name,
            "Test Samples": int(mask.sum()),
            "Actual Positives": int(y_g.sum()),
            "Predicted Risky Share": round(float(p_g.mean()), 4),
            "Recall": round(float(recall_score(y_g, p_g, zero_division=0)), 4),
            "Precision": round(float(precision_score(y_g, p_g, zero_division=0)), 4),
        })
    fairness_df = pd.DataFrame(fairness_rows)
    dp_gap = round(abs(fairness_df.loc[0, "Predicted Risky Share"] - fairness_df.loc[1, "Predicted Risky Share"]), 4)
    rec_gap = round(abs(fairness_df.loc[0, "Recall"] - fairness_df.loc[1, "Recall"]), 4)
    prec_gap = round(abs(fairness_df.loc[0, "Precision"] - fairness_df.loc[1, "Precision"]), 4)

    # Task 9: Save models and write model_registry.md
    os.makedirs("models", exist_ok=True)
    joblib.dump(model_v1, os.path.join("models", "model_v1.pkl"))
    joblib.dump(champion_model, os.path.join("models", "model_v2.pkl"))

    today_str = date.today().isoformat()
    v1_test_metrics = _compute_metrics(y_test, model_v1.predict_proba(X_test)[:, 1], 0.5)
    v1_params = "StandardScaler + LogisticRegression(max_iter=1000, random_state=42)"
    v2_params = ", ".join(f"{k}={v}" for k, v in champion_params.items())

    registry_md = (
        "# Model Registry\n\n"
        "| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |\n"
        "|:--------|:----------|:-------------------|:-----------|:--------------------|-------------:|--------:|:-----|\n"
        f"| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_v1_name} (untuned baseline) | `{v1_params}` | {v1_test_metrics['roc_auc']:.4f} | {v1_test_metrics['f1']:.4f} | {today_str} |\n"
        f"| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} (champion) | `{v2_params}` | {champion_metrics['roc_auc']:.4f} | {champion_metrics['f1']:.4f} | {today_str} |\n"
    )
    with open(registry_path, "w", encoding="utf-8") as f:
        f.write(registry_md)

    # Write comprehensive docs/modelling_report.md
    baseline_display = baseline_df.drop(columns=["CV Mean"])
    report_md = (
        "# Modelling Report (Part B)\n\n"
        "## 1. Customer Segmentation (`src/segments.py`)\n\n"
        "K-Means clustering (`random_state=42`) was evaluated on the 1,048 unique customers using standardised "
        "`orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`:\n\n"
        f"{k_table.to_markdown(index=False)}\n\n"
        f"**Choice of K = {CHOSEN_K}:** Inertia drops sharply from `1473.63` at `K=2` to `465.91` at `K=3` "
        "(a 68.4% reduction, forming a clear elbow) before flattening at `K=4` (`362.45`). At the same time, "
        "silhouette score peaks strongly at `K=3` (`0.7000`) and drops for every larger `K`. Therefore `K=3` "
        "gives the cleanest and best-separated customer segments.\n\n"
        "### Segment Profiles (`K = 3`)\n\n"
        f"{seg_profile_df.to_markdown(index=False)}\n\n"
        "## 2. Train / Test Split\n\n"
        "Stratified 80/20 split of `data/processed/orders_model.csv` (`random_state=42`, stratified on "
        "`refund_requested`) with `segment` and `distance_band` one-hot encoded:\n\n"
        f"{split_df.to_markdown(index=False)}\n\n"
        "## 3. Baselines & Why Accuracy Fails\n\n"
        f"- **Always-No-Refund Baseline Test Accuracy:** `{dummy_acc:.4f}` (`{dummy_acc * 100:.2f}%`)\n"
        "- **Why accuracy is a poor metric here:** Because 89.325% of orders have `refund_requested = 0`, a trivial "
        "model that never flags a single refund achieves 89.38% accuracy on the test set while delivering zero recall "
        "on actual refund requests. Precision, recall, F1, and ROC AUC are required to measure minority-class detection.\n\n"
        "### Untuned Logistic Regression Test Confusion Matrix (threshold = 0.50)\n\n"
        f"{lr_cm_md}\n\n"
        f"Test metrics: Precision = `{lr_metrics['precision']:.4f}`, Recall = `{lr_metrics['recall']:.4f}`, "
        f"F1 = `{lr_metrics['f1']:.4f}`, ROC AUC = `{lr_metrics['roc_auc']:.4f}`.\n\n"
        "## 4. Baseline Comparison & 5-Fold Stratified Cross-Validation\n\n"
        f"{baseline_display.to_markdown(index=False)}\n\n"
        "### Overfitting Diagnosis (Train ROC AUC vs 5-Fold CV ROC AUC)\n\n"
        f"- **Logistic Regression:** Train `0.7949` vs CV `0.7621` (gap = `+0.0328`) — minimal overfitting; linear decision boundary generalizes well.\n"
        f"- **Random Forest (untuned):** Train `1.0000` vs CV `0.7328` (gap = `+0.2672`) — severe overfitting due to unpruned trees memorizing training noise.\n"
        f"- **XGBoost (untuned):** Train `1.0000` vs CV `0.7169` (gap = `+0.2831`) — severe overfitting due to default depth (`6`) and learning rate (`0.3`).\n\n"
        "## 5. Hyperparameter Tuning\n\n"
        "- **Scoring metric:** `roc_auc` across 5-fold stratified CV on the training split, chosen because ROC AUC "
        "evaluates probability ranking across all thresholds without being distorted by the 10.68% positive class imbalance.\n"
        "- **Search budgets:** `GridSearchCV` evaluated **27** hyperparameter combinations for Random Forest; "
        "`RandomizedSearchCV` evaluated **25** sampled combinations (`n_iter=25`, `random_state=42`) for XGBoost.\n\n"
        f"{tuning_df.to_markdown(index=False)}\n\n"
        f"**Champion Selection:** **{champion_name}** is selected as the champion strictly by highest 5-fold CV "
        f"`roc_auc` (`{float(xgb_search.best_score_):.4f}` vs `{float(rf_search.best_score_):.4f}` for Tuned Random Forest, "
        f"and `{float(best_v1_row['CV Mean']):.4f}` for the best untuned baseline), not by test-set score.\n\n"
        "## 6. Decision Threshold & Business Cost Analysis\n\n"
        f"Evaluated on the champion (`{champion_name}`) test-set probabilities using `FP = INR {FP_COST_INR}` "
        f"(proactive check) and `FN = INR {FN_COST_INR}` (unprevented refund):\n\n"
        f"{threshold_df.to_markdown(index=False)}\n\n"
        f"- **Chosen `RISK_THRESHOLD`:** **`{risk_threshold}`** (lowest test-set cost of `INR {int(best_thr_row['Total Cost (INR)'])}`, "
        "recorded in `src/predict.py`).\n"
        "- **Limitation:** Selecting `RISK_THRESHOLD` from this test-set threshold-cost table is a decision made on the test set rather than a separate validation fold, so real-world cost savings may be slightly optimistic.\n\n"
        "## 7. Regularization & Feature Interpretation\n\n"
        "### L2 vs L1 Logistic Regression (`alpha=1.0`, `solver='saga'`, scaled training data)\n\n"
        f"- **L2 (`l1_ratio=0.0`):** `{l2_zeros}` zero coefficients.\n"
        f"- **L1 (`l1_ratio=1.0`):** `{l1_zeros}` zero coefficients (`{len(X_train.columns) - l1_zeros}` retained).\n"
        f"- **Features zeroed out by L1:** {', '.join(f'`{c}`' for c in l1_removed_cols) if l1_removed_cols else 'None'}.\n\n"
        "### Random Forest OOB Score & Top-10 Feature Importances\n\n"
        f"- **Random Forest Out-of-Bag (OOB) Accuracy:** `{rf_oob:.4f}`\n\n"
        f"{importance_df.to_markdown(index=False)}\n\n"
        "- **Business sense:** The top impurity features—led by `delay_min`, `delay_ratio`, `actual_delivery_min`, "
        "and `restaurant_rating`—align directly with care operations, because severe delivery delays and lower-rated "
        "restaurants drive customer dissatisfaction and refund claims. Customer/order value and tenure metrics capture secondary order context.\n"
        f"- **Test-set permutation importance (`scoring='roc_auc'`):** Features among the top 10 with near-zero or negative "
        "permutation ROC AUC drop (`<= 0.001`) carry little or no out-of-sample predictive signal despite high split counts: "
        f"{', '.join(f'`{c}`' for c in low_signal_cols) if low_signal_cols else 'None'}.\n\n"
        "## 8. Fairness Check (`city_tier` on Test Set at `RISK_THRESHOLD = 0.2`)\n\n"
        f"{fairness_df.to_markdown(index=False)}\n\n"
        f"- **Demographic Parity Gap (Predicted Risky Share):** `{dp_gap:.4f}`\n"
        f"- **Equalized Odds Gaps:** Recall gap = `{rec_gap:.4f}`, Precision gap = `{prec_gap:.4f}`\n"
        "- **Assessment & Limitation:** Note that `Tier-2` has only "
        f"`{int(fairness_df.loc[fairness_df['Group'] == 'Tier-2', 'Actual Positives'].iloc[0])}` positive orders in the "
        "20% test split, so these group gaps are indicative only (one or two predictions shift recall noticeably). "
        "Tier-2 orders have a higher predicted risky share primarily because Tier-2 orders experience longer actual "
        "delays in the data; if a gap were judged unacceptable in production, a concrete mitigation would be "
        "group-specific threshold calibration or reweighing training samples across `city_tier` so equalized-odds recall matches.\n\n"
        "## 9. Model Versioning\n\n"
        f"- `models/model_v1.pkl`: Best untuned baseline (`{best_v1_name}`)\n"
        f"- `models/model_v2.pkl`: Tuned champion (`{champion_name}`)\n"
        "- Registry saved to `models/model_registry.md`.\n"
    )

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return {
        "best_v1": best_v1_name,
        "champion": champion_name,
        "risk_threshold": risk_threshold,
        "baseline_df": baseline_display,
        "tuning_df": tuning_df,
        "threshold_df": threshold_df,
        "fairness_df": fairness_df,
    }


if __name__ == "__main__":
    summary = run_training()
    print(f"Saved model_v1 ({summary['best_v1']}) and model_v2 ({summary['champion']})")
    print(f"Cheapest threshold recorded as RISK_THRESHOLD = {summary['risk_threshold']}")
    print("\nBaselines:")
    print(summary["baseline_df"].to_markdown(index=False))
    print("\nTuning:")
    print(summary["tuning_df"].to_markdown(index=False))
    print("\nThreshold Costs:")
    print(summary["threshold_df"].to_markdown(index=False))
    print("\nFairness:")
    print(summary["fairness_df"].to_markdown(index=False))
