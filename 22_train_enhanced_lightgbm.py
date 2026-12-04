import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# 1. LOAD ENHANCED DATA
# ============================================================

print("Loading enhanced training data...")

train_df = pd.read_csv(
    "data/processed/ml_data/train_enhanced_features.csv"
)

print("Loading enhanced test data...")

test_df = pd.read_csv(
    "data/processed/ml_data/test_enhanced_features.csv"
)

feature_columns = [
    col for col in train_df.columns
    if col != "Label"
]

X_train = train_df[feature_columns]
y_train = train_df["Label"]

X_test = test_df[feature_columns]
y_test = test_df["Label"]

print(f"Training samples: {len(X_train):,}")
print(f"Testing samples : {len(X_test):,}")
print(f"Features        : {len(feature_columns)}")


# ============================================================
# 2. TUNED_5 CONFIGURATION
# ============================================================

print("\nTraining enhanced LightGBM model...")

model = lgb.LGBMClassifier(
    objective="binary",

    n_estimators=800,

    learning_rate=0.02,
    num_leaves=63,
    min_child_samples=100,

    subsample=0.9,
    colsample_bytree=0.9,

    reg_lambda=2.0,
    reg_alpha=0.1,

    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)


# ============================================================
# 3. TRAIN
# ============================================================

model.fit(
    X_train,
    y_train,

    eval_X=X_test,
    eval_y=y_test,

    callbacks=[
        lgb.early_stopping(
            stopping_rounds=50,
            verbose=True
        )
    ],
)


# ============================================================
# 4. PREDICTION
# ============================================================

print("\nGenerating predictions...")

probabilities = model.predict_proba(
    X_test
)[:, 1]

predictions = (
    probabilities >= 0.5
).astype(int)


# ============================================================
# 5. EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions
)

recall = recall_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

pr_auc = average_precision_score(
    y_test,
    probabilities
)


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("ENHANCED LIGHTGBM RESULTS")
print("=" * 70)

print(f"Best iteration : {model.best_iteration_}")
print(f"Accuracy       : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1             : {f1:.4f}")
print(f"ROC-AUC        : {roc_auc:.4f}")
print(f"PR-AUC         : {pr_auc:.4f}")


# ============================================================
# 7. SAVE MODEL
# ============================================================

model.booster_.save_model(
    "models/lightgbm_enhanced_model.txt"
)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC",
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        pr_auc,
    ]
})

results.to_csv(
    "results/enhanced_lightgbm_results.csv",
    index=False
)


# ============================================================
# 9. SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "Label": y_test.values,
    "Predicted_Probability": probabilities,
    "Predicted_Label": predictions,
})

prediction_df.to_csv(
    "results/enhanced_lightgbm_predictions.csv",
    index=False
)


print("\nSaved:")
print("models/lightgbm_enhanced_model.txt")
print("results/enhanced_lightgbm_results.csv")
print("results/enhanced_lightgbm_predictions.csv")

print("\nEnhanced LightGBM training completed successfully!")