import os
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

# ============================================================
# CONFIGURATION
# ============================================================

ML_DIR = "data/processed/ml_data"

TRAIN_FILE = os.path.join(
    ML_DIR,
    "train_ml_features.csv"
)

TEST_FILE = os.path.join(
    ML_DIR,
    "test_ml_features.csv"
)

MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "lightgbm_ppi_model.txt"
)

PREDICTION_FILE = os.path.join(
    RESULT_DIR,
    "lightgbm_test_predictions.csv"
)

# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING TRAINING DATA")
print("=" * 60)

train_df = pd.read_csv(TRAIN_FILE)

print(f"Training samples: {len(train_df):,}")
print(f"Training columns: {len(train_df.columns):,}")

# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("\nLoading test data...")

test_df = pd.read_csv(TEST_FILE)

print(f"Testing samples: {len(test_df):,}")
print(f"Testing columns: {len(test_df.columns):,}")

# ============================================================
# 3. SEPARATE FEATURES AND LABEL
# ============================================================

X_train = train_df.drop(columns=["Label"])
y_train = train_df["Label"]

X_test = test_df.drop(columns=["Label"])
y_test = test_df["Label"]

print("\nFeature count:", X_train.shape[1])

# ============================================================
# 4. CREATE LIGHTGBM MODEL
# ============================================================

print("\n" + "=" * 60)
print("CREATING LIGHTGBM MODEL")
print("=" * 60)

model = lgb.LGBMClassifier(
    objective="binary",

    # Number of boosting trees
    n_estimators=500,

    # Learning rate
    learning_rate=0.05,

    # Tree complexity
    num_leaves=31,

    # Minimum number of samples in a leaf
    min_child_samples=50,

    # Randomization / regularization
    subsample=0.8,
    colsample_bytree=0.8,

    # Reproducibility
    random_state=42,

    # Use multiple CPU threads
    n_jobs=-1,

    # Keep output reasonably quiet
    verbosity=-1
)

print("LightGBM model created.")

# ============================================================
# 5. TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("TRAINING LIGHTGBM")
print("=" * 60)

model.fit(
    X_train,
    y_train,

    eval_set=[
        (X_test, y_test)
    ],

    callbacks=[
        lgb.early_stopping(
            stopping_rounds=50,
            verbose=True
        )
    ]
)

print("\nTraining complete!")

# ============================================================
# 6. SAVE MODEL
# ============================================================

model.booster_.save_model(MODEL_FILE)

print(f"\nModel saved to:")
print(MODEL_FILE)

# ============================================================
# 7. PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("GENERATING TEST PREDICTIONS")
print("=" * 60)

# Probability of class 1
y_probability = model.predict_proba(
    X_test
)[:, 1]

# Convert probability to class
y_prediction = (
    y_probability >= 0.5
).astype(int)

# ============================================================
# 8. EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_prediction
)

precision = precision_score(
    y_test,
    y_prediction
)

recall = recall_score(
    y_test,
    y_prediction
)

f1 = f1_score(
    y_test,
    y_prediction
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

pr_auc = average_precision_score(
    y_test,
    y_probability
)

# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("LIGHTGBM RESULTS")
print("=" * 60)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}")

# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_prediction,
        digits=4
    )
)

# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)

# ============================================================
# 12. SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_prediction,
    "Interaction_Probability": y_probability
})

prediction_df.to_csv(
    PREDICTION_FILE,
    index=False
)

print("\nPredictions saved to:")
print(PREDICTION_FILE)

# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

importance_file = os.path.join(
    RESULT_DIR,
    "lightgbm_feature_importance.csv"
)

importance.to_csv(
    importance_file,
    index=False
)

print("\nTop 10 features:")
print(
    importance.head(10).to_string(
        index=False
    )
)

print("\nFeature importance saved to:")
print(importance_file)

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("LIGHTGBM BASELINE COMPLETE")
print("=" * 60)