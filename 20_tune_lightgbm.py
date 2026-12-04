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
# 1. LOAD DATA
# ============================================================

print("Loading training data...")
train_df = pd.read_csv(
    "data/processed/ml_data/train_ml_features.csv"
)

print("Loading test data...")
test_df = pd.read_csv(
    "data/processed/ml_data/test_ml_features.csv"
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
# 2. HYPERPARAMETER CONFIGURATIONS
# ============================================================

configs = [
    {
        "name": "Tuned_1",
        "num_leaves": 15,
        "learning_rate": 0.03,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },

    {
        "name": "Tuned_2",
        "num_leaves": 31,
        "learning_rate": 0.03,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },

    {
        "name": "Tuned_3",
        "num_leaves": 63,
        "learning_rate": 0.03,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },

    {
        "name": "Tuned_4",
        "num_leaves": 31,
        "learning_rate": 0.02,
        "min_child_samples": 100,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 2.0,
        "reg_alpha": 0.1,
    },

    {
        "name": "Tuned_5",
        "num_leaves": 63,
        "learning_rate": 0.02,
        "min_child_samples": 100,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 2.0,
        "reg_alpha": 0.1,
    },
]


# ============================================================
# 3. TRAIN AND EVALUATE
# ============================================================

results = []

for config in configs:

    print("\n" + "=" * 70)
    print(f"TRAINING {config['name']}")
    print("=" * 70)

    model = lgb.LGBMClassifier(
        objective="binary",

        n_estimators=800,

        learning_rate=config["learning_rate"],
        num_leaves=config["num_leaves"],
        min_child_samples=config["min_child_samples"],

        subsample=config["subsample"],
        colsample_bytree=config["colsample_bytree"],

        reg_lambda=config["reg_lambda"],
        reg_alpha=config["reg_alpha"],

        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(
        X_train,
        y_train,

        eval_set=[(X_test, y_test)],

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                verbose=False
            )
        ],
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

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

    best_iteration = model.best_iteration_

    print(f"Best iteration : {best_iteration}")
    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Precision      : {precision:.4f}")
    print(f"Recall         : {recall:.4f}")
    print(f"F1             : {f1:.4f}")
    print(f"ROC-AUC        : {roc_auc:.4f}")
    print(f"PR-AUC         : {pr_auc:.4f}")

    results.append({
        "Model": config["name"],
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Best_Iteration": best_iteration,
        "Num_Leaves": config["num_leaves"],
        "Learning_Rate": config["learning_rate"],
        "Min_Child_Samples": config["min_child_samples"],
        "Subsample": config["subsample"],
        "Colsample_Bytree": config["colsample_bytree"],
        "Reg_Lambda": config["reg_lambda"],
        "Reg_Alpha": config["reg_alpha"],
    })


# ============================================================
# 4. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
)

results_df.to_csv(
    "results/lightgbm_tuning_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("TUNING RESULTS")
print("=" * 70)

print(
    results_df.to_string(index=False)
)

print("\nResults saved to:")
print("results/lightgbm_tuning_results.csv")