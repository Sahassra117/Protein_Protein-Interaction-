import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
import os


# ============================================================
# 1. LOAD DATA
# ============================================================

train_path = "data/processed/ml_data/train_ml_features.csv"
test_path = "data/processed/ml_data/test_ml_features.csv"

print("Loading training data...")
train_df = pd.read_csv(train_path)

print("Loading testing data...")
test_df = pd.read_csv(test_path)

print(f"Training samples: {len(train_df):,}")
print(f"Testing samples:  {len(test_df):,}")


# ============================================================
# 2. DEFINE FEATURE GROUPS
# ============================================================

network_features = [
    "Degree_A",
    "Degree_B",
    "Degree_Diff",
    "Degree_Sum",
    "PageRank_A",
    "PageRank_B",
    "PageRank_Diff",
    "PageRank_Sum",
    "Clustering_A",
    "Clustering_B",
    "Clustering_Diff",
    "Clustering_Sum"
]

esm_features = [
    "ESM_Cosine_Similarity",
    "ESM_Euclidean_Distance",
    "ESM_Mean_Abs_Difference",
    "ESM_Std_Difference",
    "ESM_Max_Difference",
    "ESM_Min_Difference",
    "ESM_Mean_Product"
]

all_features = network_features + esm_features

target = "Label"


# ============================================================
# 3. PREPARE TRAIN / TEST LABELS
# ============================================================

y_train = train_df[target]
y_test = test_df[target]


# ============================================================
# 4. FUNCTION TO TRAIN AND EVALUATE
# ============================================================

def train_and_evaluate(name, features):

    print("\n" + "=" * 70)
    print(f"MODEL: {name}")
    print("=" * 70)

    X_train = train_df[features]
    X_test = test_df[features]

    print(f"Number of features: {len(features)}")
    print(f"Training shape: {X_train.shape}")
    print(f"Testing shape:  {X_test.shape}")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[
            lgb.early_stopping(50, verbose=False)
        ]
    )

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print(f"\nBest iteration: {model.best_iteration_}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")

    return {
        "Model": name,
        "Features": len(features),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Best_Iteration": model.best_iteration_
    }


# ============================================================
# 5. RUN ABLATION STUDIES
# ============================================================

results = []

# Model 1: Network only
results.append(
    train_and_evaluate(
        "Network Only",
        network_features
    )
)

# Model 2: ESM only
results.append(
    train_and_evaluate(
        "ESM Only",
        esm_features
    )
)

# Model 3: Network + ESM
results.append(
    train_and_evaluate(
        "Network + ESM",
        all_features
    )
)


# ============================================================
# 6. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

output_path = "results/ablation_results.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("ABLATION STUDY RESULTS")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print(output_path)