import pandas as pd
import lightgbm as lgb
import numpy as np
import os

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


# ============================================================
# 1. LOAD MODEL
# ============================================================

MODEL_PATH = "models/lightgbm_ppi_model.txt"

print("Loading trained LightGBM model...")
model = lgb.Booster(model_file=MODEL_PATH)


# ============================================================
# 2. LOAD TEST FEATURES
# ============================================================

TEST_PATH = "data/processed/ml_data/test_ml_features.csv"

print("Loading test data...")
test_df = pd.read_csv(TEST_PATH)

print(f"Test pairs: {len(test_df):,}")


# ============================================================
# 3. MODEL FEATURES
# ============================================================

features = [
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
    "Clustering_Sum",

    "ESM_Cosine_Similarity",
    "ESM_Euclidean_Distance",
    "ESM_Mean_Abs_Difference",
    "ESM_Std_Difference",
    "ESM_Max_Difference",
    "ESM_Min_Difference",
    "ESM_Mean_Product"
]


# ============================================================
# 4. PREDICT TEST PAIRS
# ============================================================

print("\nPredicting held-out test interactions...")

test_df["Predicted_Probability"] = model.predict(
    test_df[features]
)


# ============================================================
# 5. OVERALL METRICS
# ============================================================

y_true = test_df["Label"]
y_score = test_df["Predicted_Probability"]

roc_auc = roc_auc_score(
    y_true,
    y_score
)

pr_auc = average_precision_score(
    y_true,
    y_score
)

print("\n" + "=" * 70)
print("RETROSPECTIVE VALIDATION")
print("=" * 70)

print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC : {pr_auc:.4f}")


# ============================================================
# 6. SORT TEST PAIRS
# ============================================================

ranked = test_df.sort_values(
    by="Predicted_Probability",
    ascending=False
).reset_index(drop=True)

ranked["Rank"] = np.arange(
    1,
    len(ranked) + 1
)


# ============================================================
# 7. PRECISION@K AND RECALL@K
# ============================================================

ks = [100, 500, 1000, 5000]

results = []

total_positive = y_true.sum()

for k in ks:

    top_k = ranked.head(k)

    true_positives = top_k["Label"].sum()

    precision_at_k = (
        true_positives / k
    )

    recall_at_k = (
        true_positives / total_positive
    )

    results.append({
        "K": k,
        "True_Positive": int(true_positives),
        "Precision_at_K": precision_at_k,
        "Recall_at_K": recall_at_k
    })


ranking_results = pd.DataFrame(results)


# ============================================================
# 8. DISPLAY RANKING RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TOP-K RANKING PERFORMANCE")
print("=" * 70)

print(
    ranking_results.to_string(
        index=False,
        formatters={
            "Precision_at_K": "{:.4f}".format,
            "Recall_at_K": "{:.4f}".format
        }
    )
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

os.makedirs("results", exist_ok=True)

ranking_results.to_csv(
    "results/candidate_ranking_validation.csv",
    index=False
)

ranked.head(10000).to_csv(
    "results/ranked_test_pairs.csv",
    index=False
)


# ============================================================
# 10. TOP 20 HELD-OUT INTERACTIONS
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 RANKED HELD-OUT TEST PAIRS")
print("=" * 70)

# Add original protein/node pair information
test_pairs = pd.read_csv(
    "data/processed/ml_data/test_pairs.csv"
)

ranked["Source"] = test_pairs["Source"].values
ranked["Target"] = test_pairs["Target"].values

print(
    ranked[
        [
            "Source",
            "Target",
            "Label",
            "Predicted_Probability",
            "Rank"
        ]
    ].head(20).to_string(index=False)
)


print("\nResults saved to:")
print("results/candidate_ranking_validation.csv")
print("results/ranked_test_pairs.csv")

print("\nRetrospective validation completed successfully.")