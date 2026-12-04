import pandas as pd
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import os


# ============================================================
# 1. LOAD MODEL
# ============================================================

model_path = "models/lightgbm_ppi_model.txt"

print("Loading LightGBM model...")
model = lgb.Booster(model_file=model_path)

print("Model loaded successfully.")


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

test_path = "data/processed/ml_data/test_ml_features.csv"

print("Loading test data...")
test_df = pd.read_csv(test_path)

print(f"Test samples: {len(test_df):,}")


# ============================================================
# 3. DEFINE FEATURES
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

features = network_features + esm_features


# ============================================================
# 4. SAMPLE DATA FOR SHAP
# ============================================================

# SHAP interpretation does not require the entire test set.
# Use a fixed random sample for reproducibility.

sample_size = min(10000, len(test_df))

shap_df = test_df.sample(
    n=sample_size,
    random_state=42
)

X_shap = shap_df[features]

print(f"\nSHAP samples: {len(X_shap):,}")
print(f"Features: {len(features)}")


# ============================================================
# 5. CREATE SHAP EXPLAINER
# ============================================================

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_shap)

# For binary LightGBM models, SHAP can return either:
# - a single matrix
# - or a list of matrices depending on SHAP version

if isinstance(shap_values, list):
    shap_values = shap_values[1]


# ============================================================
# 6. CALCULATE MEAN ABSOLUTE SHAP VALUES
# ============================================================

mean_abs_shap = abs(shap_values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": features,
    "Mean_Absolute_SHAP": mean_abs_shap
})

shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 7. FEATURE TYPE
# ============================================================

shap_importance["Feature_Type"] = shap_importance["Feature"].apply(
    lambda x: "Network" if x in network_features else "ESM"
)


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SHAP FEATURE IMPORTANCE")
print("=" * 70)

print(
    shap_importance.to_string(index=False)
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

os.makedirs("results", exist_ok=True)

output_path = "results/shap_feature_importance.csv"

shap_importance.to_csv(
    output_path,
    index=False
)

print("\nSHAP importance saved to:")
print(output_path)


# ============================================================
# 10. SHAP BAR PLOT
# ============================================================

print("\nCreating SHAP bar plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_shap,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance for PPI Prediction")

plt.tight_layout()

bar_path = "results/shap_feature_importance.png"

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Bar plot saved to:")
print(bar_path)


# ============================================================
# 11. SHAP BEESWARM PLOT
# ============================================================

print("\nCreating SHAP beeswarm plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_shap,
    show=False
)

plt.title("SHAP Summary Plot for PPI Prediction")

plt.tight_layout()

beeswarm_path = "results/shap_summary_plot.png"

plt.savefig(
    beeswarm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Beeswarm plot saved to:")
print(beeswarm_path)


# ============================================================
# 12. NETWORK VS ESM CONTRIBUTION
# ============================================================

network_shap = shap_importance.loc[
    shap_importance["Feature_Type"] == "Network",
    "Mean_Absolute_SHAP"
].sum()

esm_shap = shap_importance.loc[
    shap_importance["Feature_Type"] == "ESM",
    "Mean_Absolute_SHAP"
].sum()

total_shap = network_shap + esm_shap

print("\n" + "=" * 70)
print("NETWORK VS ESM SHAP CONTRIBUTION")
print("=" * 70)

print(
    f"Network features: "
    f"{network_shap / total_shap * 100:.2f}%"
)

print(
    f"ESM features:     "
    f"{esm_shap / total_shap * 100:.2f}%"
)


# ============================================================
# 13. TOP 10 FEATURES
# ============================================================

print("\n" + "=" * 70)
print("TOP 10 SHAP FEATURES")
print("=" * 70)

for i, row in shap_importance.head(10).iterrows():

    print(
        f"{i + 1:2d}. "
        f"{row['Feature']:<35} "
        f"{row['Mean_Absolute_SHAP']:.6f}"
    )


print("\nSHAP analysis completed successfully.")