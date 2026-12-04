import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import os


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

model_path = "models/lightgbm_ppi_model.txt"

print("Loading trained LightGBM model...")
model = lgb.Booster(model_file=model_path)

print("Model loaded successfully.")


# ============================================================
# 2. FEATURE NAMES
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


# ============================================================
# 3. GET FEATURE IMPORTANCE
# ============================================================

importance = model.feature_importance(
    importance_type="gain"
)

importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 4. CALCULATE PERCENTAGE IMPORTANCE
# ============================================================

total_importance = importance_df["Importance"].sum()

importance_df["Importance_Percentage"] = (
    importance_df["Importance"] / total_importance * 100
)


# ============================================================
# 5. IDENTIFY FEATURE TYPE
# ============================================================

importance_df["Feature_Type"] = importance_df["Feature"].apply(
    lambda x: "Network" if x in network_features else "ESM"
)


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

print(
    importance_df.to_string(
        index=False,
        formatters={
            "Importance_Percentage": "{:.2f}%".format
        }
    )
)


# ============================================================
# 7. SAVE FEATURE IMPORTANCE
# ============================================================

os.makedirs("results", exist_ok=True)

output_path = "results/lightgbm_feature_importance_detailed.csv"

importance_df.to_csv(
    output_path,
    index=False
)

print("\nFeature importance saved to:")
print(output_path)


# ============================================================
# 8. NETWORK VS ESM TOTAL IMPORTANCE
# ============================================================

network_total = importance_df.loc[
    importance_df["Feature_Type"] == "Network",
    "Importance_Percentage"
].sum()

esm_total = importance_df.loc[
    importance_df["Feature_Type"] == "ESM",
    "Importance_Percentage"
].sum()

print("\n" + "=" * 70)
print("NETWORK VS ESM IMPORTANCE")
print("=" * 70)

print(f"Network features: {network_total:.2f}%")
print(f"ESM features:     {esm_total:.2f}%")


# ============================================================
# 9. PLOT TOP 10 FEATURES
# ============================================================

top10 = importance_df.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top10["Feature"],
    top10["Importance"]
)

plt.xlabel("LightGBM Gain Importance")
plt.ylabel("Feature")
plt.title("Top 10 Features for PPI Prediction")

plt.tight_layout()

plot_path = "results/lightgbm_top10_feature_importance.png"

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPlot saved to:")
print(plot_path)


# ============================================================
# 10. TOP FEATURES SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TOP 10 FEATURES")
print("=" * 70)

for i, row in importance_df.head(10).iterrows():
    print(
        f"{i + 1:2d}. "
        f"{row['Feature']:<35} "
        f"{row['Importance_Percentage']:.2f}%"
    )