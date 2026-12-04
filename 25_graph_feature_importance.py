import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import os

print("=" * 70)
print("GRAPH-ENHANCED FEATURE IMPORTANCE")
print("=" * 70)

# ---------------------------------------------------------
# 1. Load trained model
# ---------------------------------------------------------
print("\nLoading trained Graph-Enhanced LightGBM...")

model = lgb.Booster(
    model_file="models/lightgbm_graph_enhanced_model.txt"
)

# ---------------------------------------------------------
# 2. Get feature importance
# ---------------------------------------------------------
feature_names = model.feature_name()

importance = model.feature_importance(
    importance_type="gain"
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
).reset_index(drop=True)

# ---------------------------------------------------------
# 3. Display all features
# ---------------------------------------------------------
print("\nFeature importance:")
print(
    importance_df.to_string(index=False)
)

# ---------------------------------------------------------
# 4. Highlight new graph features
# ---------------------------------------------------------
graph_features = [
    "Common_Neighbors",
    "Jaccard",
    "Adamic_Adar",
    "Resource_Allocation",
    "Preferential_Attachment"
]

print("\n" + "=" * 70)
print("NEW GRAPH LINK-PREDICTION FEATURES")
print("=" * 70)

graph_importance = importance_df[
    importance_df["Feature"].isin(graph_features)
]

print(
    graph_importance.to_string(index=False)
)

# ---------------------------------------------------------
# 5. Save complete importance table
# ---------------------------------------------------------
os.makedirs("results", exist_ok=True)

output_csv = (
    "results/graph_enhanced_feature_importance.csv"
)

importance_df.to_csv(
    output_csv,
    index=False
)

# ---------------------------------------------------------
# 6. Plot top 15 features
# ---------------------------------------------------------
top_n = 15

top_features = importance_df.head(top_n)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.xlabel("Gain Importance")
plt.ylabel("Feature")
plt.title(
    "Top 15 Feature Importances - Graph-Enhanced LightGBM"
)

plt.tight_layout()

plot_path = (
    "results/graph_enhanced_feature_importance.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ---------------------------------------------------------
# 7. Summary
# ---------------------------------------------------------
print("\nSaved:")
print(output_csv)
print(plot_path)

print("\nGraph feature importance analysis completed!")