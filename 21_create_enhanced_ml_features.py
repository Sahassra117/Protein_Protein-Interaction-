import pandas as pd
import numpy as np


# ============================================================
# 1. LOAD ORIGINAL ML FEATURES
# ============================================================

print("Loading original ML feature datasets...")

train_df = pd.read_csv(
    "data/processed/ml_data/train_ml_features.csv"
)

test_df = pd.read_csv(
    "data/processed/ml_data/test_ml_features.csv"
)

print(f"Training rows: {len(train_df):,}")
print(f"Testing rows : {len(test_df):,}")


# ============================================================
# 2. FEATURE ENGINEERING FUNCTION
# ============================================================

def create_enhanced_features(df):

    df = df.copy()

    print("Creating enhanced pairwise features...")

    # --------------------------------------------------------
    # Degree-based features
    # --------------------------------------------------------

    df["Degree_Product"] = (
        df["Degree_A"] * df["Degree_B"]
    )

    df["Degree_Min"] = (
        df[["Degree_A", "Degree_B"]].min(axis=1)
    )

    df["Degree_Max"] = (
        df[["Degree_A", "Degree_B"]].max(axis=1)
    )

    # --------------------------------------------------------
    # PageRank-based features
    # --------------------------------------------------------

    df["PageRank_Product"] = (
        df["PageRank_A"] * df["PageRank_B"]
    )

    df["PageRank_Min"] = (
        df[["PageRank_A", "PageRank_B"]].min(axis=1)
    )

    df["PageRank_Max"] = (
        df[["PageRank_A", "PageRank_B"]].max(axis=1)
    )

    # --------------------------------------------------------
    # Clustering-based features
    # --------------------------------------------------------

    df["Clustering_Product"] = (
        df["Clustering_A"] * df["Clustering_B"]
    )

    df["Clustering_Min"] = (
        df[["Clustering_A", "Clustering_B"]].min(axis=1)
    )

    df["Clustering_Max"] = (
        df[["Clustering_A", "Clustering_B"]].max(axis=1)
    )

    # --------------------------------------------------------
    # ESM interaction features
    # --------------------------------------------------------

    df["ESM_Cosine_x_MeanAbsDiff"] = (
        df["ESM_Cosine_Similarity"]
        * df["ESM_Mean_Abs_Difference"]
    )

    df["ESM_Cosine_x_MeanProduct"] = (
        df["ESM_Cosine_Similarity"]
        * df["ESM_Mean_Product"]
    )

    df["ESM_Distance_x_MeanAbsDiff"] = (
        df["ESM_Euclidean_Distance"]
        * df["ESM_Mean_Abs_Difference"]
    )

    # --------------------------------------------------------
    # Network interaction features
    # --------------------------------------------------------

    df["DegreeSum_x_PageRankSum"] = (
        df["Degree_Sum"]
        * df["PageRank_Sum"]
    )

    df["DegreeSum_x_ClusteringSum"] = (
        df["Degree_Sum"]
        * df["Clustering_Sum"]
    )

    df["PageRankSum_x_ClusteringSum"] = (
        df["PageRank_Sum"]
        * df["Clustering_Sum"]
    )

    # --------------------------------------------------------
    # Normalized difference features
    # --------------------------------------------------------

    df["Degree_Relative_Diff"] = (
        df["Degree_Diff"].abs()
        / (df["Degree_Sum"].abs() + 1e-9)
    )

    df["PageRank_Relative_Diff"] = (
        df["PageRank_Diff"].abs()
        / (df["PageRank_Sum"].abs() + 1e-9)
    )

    df["Clustering_Relative_Diff"] = (
        df["Clustering_Diff"].abs()
        / (df["Clustering_Sum"].abs() + 1e-9)
    )

    return df


# ============================================================
# 3. CREATE ENHANCED DATASETS
# ============================================================

enhanced_train = create_enhanced_features(train_df)

enhanced_test = create_enhanced_features(test_df)


# ============================================================
# 4. CHECK FOR PROBLEMS
# ============================================================

print("\nChecking enhanced datasets...")

feature_columns = [
    col
    for col in enhanced_train.columns
    if col != "Label"
]

print(f"Total features: {len(feature_columns)}")

print(
    f"Training shape: {enhanced_train.shape}"
)

print(
    f"Testing shape : {enhanced_test.shape}"
)

print(
    f"Missing values: "
    f"{enhanced_train[feature_columns].isna().sum().sum()}"
)

print(
    f"Infinite values: "
    f"{np.isinf(
        enhanced_train[feature_columns].to_numpy()
    ).sum()}"
)


# ============================================================
# 5. SAVE
# ============================================================

enhanced_train.to_csv(
    "data/processed/ml_data/train_enhanced_features.csv",
    index=False
)

enhanced_test.to_csv(
    "data/processed/ml_data/test_enhanced_features.csv",
    index=False
)

print("\nEnhanced datasets saved:")
print(
    "data/processed/ml_data/"
    "train_enhanced_features.csv"
)

print(
    "data/processed/ml_data/"
    "test_enhanced_features.csv"
)

print("\nFeature engineering completed successfully!")