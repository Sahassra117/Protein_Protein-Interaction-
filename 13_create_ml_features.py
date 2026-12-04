import os
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = "data/processed"
ML_DIR = os.path.join(BASE_DIR, "ml_data")

FEATURE_FILE = os.path.join(
    BASE_DIR,
    "final_node_features.csv"
)

TRAIN_PAIRS_FILE = os.path.join(
    ML_DIR,
    "train_pairs.csv"
)

TEST_PAIRS_FILE = os.path.join(
    ML_DIR,
    "test_pairs.csv"
)

TRAIN_NETWORK_FILE = os.path.join(
    ML_DIR,
    "train_network_features.csv"
)

TRAIN_OUTPUT = os.path.join(
    ML_DIR,
    "train_ml_features.csv"
)

TEST_OUTPUT = os.path.join(
    ML_DIR,
    "test_ml_features.csv"
)

# Process pairs in chunks so memory usage stays reasonable
CHUNK_SIZE = 10000


# ============================================================
# 1. LOAD PROTEIN FEATURES
# ============================================================

print("\n" + "=" * 60)
print("LOADING PROTEIN FEATURES")
print("=" * 60)

features = pd.read_csv(FEATURE_FILE)

print(f"Protein feature rows: {len(features):,}")
print(f"Total columns: {len(features.columns):,}")


# ============================================================
# 2. IDENTIFY ESM FEATURES
# ============================================================

esm_columns = [
    col for col in features.columns
    if col.startswith("ESM_")
]

print(f"ESM features: {len(esm_columns)}")


# ============================================================
# 3. CREATE FEATURE LOOKUP
# ============================================================

features = features.set_index("Protein_ID")

# Keep only the numerical information needed
network_columns = [
    "Degree",
    "PageRank",
    "Clustering"
]

required_columns = network_columns + esm_columns

feature_matrix = features[required_columns]

print(f"Numerical features loaded: {len(required_columns):,}")


# ============================================================
# 4. LOAD TRAINING NETWORK FEATURES
# ============================================================

print("\nLoading training network features...")

train_network = pd.read_csv(TRAIN_NETWORK_FILE)

train_network = train_network.set_index("Protein_ID")

print(
    f"Training-network proteins: "
    f"{len(train_network):,}"
)


# ============================================================
# 5. FUNCTION TO CREATE PAIR FEATURES
# ============================================================

def create_pair_features(pair_df, use_training_network=False):

    source_ids = pair_df["Source"].to_numpy()
    target_ids = pair_df["Target"].to_numpy()

    labels = pair_df["Label"].to_numpy()

    # --------------------------------------------------------
    # ESM EMBEDDINGS
    # --------------------------------------------------------

    source_esm = features.loc[
        source_ids,
        esm_columns
    ].to_numpy(dtype=np.float32)

    target_esm = features.loc[
        target_ids,
        esm_columns
    ].to_numpy(dtype=np.float32)

    # --------------------------------------------------------
    # ESM DIFFERENCE
    # --------------------------------------------------------

    difference = np.abs(
        source_esm - target_esm
    )

    # --------------------------------------------------------
    # COSINE SIMILARITY
    # --------------------------------------------------------

    source_norm = np.linalg.norm(
        source_esm,
        axis=1
    )

    target_norm = np.linalg.norm(
        target_esm,
        axis=1
    )

    dot_product = np.sum(
        source_esm * target_esm,
        axis=1
    )

    denominator = (
        source_norm * target_norm
    )

    denominator[
        denominator == 0
    ] = 1e-8

    cosine_similarity = (
        dot_product / denominator
    )

    # --------------------------------------------------------
    # EUCLIDEAN DISTANCE
    # --------------------------------------------------------

    euclidean_distance = np.linalg.norm(
        source_esm - target_esm,
        axis=1
    )

    # --------------------------------------------------------
    # SUMMARY STATISTICS OF ESM DIFFERENCE
    # --------------------------------------------------------

    mean_abs_difference = difference.mean(axis=1)

    std_difference = difference.std(axis=1)

    max_difference = difference.max(axis=1)

    min_difference = difference.min(axis=1)

    mean_product = (
        source_esm * target_esm
    ).mean(axis=1)

    # --------------------------------------------------------
    # NETWORK FEATURES
    # --------------------------------------------------------

    if use_training_network:

        source_net = train_network.reindex(
            source_ids
        )

        target_net = train_network.reindex(
            target_ids
        )

        source_degree = (
            source_net["Degree"]
            .fillna(0)
            .to_numpy()
        )

        target_degree = (
            target_net["Degree"]
            .fillna(0)
            .to_numpy()
        )

        source_pagerank = (
            source_net["PageRank"]
            .fillna(0)
            .to_numpy()
        )

        target_pagerank = (
            target_net["PageRank"]
            .fillna(0)
            .to_numpy()
        )

        source_clustering = (
            source_net["Clustering"]
            .fillna(0)
            .to_numpy()
        )

        target_clustering = (
            target_net["Clustering"]
            .fillna(0)
            .to_numpy()
        )

    else:

        source_net = features.reindex(
            source_ids
        )

        target_net = features.reindex(
            target_ids
        )

        source_degree = (
            source_net["Degree"]
            .to_numpy()
        )

        target_degree = (
            target_net["Degree"]
            .to_numpy()
        )

        source_pagerank = (
            source_net["PageRank"]
            .to_numpy()
        )

        target_pagerank = (
            target_net["PageRank"]
            .to_numpy()
        )

        source_clustering = (
            source_net["Clustering"]
            .to_numpy()
        )

        target_clustering = (
            target_net["Clustering"]
            .to_numpy()
        )

    # --------------------------------------------------------
    # CONSTRUCT FINAL PAIR FEATURE TABLE
    # --------------------------------------------------------

    result = pd.DataFrame({
        "Degree_A": source_degree,
        "Degree_B": target_degree,
        "Degree_Diff": np.abs(
            source_degree - target_degree
        ),
        "Degree_Sum":
            source_degree + target_degree,

        "PageRank_A": source_pagerank,
        "PageRank_B": target_pagerank,
        "PageRank_Diff": np.abs(
            source_pagerank - target_pagerank
        ),
        "PageRank_Sum":
            source_pagerank + target_pagerank,

        "Clustering_A": source_clustering,
        "Clustering_B": target_clustering,
        "Clustering_Diff": np.abs(
            source_clustering - target_clustering
        ),
        "Clustering_Sum":
            source_clustering + target_clustering,

        "ESM_Cosine_Similarity":
            cosine_similarity,

        "ESM_Euclidean_Distance":
            euclidean_distance,

        "ESM_Mean_Abs_Difference":
            mean_abs_difference,

        "ESM_Std_Difference":
            std_difference,

        "ESM_Max_Difference":
            max_difference,

        "ESM_Min_Difference":
            min_difference,

        "ESM_Mean_Product":
            mean_product,

        "Label": labels
    })

    return result


# ============================================================
# 6. PROCESS DATASET IN CHUNKS
# ============================================================

def process_dataset(input_file, output_file, use_training_network):

    print("\n" + "=" * 60)
    print(f"PROCESSING: {input_file}")
    print("=" * 60)

    # Remove existing output if present
    if os.path.exists(output_file):
        os.remove(output_file)

    first_chunk = True

    total_rows = 0

    for chunk in pd.read_csv(
        input_file,
        chunksize=CHUNK_SIZE
    ):

        pair_features = create_pair_features(
            chunk,
            use_training_network
        )

        pair_features.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        total_rows += len(chunk)

        first_chunk = False

        print(
            f"Processed: {total_rows:,} pairs"
        )

    print(
        f"\nSaved: {output_file}"
    )


# ============================================================
# 7. PROCESS TRAINING DATA
# ============================================================

process_dataset(
    TRAIN_PAIRS_FILE,
    TRAIN_OUTPUT,
    use_training_network=True
)


# ============================================================
# 8. PROCESS TEST DATA
# ============================================================

process_dataset(
    TEST_PAIRS_FILE,
    TEST_OUTPUT,
    use_training_network=True
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PAIR FEATURE CREATION COMPLETE")
print("=" * 60)

print("\nCreated:")

print(
    f"  {TRAIN_OUTPUT}"
)

print(
    f"  {TEST_OUTPUT}"
)

print("\nFeatures created:")

print("  Network pair features: 12")
print("  ESM similarity features: 7")
print("  Total ML features: 19")

print("\nReady for:")
print("  LightGBM training")
print("=" * 60)