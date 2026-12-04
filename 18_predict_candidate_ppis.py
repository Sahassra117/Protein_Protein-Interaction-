import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics.pairwise import cosine_similarity
import os


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = "models/lightgbm_ppi_model.txt"

print("Loading trained LightGBM model...")
model = lgb.Booster(model_file=MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 2. LOAD NODE FEATURES
# ============================================================

NODE_PATH = "data/processed/final_node_features.csv"

print("\nLoading protein features...")
node_df = pd.read_csv(NODE_PATH)

print(f"Proteins with complete features: {len(node_df):,}")


# ============================================================
# 3. LOAD KNOWN PPI EDGES
# ============================================================

EDGE_PATH = "data/processed/graph_edges.csv"

print("\nLoading known PPI interactions...")
edges_df = pd.read_csv(EDGE_PATH)

print(f"Known interactions: {len(edges_df):,}")


# ============================================================
# 4. CREATE SET OF KNOWN INTERACTIONS
# ============================================================

known_pairs = set()

for source, target in zip(
    edges_df["Source"],
    edges_df["Target"]
):

    pair = tuple(sorted((int(source), int(target))))
    known_pairs.add(pair)

print(f"Unique known pairs: {len(known_pairs):,}")


# ============================================================
# 5. LOAD TRAINING NETWORK FEATURES
# ============================================================

NETWORK_PATH = "data/processed/ml_data/train_network_features.csv"

print("\nLoading training network features...")
network_df = pd.read_csv(NETWORK_PATH)

print(f"Network feature rows: {len(network_df):,}")


# ============================================================
# 6. PREPARE NETWORK FEATURE LOOKUP
# ============================================================

network_df = network_df.set_index("Protein_ID")


# ============================================================
# 7. PREPARE ESM FEATURE LOOKUP
# ============================================================

esm_columns = [
    f"ESM_{i}"
    for i in range(320)
]

node_df = node_df.set_index("Protein_ID")


# ============================================================
# 8. SELECT CANDIDATE PROTEINS
# ============================================================

# Use proteins for which both network and ESM features exist.

available_proteins = list(
    set(node_df.index)
    & set(network_df.index)
)

print(
    f"\nProteins available for candidate generation: "
    f"{len(available_proteins):,}"
)


# ============================================================
# 9. RANDOM CANDIDATE GENERATION
# ============================================================

# We generate a manageable number of random protein pairs.
# Known interactions are excluded.

RANDOM_SEED = 42
NUM_CANDIDATES = 50000

rng = np.random.default_rng(RANDOM_SEED)

candidate_pairs = set()

print("\nGenerating candidate pairs...")

while len(candidate_pairs) < NUM_CANDIDATES:

    a, b = rng.choice(
        available_proteins,
        size=2,
        replace=False
    )

    pair = tuple(sorted((int(a), int(b))))

    if pair in known_pairs:
        continue

    candidate_pairs.add(pair)


print(
    f"Candidate pairs generated: "
    f"{len(candidate_pairs):,}"
)


# ============================================================
# 10. CREATE PAIR FEATURES
# ============================================================

network_features = [
    "Degree",
    "PageRank",
    "Clustering"
]

candidate_features = []

print("\nCreating candidate pair features...")

for protein_a, protein_b in candidate_pairs:

    # ----------------------------
    # Network features
    # ----------------------------

    net_a = network_df.loc[protein_a]
    net_b = network_df.loc[protein_b]

    degree_a = net_a["Degree"]
    degree_b = net_b["Degree"]

    pagerank_a = net_a["PageRank"]
    pagerank_b = net_b["PageRank"]

    clustering_a = net_a["Clustering"]
    clustering_b = net_b["Clustering"]

    # ----------------------------
    # ESM features
    # ----------------------------

    esm_a = node_df.loc[protein_a][esm_columns].values.astype(float)
    esm_b = node_df.loc[protein_b][esm_columns].values.astype(float)

    # Cosine similarity
    cosine_sim = cosine_similarity(
        esm_a.reshape(1, -1),
        esm_b.reshape(1, -1)
    )[0, 0]

    # Euclidean distance
    euclidean_distance = np.linalg.norm(
        esm_a - esm_b
    )

    # Absolute difference
    abs_diff = np.abs(esm_a - esm_b)

    mean_abs_difference = abs_diff.mean()
    std_difference = abs_diff.std()
    max_difference = abs_diff.max()
    min_difference = abs_diff.min()

    # Element-wise product
    mean_product = np.mean(
        esm_a * esm_b
    )

    candidate_features.append({
        "Protein_A": protein_a,
        "Protein_B": protein_b,

        "Degree_A": degree_a,
        "Degree_B": degree_b,
        "Degree_Diff": abs(degree_a - degree_b),
        "Degree_Sum": degree_a + degree_b,

        "PageRank_A": pagerank_a,
        "PageRank_B": pagerank_b,
        "PageRank_Diff": abs(pagerank_a - pagerank_b),
        "PageRank_Sum": pagerank_a + pagerank_b,

        "Clustering_A": clustering_a,
        "Clustering_B": clustering_b,
        "Clustering_Diff": abs(
            clustering_a - clustering_b
        ),
        "Clustering_Sum": (
            clustering_a + clustering_b
        ),

        "ESM_Cosine_Similarity": cosine_sim,
        "ESM_Euclidean_Distance": euclidean_distance,
        "ESM_Mean_Abs_Difference": mean_abs_difference,
        "ESM_Std_Difference": std_difference,
        "ESM_Max_Difference": max_difference,
        "ESM_Min_Difference": min_difference,
        "ESM_Mean_Product": mean_product
    })


candidate_df = pd.DataFrame(candidate_features)

print(
    f"Candidate feature table: "
    f"{candidate_df.shape}"
)


# ============================================================
# 11. DEFINE MODEL FEATURES
# ============================================================

model_features = [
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
# 12. PREDICT INTERACTION PROBABILITIES
# ============================================================

print("\nPredicting candidate interaction probabilities...")

candidate_df["Interaction_Probability"] = model.predict(
    candidate_df[model_features]
)


# ============================================================
# 13. SORT BY PREDICTED PROBABILITY
# ============================================================

candidate_df = candidate_df.sort_values(
    by="Interaction_Probability",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 14. SAVE ALL CANDIDATES
# ============================================================

os.makedirs("results", exist_ok=True)

all_candidates_path = (
    "results/candidate_ppi_predictions.csv"
)

candidate_df.to_csv(
    all_candidates_path,
    index=False
)

print("\nAll candidate predictions saved to:")
print(all_candidates_path)


# ============================================================
# 15. SAVE TOP 100
# ============================================================

top100 = candidate_df.head(100)

top100_path = (
    "results/top100_candidate_ppis.csv"
)

top100.to_csv(
    top100_path,
    index=False
)

print("\nTop 100 candidate interactions saved to:")
print(top100_path)


# ============================================================
# 16. DISPLAY TOP 20
# ============================================================

print("\n" + "=" * 80)
print("TOP 20 PREDICTED CANDIDATE PPIs")
print("=" * 80)

print(
    top100[
        [
            "Protein_A",
            "Protein_B",
            "Interaction_Probability"
        ]
    ].head(20).to_string(index=False)
)


print("\n" + "=" * 80)
print("CANDIDATE PPI PREDICTION COMPLETED")
print("=" * 80)