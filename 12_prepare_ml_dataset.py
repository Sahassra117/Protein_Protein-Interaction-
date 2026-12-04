import os
import pandas as pd
import networkx as nx
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = "data/processed"
OUTPUT_DIR = os.path.join(BASE_DIR, "ml_data")

os.makedirs(OUTPUT_DIR, exist_ok=True)

LINK_FILE = os.path.join(BASE_DIR, "link_prediction_dataset.csv")
FEATURE_FILE = os.path.join(BASE_DIR, "final_node_features.csv")

# ============================================================
# 1. LOAD PROTEIN FEATURES
# ============================================================

print("\nLoading protein features...")

feature_df = pd.read_csv(
    FEATURE_FILE,
    usecols=["Protein_ID"]
)

feature_ids = set(feature_df["Protein_ID"])

print(f"Proteins with final features: {len(feature_ids):,}")

# ============================================================
# 2. LOAD LINK PREDICTION DATASET
# ============================================================

print("\nLoading link prediction dataset...")

pairs = pd.read_csv(LINK_FILE)

print(f"Total pairs: {len(pairs):,}")

# ============================================================
# 3. KEEP ONLY PAIRS WHERE BOTH PROTEINS HAVE FEATURES
# ============================================================

print("\nFiltering pairs...")

valid_mask = (
    pairs["Source"].isin(feature_ids)
    & pairs["Target"].isin(feature_ids)
)

pairs = pairs[valid_mask].copy()

print(f"Valid pairs: {len(pairs):,}")

print("\nClass distribution:")
print(pairs["Label"].value_counts())

# ============================================================
# 4. SPLIT POSITIVE AND NEGATIVE PAIRS SEPARATELY
# ============================================================

print("\nCreating train/test split...")

positive_pairs = pairs[pairs["Label"] == 1].copy()
negative_pairs = pairs[pairs["Label"] == 0].copy()

print(f"Positive pairs: {len(positive_pairs):,}")
print(f"Negative pairs: {len(negative_pairs):,}")

# 80/20 positive split
positive_train, positive_test = train_test_split(
    positive_pairs,
    test_size=0.20,
    random_state=42
)

# 80/20 negative split
negative_train, negative_test = train_test_split(
    negative_pairs,
    test_size=0.20,
    random_state=42
)

# Combine
train_pairs = pd.concat(
    [positive_train, negative_train],
    ignore_index=True
)

test_pairs = pd.concat(
    [positive_test, negative_test],
    ignore_index=True
)

# Shuffle
train_pairs = train_pairs.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

test_pairs = test_pairs.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ============================================================
# 5. SAVE TRAIN/TEST PAIRS
# ============================================================

train_file = os.path.join(
    OUTPUT_DIR,
    "train_pairs.csv"
)

test_file = os.path.join(
    OUTPUT_DIR,
    "test_pairs.csv"
)

train_pairs.to_csv(
    train_file,
    index=False
)

test_pairs.to_csv(
    test_file,
    index=False
)

print("\nTrain/test split completed.")

print(f"Training pairs: {len(train_pairs):,}")
print(f"Testing pairs:  {len(test_pairs):,}")

print("\nTraining labels:")
print(train_pairs["Label"].value_counts())

print("\nTesting labels:")
print(test_pairs["Label"].value_counts())

# ============================================================
# 6. CREATE TRAINING PPI GRAPH
# ============================================================

print("\nBuilding training PPI graph...")

# IMPORTANT:
# Only known positive interactions from the TRAINING set
# are used to construct the graph.

training_positive = train_pairs[
    train_pairs["Label"] == 1
]

G = nx.Graph()

G.add_edges_from(
    zip(
        training_positive["Source"],
        training_positive["Target"]
    )
)

print(f"Training graph nodes: {G.number_of_nodes():,}")
print(f"Training graph edges: {G.number_of_edges():,}")

# ============================================================
# 7. CALCULATE TRAINING NETWORK FEATURES
# ============================================================

print("\nCalculating Degree...")

degree = dict(G.degree())

print("Calculating PageRank...")

pagerank = nx.pagerank(
    G,
    alpha=0.85
)

print("Calculating Clustering coefficient...")

clustering = nx.clustering(G)

# ============================================================
# 8. CREATE NETWORK FEATURE TABLE
# ============================================================

network_features = pd.DataFrame({
    "Protein_ID": list(G.nodes()),
    "Degree": [
        degree[node]
        for node in G.nodes()
    ],
    "PageRank": [
        pagerank[node]
        for node in G.nodes()
    ],
    "Clustering": [
        clustering[node]
        for node in G.nodes()
    ]
})

network_file = os.path.join(
    OUTPUT_DIR,
    "train_network_features.csv"
)

network_features.to_csv(
    network_file,
    index=False
)

# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ML DATASET PREPARATION COMPLETE")
print("=" * 60)

print(f"\nSaved:")
print(f"  {train_file}")
print(f"  {test_file}")
print(f"  {network_file}")

print("\nTraining graph:")
print(f"  Nodes: {G.number_of_nodes():,}")
print(f"  Edges: {G.number_of_edges():,}")

print("\nReady for:")
print("  Protein-pair feature construction")
print("  LightGBM training")
print("=" * 60)