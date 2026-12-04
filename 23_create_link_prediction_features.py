import pandas as pd
import networkx as nx
import numpy as np
import os
import time

start_time = time.time()

print("=" * 70)
print("CREATING GRAPH LINK-PREDICTION FEATURES")
print("=" * 70)

# ---------------------------------------------------------
# 1. Load training positive interactions
# ---------------------------------------------------------
print("\n[1/5] Loading training positive interactions...")

train_pairs = pd.read_csv(
    "data/processed/ml_data/train_pairs.csv"
)

train_positive = train_pairs[train_pairs["Label"] == 1][
    ["Source", "Target"]
]

print(f"Training positive edges: {len(train_positive):,}")

# ---------------------------------------------------------
# 2. Build training graph
# ---------------------------------------------------------
print("\n[2/5] Building training graph...")

G = nx.Graph()

G.add_edges_from(
    train_positive.itertuples(index=False, name=None)
)

print(f"Nodes: {G.number_of_nodes():,}")
print(f"Edges: {G.number_of_edges():,}")

# ---------------------------------------------------------
# 3. Load existing ML features
# ---------------------------------------------------------
print("\n[3/5] Loading existing ML features...")

train_ml = pd.read_csv(
    "data/processed/ml_data/train_ml_features.csv"
)

test_ml = pd.read_csv(
    "data/processed/ml_data/test_ml_features.csv"
)

print(f"Train samples: {len(train_ml):,}")
print(f"Test samples : {len(test_ml):,}")

# Need the corresponding protein pairs
train_pairs = train_pairs.reset_index(drop=True)

test_pairs = pd.read_csv(
    "data/processed/ml_data/test_pairs.csv"
).reset_index(drop=True)

# ---------------------------------------------------------
# 4. Efficient graph feature calculation
# ---------------------------------------------------------
def calculate_graph_features(G, pairs, name):

    print(f"\nCalculating graph features for {name}...")

    results = []

    total = len(pairs)

    # Precompute degrees
    degrees = dict(G.degree())

    for i, (source, target) in enumerate(
        zip(pairs["Source"], pairs["Target"])
    ):

        # If either protein isn't present
        # in the training graph
        if source not in G or target not in G:

            common = 0
            jaccard = 0.0
            adamic = 0.0
            resource = 0.0

        else:

            neighbors_a = set(G.neighbors(source))
            neighbors_b = set(G.neighbors(target))

            intersection = neighbors_a & neighbors_b
            union = neighbors_a | neighbors_b

            # Common Neighbors
            common = len(intersection)

            # Jaccard Coefficient
            if len(union) > 0:
                jaccard = len(intersection) / len(union)
            else:
                jaccard = 0.0

            # Adamic-Adar
            adamic = 0.0

            for node in intersection:
                degree = degrees.get(node, 0)

                if degree > 1:
                    adamic += 1.0 / np.log(degree)

            # Resource Allocation
            resource = 0.0

            for node in intersection:
                degree = degrees.get(node, 0)

                if degree > 0:
                    resource += 1.0 / degree

        # Preferential Attachment
        degree_a = degrees.get(source, 0)
        degree_b = degrees.get(target, 0)

        preferential_attachment = degree_a * degree_b

        results.append([
            common,
            jaccard,
            adamic,
            resource,
            preferential_attachment
        ])

        # Progress every 100,000 pairs
        if (i + 1) % 100000 == 0:
            elapsed = time.time() - start_time

            print(
                f"  {i + 1:,}/{total:,} "
                f"({(i + 1) / total * 100:.1f}%) "
                f"| elapsed: {elapsed:.1f}s"
            )

    return pd.DataFrame(
        results,
        columns=[
            "Common_Neighbors",
            "Jaccard",
            "Adamic_Adar",
            "Resource_Allocation",
            "Preferential_Attachment"
        ]
    )


# ---------------------------------------------------------
# TRAIN
# ---------------------------------------------------------
train_graph_features = calculate_graph_features(
    G,
    train_pairs,
    "TRAINING SET"
)

# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------
test_graph_features = calculate_graph_features(
    G,
    test_pairs,
    "TEST SET"
)

# ---------------------------------------------------------
# 5. Combine with existing 19 features
# ---------------------------------------------------------
print("\n[4/5] Combining features...")

train_enhanced = pd.concat(
    [
        train_ml.reset_index(drop=True),
        train_graph_features
    ],
    axis=1
)

test_enhanced = pd.concat(
    [
        test_ml.reset_index(drop=True),
        test_graph_features
    ],
    axis=1
)

print(
    f"Final training shape: {train_enhanced.shape}"
)

print(
    f"Final testing shape : {test_enhanced.shape}"
)

# ---------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------
print("\n[5/5] Running sanity checks...")

feature_columns = [
    "Common_Neighbors",
    "Jaccard",
    "Adamic_Adar",
    "Resource_Allocation",
    "Preferential_Attachment"
]

print("\nNew feature statistics:")
print(
    train_enhanced[feature_columns].describe()
)

missing_train = train_enhanced.isna().sum().sum()
missing_test = test_enhanced.isna().sum().sum()

print(f"\nMissing values - train: {missing_train}")
print(f"Missing values - test : {missing_test}")

inf_train = np.isinf(
    train_enhanced.select_dtypes(include=np.number)
).sum().sum()

inf_test = np.isinf(
    test_enhanced.select_dtypes(include=np.number)
).sum().sum()

print(f"Infinite values - train: {inf_train}")
print(f"Infinite values - test : {inf_test}")

# ---------------------------------------------------------
# Save
# ---------------------------------------------------------
os.makedirs(
    "data/processed/ml_data",
    exist_ok=True
)

train_output = (
    "data/processed/ml_data/"
    "train_graph_enhanced_features.csv"
)

test_output = (
    "data/processed/ml_data/"
    "test_graph_enhanced_features.csv"
)

train_enhanced.to_csv(
    train_output,
    index=False
)

test_enhanced.to_csv(
    test_output,
    index=False
)

elapsed = time.time() - start_time

print("\n" + "=" * 70)
print("GRAPH FEATURE CREATION COMPLETED")
print("=" * 70)

print(f"Training features: {train_output}")
print(f"Testing features : {test_output}")
print(f"Total features   : {len(train_enhanced.columns) - 1}")
print(f"Total time       : {elapsed:.2f} seconds")