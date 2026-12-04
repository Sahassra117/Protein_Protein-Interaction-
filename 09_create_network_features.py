import pandas as pd
import networkx as nx


# ============================================================
# BioGraph-X
# Stage 2.8 — Create Network Features
# ============================================================


EDGE_FILE = "data/processed/graph_edges.csv"

OUTPUT_FILE = "data/processed/network_features.csv"


print("Loading graph edges...")


edges = pd.read_csv(EDGE_FILE)


print("Interactions:", len(edges))


# Create graph

G = nx.from_pandas_edgelist(
    edges,
    source="Source",
    target="Target"
)


print("Proteins:", G.number_of_nodes())


# ------------------------------------------------------------
# Calculate features
# ------------------------------------------------------------

print("Calculating degree...")


degree = dict(G.degree())


print("Calculating PageRank...")


pagerank = nx.pagerank(
    G,
    alpha=0.85
)


print("Calculating clustering coefficient...")


clustering = nx.clustering(G)


# ------------------------------------------------------------
# Create feature dataframe
# ------------------------------------------------------------

features = pd.DataFrame(
    {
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
    }
)


features.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n================================")
print("Network features created!")
print("Saved:")
print(OUTPUT_FILE)
print("================================")