import pandas as pd
import networkx as nx


# ============================================================
# BioGraph-X
# Stage 3 — PPI Network Analysis
# ============================================================


INPUT_FILE = "data/processed/biogrid_clean_ppi_edges.csv"


print("Loading clean PPI edges...")


df = pd.read_csv(INPUT_FILE)


print("\nDataset loaded")
print("Number of interactions:", len(df))


# ------------------------------------------------------------
# Build graph
# ------------------------------------------------------------

G = nx.from_pandas_edgelist(
    df,
    source="Protein_A",
    target="Protein_B"
)


print("\n========== Graph Statistics ==========")


# Number of nodes
print("\nNumber of proteins (nodes):")
print(G.number_of_nodes())


# Number of edges
print("\nNumber of interactions (edges):")
print(G.number_of_edges())


# Average degree
average_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()

print("\nAverage protein connectivity:")
print(round(average_degree, 2))


# ------------------------------------------------------------
# Top hub proteins
# ------------------------------------------------------------

degree_dict = dict(G.degree())


top_proteins = sorted(
    degree_dict.items(),
    key=lambda x: x[1],
    reverse=True
)[:10]


print("\nTop 10 hub proteins:")

for protein, degree in top_proteins:
    print(protein, ":", degree)


# ------------------------------------------------------------
# Connected components
# ------------------------------------------------------------

components = nx.number_connected_components(G)

print("\nNumber of connected components:")
print(components)


print("\nStage 3 graph analysis completed!")