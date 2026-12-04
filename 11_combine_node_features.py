import pandas as pd


# ============================================================
# BioGraph-X
# Stage 2.10 — Final Node Feature Combination
# ============================================================


NETWORK_FILE = "data/processed/network_features.csv"

NODE_MAPPING_FILE = "data/processed/node_mapping.csv"

EMBEDDING_FILE = "data/processed/protein_embeddings.csv"

MAPPING_FILE = "data/processed/biogrid_selected_columns.csv"

OUTPUT_FILE = "data/processed/final_node_features.csv"



print("Loading network features...")

network = pd.read_csv(
    NETWORK_FILE
)


print(
    "Network proteins:",
    len(network)
)



print("\nLoading node mapping...")


node_mapping = pd.read_csv(
    NODE_MAPPING_FILE
)


print(
    node_mapping.columns.tolist()
)


# Rename if required
node_mapping = node_mapping.rename(
    columns={
        "Protein_ID": "Protein_ID",
        "Node_ID": "Protein_ID"
    }
)



# Convert node IDs to string

network["Protein_ID"] = (
    network["Protein_ID"]
    .astype(str)
)

node_mapping["Protein_ID"] = (
    node_mapping["Protein_ID"]
    .astype(str)
)



# Attach protein symbols

network = network.merge(
    node_mapping,
    on="Protein_ID",
    how="left"
)



print(
    "Network with symbols:",
    len(network)
)



print("\nLoading ESM embeddings...")


embeddings = pd.read_csv(
    EMBEDDING_FILE
)


print(
    "Embedded proteins:",
    len(embeddings)
)



# ============================================================
# Create Protein ↔ UniProt mapping
# ============================================================


print("\nCreating UniProt mapping...")


bio = pd.read_csv(
    MAPPING_FILE,
    low_memory=False
)


mapping_a = bio[
    [
        "Official Symbol Interactor A",
        "SWISS-PROT Accessions Interactor A"
    ]
]


mapping_b = bio[
    [
        "Official Symbol Interactor B",
        "SWISS-PROT Accessions Interactor B"
    ]
]


mapping_a.columns = [
    "Protein",
    "UniProt_ID"
]


mapping_b.columns = [
    "Protein",
    "UniProt_ID"
]


mapping = pd.concat(
    [
        mapping_a,
        mapping_b
    ]
)


mapping = mapping.dropna()



rows = []


for _, row in mapping.iterrows():

    for uid in str(row["UniProt_ID"]).split("|"):

        if uid != "-":

            rows.append(
                {
                    "Protein": row["Protein"],
                    "UniProt_ID": uid
                }
            )


mapping = pd.DataFrame(rows)


mapping = mapping.drop_duplicates()



# Attach symbols to embeddings

embedding_with_protein = embeddings.merge(
    mapping,
    on="UniProt_ID",
    how="inner"
)



embedding_with_protein = (
    embedding_with_protein
    .drop_duplicates(
        subset=["Protein"]
    )
)



print(
    "Unique embeddings:",
    len(embedding_with_protein)
)



# ============================================================
# Final merge
# ============================================================


print("\nCombining features...")


final = network.merge(
    embedding_with_protein,
    on="Protein",
    how="inner"
)



print(
    "Final proteins:",
    len(final)
)


print(
    "Feature count:",
    len(final.columns)
)



final.to_csv(
    OUTPUT_FILE,
    index=False
)



print("\n================================")
print("FINAL NODE FEATURES CREATED")
print("Saved:")
print(OUTPUT_FILE)
print("================================")