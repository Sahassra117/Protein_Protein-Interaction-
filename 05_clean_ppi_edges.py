import pandas as pd


# ============================================================
# BioGraph-X
# Stage 2.4 — Clean Physical PPI Edges
# ============================================================


INPUT_FILE = "data/processed/biogrid_physical_ppi.csv"

OUTPUT_FILE = "data/processed/biogrid_clean_ppi_edges.csv"


print("Loading physical PPI dataset...")


df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)


print("\nOriginal rows:")
print(len(df))


# ------------------------------------------------------------
# Step 1: Keep only valid protein pairs
# ------------------------------------------------------------

df = df.dropna(
    subset=[
        "Official Symbol Interactor A",
        "Official Symbol Interactor B"
    ]
)


print("\nAfter removing missing proteins:")
print(len(df))


# ------------------------------------------------------------
# Step 2: Remove self interactions
# ------------------------------------------------------------

df = df[
    df["Official Symbol Interactor A"] !=
    df["Official Symbol Interactor B"]
]


print("\nAfter removing self interactions:")
print(len(df))


# ------------------------------------------------------------
# Step 3: Standardize protein pair order
# ------------------------------------------------------------

df["Protein_A"] = df[
    [
        "Official Symbol Interactor A",
        "Official Symbol Interactor B"
    ]
].min(axis=1)


df["Protein_B"] = df[
    [
        "Official Symbol Interactor A",
        "Official Symbol Interactor B"
    ]
].max(axis=1)


# Keep only graph columns
df_clean = df[
    [
        "Protein_A",
        "Protein_B"
    ]
]


# ------------------------------------------------------------
# Step 4: Remove duplicate edges
# ------------------------------------------------------------

df_clean = df_clean.drop_duplicates()


print("\nAfter removing duplicate interactions:")
print(len(df_clean))


# Save final edge list

df_clean.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved:")
print(OUTPUT_FILE)

print("\nStage 2.4 completed successfully!")