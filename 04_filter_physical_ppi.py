import pandas as pd
import os

# ============================================================
# BioGraph-X
# Stage 2.3 — Filter Physical Protein-Protein Interactions
# ============================================================


INPUT_FILE = "data/processed/biogrid_selected_columns.csv"

OUTPUT_FILE = "data/processed/biogrid_physical_ppi.csv"


print("Loading extracted BioGRID dataset...")


# Read processed dataset
df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)


print("\nOriginal dataset:")
print("Rows:", len(df))


# Filter only physical interactions
physical_df = df[
    df["Experimental System Type"].str.lower() == "physical"
]


print("\nAfter physical interaction filtering:")
print("Rows:", len(physical_df))


# Save result
physical_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved file:")
print(OUTPUT_FILE)


print("\nStage 2.3 completed successfully!")