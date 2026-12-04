import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis


# ============================================================
# BioGraph-X
# Stage 2.9 — Protein Sequence Features
# ============================================================


INPUT_FILE = "data/processed/node_mapping.csv"

OUTPUT_FILE = "data/processed/protein_sequence_features.csv"


print("Loading protein list...")


proteins = pd.read_csv(INPUT_FILE)


print("Proteins:")
print(len(proteins))


# ------------------------------------------------------------
# Temporary sequence dictionary
# ------------------------------------------------------------
# For the first pipeline test we create a structure.
# Real UniProt sequence download will be connected next.


protein_sequences = {

}


features = []


for protein in proteins["Protein"]:

    if protein in protein_sequences:

        sequence = protein_sequences[protein]

        analysis = ProteinAnalysis(sequence)


        row = {

            "Protein": protein,

            "Sequence_Length":
                len(sequence),

            "A_Percentage":
                sequence.count("A") / len(sequence),

            "C_Percentage":
                sequence.count("C") / len(sequence),

            "G_Percentage":
                sequence.count("G") / len(sequence),

            "Hydrophobic_Percentage":
                sum(
                    sequence.count(x)
                    for x in "AILMFWVY"
                ) / len(sequence),

            "Charged_Percentage":
                sum(
                    sequence.count(x)
                    for x in "DEKR"
                ) / len(sequence)

        }


    else:

        row = {

            "Protein": protein,

            "Sequence_Length": None,

            "A_Percentage": None,

            "C_Percentage": None,

            "G_Percentage": None,

            "Hydrophobic_Percentage": None,

            "Charged_Percentage": None

        }


    features.append(row)



feature_df = pd.DataFrame(features)


feature_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n================================")
print("Sequence feature file created!")
print("Saved:")
print(OUTPUT_FILE)
print("================================")