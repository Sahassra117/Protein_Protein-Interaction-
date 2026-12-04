# Protein_Protein-Interaction- # BioGraph-X
### Protein–Protein Interaction Prediction Using ESM-2, Graph Features and LightGBM

BioGraph-X is a machine learning project for predicting potential protein–protein interactions (PPIs) using protein network topology, protein sequence representations, and graph-based link prediction features.

The project uses **LightGBM**, a tree-based machine learning model, to perform binary classification of protein pairs.

## Project Overview

Proteins interact with one another to perform important biological functions. Experimental identification of protein–protein interactions can be time-consuming and expensive.

BioGraph-X explores a computational approach to PPI prediction by combining:

- Protein interaction network features
- ESM-2 protein sequence embeddings
- Classical graph link-prediction features
- LightGBM binary classification

## Dataset

The project uses the **BioGRID Homo sapiens protein interaction dataset**.

| Dataset stage | Description |
|---|---|
| Raw dataset | Approximately 1.4 million interaction records |
| Processed interaction network | 1,044,503 unique physical interactions |
| Protein nodes | 27,630 |
| ESM-2 sequences processed | 25,964 |
| Final node feature dataset | 24,638 proteins with complete features |
| Final ML dataset | 1,843,390 protein pairs |

The dataset was cleaned and processed to construct a human protein–protein interaction network.

**Label definition:**
- `1` — Known physical interaction in the selected BioGRID dataset
- `0` — No known interaction in the selected dataset

A negative label does not prove that two proteins cannot interact biologically.

## Methodology

### 1. Data Preprocessing
The BioGRID dataset was filtered to retain physical interactions. Duplicate interactions, self-interactions, and invalid records were handled during preprocessing.

### 2. PPI Network Construction
The processed interaction data was represented as an undirected graph:

- Nodes represent proteins.
- Edges represent known physical interactions.

### 3. Network Feature Extraction
Network topology features were calculated, including:

- Degree
- PageRank
- Clustering coefficient

### 4. Protein Sequence Feature Extraction
Protein sequences were represented using **ESM-2**, a pretrained protein language model.

The extracted embeddings contain 320 dimensions per protein.

### 5. Pairwise Feature Construction
Features were generated for each protein pair using:

- Network-based pair features
- ESM-2 sequence similarity and difference features
- Classical graph link-prediction features

### 6. LightGBM Classification
The final compact model uses **22 pairwise features** to predict whether a protein pair belongs to the interaction class.

The model outputs an interaction-class probability, which can also be used to rank candidate protein pairs.

## Final Model

The final compact model includes:

- 19 original network and ESM-2 pairwise features
- 3 selected graph link-prediction features:
  - Resource Allocation
  - Preferential Attachment
  - Adamic–Adar

The task is formulated as **binary classification**.

## Model Performance

Final compact LightGBM model:

| Metric | Score |
|---|---:|
| Accuracy | 89.14% |
| Precision | 89.66% |
| Recall | 90.72% |
| F1-score | 90.18% |
| ROC-AUC | 95.80% |
| PR-AUC | 96.47% |

These results are from the project's held-out test evaluation.

## Feature Analysis

Feature importance and SHAP analysis were used to examine the contribution of model features.

The analysis highlighted the importance of graph-based features, particularly:

- Resource Allocation
- Preferential Attachment
- Adamic–Adar
- PageRank-based features

The ablation study also showed that network features provided the strongest predictive signal, while ESM-2-derived features provided a modest additional improvement.

## High-Performance Computing

The project includes an HPC-style CPU parallelization and scalability study for graph-based feature computation.

The benchmark evaluated multiple CPU worker configurations.

| CPU workers | Runtime |
|---:|---:|
| 1 | 3.9530 s |
| 2 | 2.1666 s |
| 4 | 1.3401 s |
| 8 | 1.8957 s |

The best measured configuration used **4 workers**, achieving approximately **2.95× speedup** and **73.75% parallel efficiency**.

The benchmark was performed on an Apple M3 MacBook Air using Python multiprocessing.

## User Interfaces

BioGraph-X includes two interactive interfaces:

### Protein Explorer
Explore a protein pair, inspect its pairwise features, and view the model's predicted interaction probability.

### AI + HPC Dashboard
Select a protein and rank candidate proteins according to their predicted interaction probabilities.

The candidate ranking is based on the available candidate pool and should be interpreted as computational predictions, not experimentally confirmed interactions.

## Technologies Used

- Python
- Pandas
- NumPy
- NetworkX
- PyTorch
- Hugging Face Transformers
- ESM-2
- LightGBM
- Scikit-learn
- SHAP
- Streamlit
- Matplotlib
- Python Multiprocessing

## Repository Structure

```text
BioGraph-X/
├── src/
│   ├── Data preprocessing scripts
│   ├── Network and sequence feature extraction
│   ├── LightGBM training and evaluation
│   ├── Graph link-prediction features
│   ├── HPC benchmark and scalability
│   └── User interface scripts
├── models/
│   └── Final trained model
├── results/
│   ├── Model evaluation
│   ├── Feature importance and SHAP
│   └── HPC benchmark results
├── screenshots/
├── README.md
├── requirements.txt
└── .gitignore
```

## Limitations

- Predictions are based on the selected BioGRID dataset and may contain unknown or incomplete interaction information.
- A predicted interaction is not experimental confirmation.
- ESM-2 embeddings are used as pretrained sequence representations.
- Candidate ranking depends on the available candidate pool and feature coverage.
- The HPC benchmark demonstrates CPU multiprocessing; GPU acceleration is not claimed as part of the current benchmark.

## Future Work

- Validate candidate interactions using additional biological databases.
- Improve sequence and graph feature integration.
- Explore larger-scale graph computation.
- Extend candidate ranking and visualization capabilities.

## Acknowledgements

This project uses interaction data from BioGRID and pretrained protein sequence representations from ESM-2.

