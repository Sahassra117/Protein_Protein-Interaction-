import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb
import networkx as nx

# ------------------------------------------------------------
# PATH SETUP
# ------------------------------------------------------------

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from shared_hpc import render_hpc_panel


# ------------------------------------------------------------
# STREAMLIT CONFIG
# ------------------------------------------------------------

st.set_page_config(
    page_title="BioGraph-X | Protein Explorer",
    page_icon="🧬",
    layout="wide",
)


# ------------------------------------------------------------
# FILE PATHS
# ------------------------------------------------------------

NODE_FEATURES = "data/processed/final_node_features.csv"
NETWORK_FEATURES = "data/processed/ml_data/train_network_features.csv"
TRAIN_PAIRS = "data/processed/ml_data/train_pairs.csv"
MODEL_PATH = "models/lightgbm_top3_graph_model.txt"


# ------------------------------------------------------------
# CHECK REQUIRED FILES
# ------------------------------------------------------------

required_files = [
    NODE_FEATURES,
    NETWORK_FEATURES,
    TRAIN_PAIRS,
    MODEL_PATH,
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Some required BioGraph-X files are missing:")

    for file in missing_files:
        st.write(f"- `{file}`")

    st.stop()


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_node_features():
    df = pd.read_csv(NODE_FEATURES)

    df["Protein_ID"] = (
        df["Protein_ID"]
        .astype(str)
        .str.strip()
    )

    return df


@st.cache_data
def load_network_features():
    df = pd.read_csv(NETWORK_FEATURES)

    df["Protein_ID"] = (
        df["Protein_ID"]
        .astype(str)
        .str.strip()
    )

    df = df.drop_duplicates(
        subset=["Protein_ID"]
    )

    return df.set_index("Protein_ID")


@st.cache_data
def load_train_pairs():
    df = pd.read_csv(TRAIN_PAIRS)

    df["Source"] = (
        df["Source"]
        .astype(str)
        .str.strip()
    )

    df["Target"] = (
        df["Target"]
        .astype(str)
        .str.strip()
    )

    return df


@st.cache_resource
def load_training_graph(train_pairs):
    positive_pairs = train_pairs.loc[
        train_pairs["Label"] == 1,
        ["Source", "Target"]
    ]

    graph = nx.Graph()

    graph.add_edges_from(
        positive_pairs.itertuples(
            index=False,
            name=None
        )
    )

    return graph


@st.cache_resource
def load_model():
    return lgb.Booster(
        model_file=MODEL_PATH
    )


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

node_df = load_node_features()
network_df = load_network_features()
train_pairs = load_train_pairs()
G = load_training_graph(train_pairs)
model = load_model()


# ============================================================
# MODEL FEATURES
# ============================================================

# IMPORTANT:
# Never manually reorder these.
# The trained LightGBM model defines the exact order.

MODEL_FEATURES = model.feature_name()


EXPECTED_FEATURES = {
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
    "ESM_Mean_Product",

    "Adamic_Adar",
    "Resource_Allocation",
    "Preferential_Attachment",
}


if len(MODEL_FEATURES) != 22:
    st.error(
        f"Expected 22 model features, "
        f"but the model contains {len(MODEL_FEATURES)}."
    )
    st.stop()


if set(MODEL_FEATURES) != EXPECTED_FEATURES:
    st.error("Model feature set does not match the expected BioGraph-X features.")

    st.write("Model features:")
    st.write(MODEL_FEATURES)

    st.write("Expected features:")
    st.write(sorted(EXPECTED_FEATURES))

    st.stop()


# ============================================================
# NODE LOOKUP
# ============================================================

@st.cache_data
def create_node_lookup(df):

    lookup_df = df.copy()

    lookup_df["Protein_ID"] = (
        lookup_df["Protein_ID"]
        .astype(str)
        .str.strip()
    )

    lookup_df = lookup_df.drop_duplicates(
        subset=["Protein_ID"]
    )

    return {
        row["Protein_ID"]: row
        for _, row in lookup_df.iterrows()
    }


node_lookup = create_node_lookup(node_df)


# ------------------------------------------------------------
# ESM COLUMNS
# ------------------------------------------------------------

ESM_COLUMNS = [
    column
    for column in node_df.columns
    if column.startswith("ESM_")
]


if len(ESM_COLUMNS) != 320:
    st.error(
        f"Expected 320 ESM-2 dimensions, "
        f"but found {len(ESM_COLUMNS)}."
    )
    st.stop()


# ============================================================
# PAGE HEADER
# ============================================================

st.title("🧬 BioGraph-X")

st.subheader(
    "Protein Explorer & PPI Prediction"
)

st.markdown(
    """
Explore protein network properties, ESM-2 sequence representations,
classical graph link-prediction features, and PPI predictions using
the final BioGraph-X LightGBM model.
"""
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🔎 Protein Selection")

protein_list = sorted(
    node_df["Protein_ID"]
    .dropna()
    .astype(str)
    .unique()
)


if len(protein_list) < 2:
    st.error(
        "Not enough proteins are available."
    )
    st.stop()


default_a = (
    protein_list.index("14331")
    if "14331" in protein_list
    else 0
)

default_b = (
    protein_list.index("26197")
    if "26197" in protein_list
    else 1
)


protein_a = st.sidebar.selectbox(
    "Protein A",
    protein_list,
    index=default_a,
)


protein_b = st.sidebar.selectbox(
    "Protein B",
    protein_list,
    index=default_b,
)


# ============================================================
# PROTEIN INFORMATION
# ============================================================

def get_protein_info(protein_id):

    return node_lookup.get(
        str(protein_id)
    )


protein_a_info = get_protein_info(
    protein_a
)

protein_b_info = get_protein_info(
    protein_b
)


st.header("🧬 Protein Information")


col_a, col_b = st.columns(2)


def display_protein(info, title):

    if info is None:
        st.warning(
            f"No information available for {title}."
        )
        return

    st.markdown(
        f"### {title}"
    )

    st.write(
        f"**Protein ID:** `{info['Protein_ID']}`"
    )

    if "Protein" in info:
        st.write(
            f"**Protein:** `{info['Protein']}`"
        )

    if "UniProt_ID" in info:
        st.write(
            f"**UniProt ID:** `{info['UniProt_ID']}`"
        )

    st.write(
        f"**Degree:** {float(info['Degree']):.0f}"
    )

    st.write(
        f"**PageRank:** {float(info['PageRank']):.8f}"
    )

    st.write(
        f"**Clustering:** {float(info['Clustering']):.6f}"
    )


with col_a:
    display_protein(
        protein_a_info,
        "Protein A"
    )


with col_b:
    display_protein(
        protein_b_info,
        "Protein B"
    )


# ============================================================
# NETWORK COMPARISON
# ============================================================

st.divider()

st.header("📊 Network Feature Comparison")


if (
    protein_a_info is not None
    and protein_b_info is not None
):

    comparison = pd.DataFrame({

        "Feature": [
            "Degree",
            "PageRank",
            "Clustering",
        ],

        "Protein A": [
            protein_a_info["Degree"],
            protein_a_info["PageRank"],
            protein_a_info["Clustering"],
        ],

        "Protein B": [
            protein_b_info["Degree"],
            protein_b_info["PageRank"],
            protein_b_info["Clustering"],
        ],
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# ESM-2 INFORMATION
# ============================================================

st.header(
    "🧠 ESM-2 Sequence Representation"
)

st.markdown(
    """
Each protein is represented using a **320-dimensional ESM-2
embedding** generated using the pretrained
`facebook/esm2_t6_8M_UR50D` model.
"""
)


metric1, metric2, metric3 = st.columns(3)


with metric1:
    st.metric(
        "ESM Dimensions",
        "320"
    )


with metric2:
    st.metric(
        "Proteins with Features",
        f"{len(node_df):,}"
    )


with metric3:
    st.metric(
        "Network Features",
        "3"
    )


# ============================================================
# PPI FEATURE GENERATION
# ============================================================

def build_prediction_features(
    info_a,
    info_b,
    graph,
    network_lookup,
):

    protein_id_a = str(
        info_a["Protein_ID"]
    )

    protein_id_b = str(
        info_b["Protein_ID"]
    )


    # --------------------------------------------------------
    # TRAINING-GRAPH NETWORK FEATURES
    # --------------------------------------------------------

    if protein_id_a not in network_lookup.index:

        raise ValueError(
            f"Protein {protein_id_a} does not have "
            "training-graph network features."
        )


    if protein_id_b not in network_lookup.index:

        raise ValueError(
            f"Protein {protein_id_b} does not have "
            "training-graph network features."
        )


    net_a = network_lookup.loc[
        protein_id_a
    ]

    net_b = network_lookup.loc[
        protein_id_b
    ]


    degree_a = float(
        net_a["Degree"]
    )

    degree_b = float(
        net_b["Degree"]
    )


    pagerank_a = float(
        net_a["PageRank"]
    )

    pagerank_b = float(
        net_b["PageRank"]
    )


    clustering_a = float(
        net_a["Clustering"]
    )

    clustering_b = float(
        net_b["Clustering"]
    )


    # --------------------------------------------------------
    # ESM-2 FEATURES
    # --------------------------------------------------------

    esm_a = (
        info_a[ESM_COLUMNS]
        .astype(float)
        .to_numpy()
    )

    esm_b = (
        info_b[ESM_COLUMNS]
        .astype(float)
        .to_numpy()
    )


    if (
        not np.isfinite(esm_a).all()
        or not np.isfinite(esm_b).all()
    ):

        raise ValueError(
            "ESM-2 embeddings contain "
            "NaN or infinite values."
        )


    norm_a = np.linalg.norm(
        esm_a
    )

    norm_b = np.linalg.norm(
        esm_b
    )


    if norm_a > 0 and norm_b > 0:

        cosine_similarity = float(
            np.dot(
                esm_a,
                esm_b
            )
            /
            (
                norm_a
                *
                norm_b
            )
        )

    else:

        cosine_similarity = 0.0


    esm_difference = (
        esm_a - esm_b
    )

    absolute_difference = np.abs(
        esm_difference
    )


    euclidean_distance = float(
        np.linalg.norm(
            esm_difference
        )
    )


    mean_abs_difference = float(
        np.mean(
            absolute_difference
        )
    )


    # IMPORTANT FIX:
    # Training pipeline uses the standard deviation
    # of the ABSOLUTE ESM difference.

    std_difference = float(
        np.std(
            absolute_difference
        )
    )


    max_difference = float(
        np.max(
            absolute_difference
        )
    )


    min_difference = float(
        np.min(
            absolute_difference
        )
    )


    mean_product = float(
        np.mean(
            esm_a * esm_b
        )
    )


    # --------------------------------------------------------
    # CLASSICAL GRAPH FEATURES
    # --------------------------------------------------------

    if protein_id_a in graph:

        neighbors_a = set(
            graph.neighbors(
                protein_id_a
            )
        )

    else:

        neighbors_a = set()


    if protein_id_b in graph:

        neighbors_b = set(
            graph.neighbors(
                protein_id_b
            )
        )

    else:

        neighbors_b = set()


    common_neighbors = (
        neighbors_a
        &
        neighbors_b
    )


    adamic_adar = 0.0

    resource_allocation = 0.0


    for neighbor in common_neighbors:

        neighbor_degree = graph.degree(
            neighbor
        )


        if neighbor_degree > 1:

            adamic_adar += (
                1.0
                /
                np.log(
                    neighbor_degree
                )
            )


        if neighbor_degree > 0:

            resource_allocation += (
                1.0
                /
                neighbor_degree
            )


    preferential_attachment = (
        degree_a
        *
        degree_b
    )


    # --------------------------------------------------------
    # COMPLETE 22-FEATURE VECTOR
    # --------------------------------------------------------

    features = {

        "Degree_A":
            degree_a,

        "Degree_B":
            degree_b,

        "Degree_Diff":
            abs(
                degree_a
                -
                degree_b
            ),

        "Degree_Sum":
            degree_a
            +
            degree_b,


        "PageRank_A":
            pagerank_a,

        "PageRank_B":
            pagerank_b,

        "PageRank_Diff":
            abs(
                pagerank_a
                -
                pagerank_b
            ),

        "PageRank_Sum":
            pagerank_a
            +
            pagerank_b,


        "Clustering_A":
            clustering_a,

        "Clustering_B":
            clustering_b,

        "Clustering_Diff":
            abs(
                clustering_a
                -
                clustering_b
            ),

        "Clustering_Sum":
            clustering_a
            +
            clustering_b,


        "ESM_Cosine_Similarity":
            cosine_similarity,

        "ESM_Euclidean_Distance":
            euclidean_distance,

        "ESM_Mean_Abs_Difference":
            mean_abs_difference,

        "ESM_Std_Difference":
            std_difference,

        "ESM_Max_Difference":
            max_difference,

        "ESM_Min_Difference":
            min_difference,

        "ESM_Mean_Product":
            mean_product,


        "Adamic_Adar":
            adamic_adar,

        "Resource_Allocation":
            resource_allocation,

        "Preferential_Attachment":
            preferential_attachment,
    }


    features_df = pd.DataFrame(
        [features]
    )


    # CRITICAL:
    # Force the exact order expected
    # by the trained LightGBM model.

    features_df = features_df[
        MODEL_FEATURES
    ]


    # Final validation

    values = features_df.to_numpy(
        dtype=float
    )


    if not np.isfinite(values).all():

        raise ValueError(
            "Prediction features contain "
            "NaN or infinite values."
        )


    return features_df


# ============================================================
# PPI PREDICTION
# ============================================================

st.header("🤖 PPI Prediction")


if protein_a == protein_b:

    st.warning(
        "Please select two different proteins."
    )


elif (
    protein_a_info is None
    or protein_b_info is None
):

    st.warning(
        "Protein information is unavailable."
    )


else:

    try:

        prediction_features = (
            build_prediction_features(
                protein_a_info,
                protein_b_info,
                G,
                network_df,
            )
        )


        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        probability = float(
            model.predict(
                prediction_features
            )[0]
        )


        probability = float(
            np.clip(
                probability,
                0.0,
                1.0,
            )
        )


        probability_percent = (
            probability
            *
            100.0
        )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        result_col1, result_col2 = (
            st.columns([2, 1])
        )


        with result_col1:

            st.metric(
                "Predicted Interaction Probability",
                f"{probability_percent:.2f}%"
            )


        with result_col2:

            if probability >= 0.5:

                st.success(
                    "Likely interaction"
                )

            else:

                st.info(
                    "Lower likelihood"
                )


        st.progress(
            probability
        )


        # ----------------------------------------------------
        # FEATURE TABLE
        # ----------------------------------------------------

        with st.expander(
            "🔬 View 22 model features"
        ):

            display_features = (
                prediction_features
                .T
                .rename(
                    columns={
                        0: "Value"
                    }
                )
            )


            st.dataframe(
                display_features,
                use_container_width=True,
            )


        # ----------------------------------------------------
        # EXPLANATION
        # ----------------------------------------------------

        st.caption(
            "Prediction generated using the final "
            "22-feature BioGraph-X LightGBM model. "
            "This is a computational prediction and "
            "does not constitute experimental confirmation "
            "of a biological interaction."
        )


    except ValueError as error:

        st.error(
            f"Prediction could not be generated: {error}"
        )


    except Exception as error:

        st.error(
            "Unexpected prediction error."
        )

        st.exception(error)


# ============================================================
# HPC PANEL
# ============================================================

st.divider()

render_hpc_panel()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "BioGraph-X | ESM-2 + Network Features + "
    "Classical Graph Link Prediction + "
    "LightGBM + HPC"
)