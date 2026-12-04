import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb
import networkx as nx

# =========================================================
# SHARED HPC PANEL
# =========================================================
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from shared_hpc import render_hpc_panel


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="BioGraph-X | AI + HPC Dashboard",
    page_icon="⚡",
    layout="wide"
)


# =========================================================
# PATHS
# =========================================================
NODE_FEATURES = "data/processed/final_node_features.csv"
NETWORK_FEATURES = "data/processed/ml_data/train_network_features.csv"
TRAIN_PAIRS = "data/processed/ml_data/train_pairs.csv"
MODEL_PATH = "models/lightgbm_top3_graph_model.txt"


# =========================================================
# REQUIRED FILE CHECK
# =========================================================
required_files = [
    NODE_FEATURES,
    NETWORK_FEATURES,
    TRAIN_PAIRS,
    MODEL_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("The following required BioGraph-X files are missing:")

    for path in missing_files:
        st.write(f"- `{path}`")

    st.stop()


# =========================================================
# LOAD NODE FEATURES
# =========================================================
@st.cache_data
def load_node_features():
    df = pd.read_csv(NODE_FEATURES)

    df["Protein_ID"] = df["Protein_ID"].astype(str)

    df = df.drop_duplicates(
        subset=["Protein_ID"]
    )

    return df


# =========================================================
# LOAD TRAINING NETWORK FEATURES
# =========================================================
@st.cache_data
def load_network_features():
    df = pd.read_csv(NETWORK_FEATURES)

    df["Protein_ID"] = df["Protein_ID"].astype(str)

    df = df.drop_duplicates(
        subset=["Protein_ID"]
    )

    return df.set_index("Protein_ID")


# =========================================================
# LOAD TRAINING POSITIVE GRAPH
# =========================================================
@st.cache_resource
def load_training_graph():

    train_pairs = pd.read_csv(TRAIN_PAIRS)

    positive_pairs = train_pairs.loc[
        train_pairs["Label"] == 1,
        ["Source", "Target"]
    ].copy()

    positive_pairs["Source"] = (
        positive_pairs["Source"].astype(str)
    )

    positive_pairs["Target"] = (
        positive_pairs["Target"].astype(str)
    )

    graph = nx.Graph()

    graph.add_edges_from(
        positive_pairs.itertuples(
            index=False,
            name=None
        )
    )

    return graph


# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model():
    return lgb.Booster(
        model_file=MODEL_PATH
    )


# =========================================================
# LOAD EVERYTHING
# =========================================================
node_df = load_node_features()
network_df = load_network_features()
G = load_training_graph()
model = load_model()


# =========================================================
# MODEL FEATURES
# =========================================================
MODEL_FEATURES = model.feature_name()

EXPECTED_FEATURES = [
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

    "Resource_Allocation",
    "Preferential_Attachment",
    "Adamic_Adar"
]


if set(MODEL_FEATURES) != set(EXPECTED_FEATURES):

    st.error(
        "Model feature mismatch detected."
    )

    st.write(
        "Expected:",
        EXPECTED_FEATURES
    )

    st.write(
        "Model:",
        MODEL_FEATURES
    )

    st.stop()


# =========================================================
# NODE LOOKUP
# =========================================================
@st.cache_data
def create_node_lookup(df):

    lookup = {}

    for _, row in df.iterrows():

        protein_id = str(
            row["Protein_ID"]
        )

        lookup[protein_id] = row

    return lookup


node_lookup = create_node_lookup(
    node_df
)


# =========================================================
# PAGE HEADER
# =========================================================
st.title("⚡ BioGraph-X")
st.subheader(
    "AI + HPC Protein Interaction Ranking"
)

st.markdown(
    """
    Select **one protein** and use the trained LightGBM
    model to rank candidate proteins according to their
    predicted probability of interaction.
    """
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header(
    "🧬 Protein Selection"
)

# Only proteins with both:
# 1. complete ESM/node features
# 2. training graph network features
available_proteins = sorted(
    set(node_df["Protein_ID"].astype(str))
    &
    set(network_df.index.astype(str))
)


if len(available_proteins) == 0:

    st.error(
        "No proteins have complete features."
    )

    st.stop()


selected_protein = st.sidebar.selectbox(
    "Select one protein",
    available_proteins
)


candidate_pool_size = st.sidebar.slider(
    "Candidate proteins to evaluate",
    min_value=1000,
    max_value=min(
        10000,
        len(available_proteins) - 1
    ),
    value=min(
        5000,
        len(available_proteins) - 1
    ),
    step=1000
)

top_k = st.sidebar.slider(
    "Number of ranked results",
    min_value=10,
    max_value=100,
    value=20,
    step=10
)


# =========================================================
# SELECTED PROTEIN INFORMATION
# =========================================================
selected_info = node_lookup.get(
    str(selected_protein)
)


st.header("🔎 Selected Protein")

if selected_info is None:

    st.warning(
        "Protein information is unavailable."
    )

    st.stop()


info_col1, info_col2, info_col3, info_col4 = st.columns(4)


with info_col1:
    st.metric(
        "Protein ID",
        str(selected_info["Protein_ID"])
    )


with info_col2:
    st.metric(
        "Degree",
        f"{float(selected_info['Degree']):.0f}"
    )


with info_col3:
    st.metric(
        "PageRank",
        f"{float(selected_info['PageRank']):.6f}"
    )


with info_col4:
    st.metric(
        "Clustering",
        f"{float(selected_info['Clustering']):.6f}"
    )


if "Protein" in selected_info:
    st.write(
        f"**Protein:** `{selected_info['Protein']}`"
    )


if "UniProt_ID" in selected_info:
    st.write(
        f"**UniProt ID:** `{selected_info['UniProt_ID']}`"
    )


st.divider()


# =========================================================
# PREPARE CANDIDATES
# =========================================================
def get_candidate_proteins(
    selected_id,
    candidate_size
):

    selected_id = str(
        selected_id
    )

    candidates = [
        protein
        for protein in available_proteins
        if protein != selected_id
    ]

    # Exclude already-known training interactions.
    #
    # This makes the dashboard focus on candidate/novel
    # interaction ranking rather than simply rediscovering
    # known training edges.

    if selected_id in G:

        known_neighbors = set(
            str(node)
            for node in G.neighbors(
                selected_id
            )
        )

        candidates = [
            protein
            for protein in candidates
            if protein not in known_neighbors
        ]

    # Deterministic candidate selection.
    #
    # We sort rather than randomly sample so that the same
    # protein gives the same dashboard results every time.

    candidates = sorted(candidates)

    return candidates[:candidate_size]


# =========================================================
# GRAPH FEATURE CALCULATION
# =========================================================
def calculate_graph_features(
    source,
    target,
    graph
):

    source = str(source)
    target = str(target)

    if source in graph:

        neighbors_source = set(
            graph.neighbors(source)
        )

    else:

        neighbors_source = set()


    if target in graph:

        neighbors_target = set(
            graph.neighbors(target)
        )

    else:

        neighbors_target = set()


    common_neighbors = (
        neighbors_source
        &
        neighbors_target
    )


    # -----------------------------------------
    # Adamic-Adar
    # -----------------------------------------
    adamic_adar = 0.0

    for node in common_neighbors:

        degree = graph.degree(node)

        if degree > 1:

            adamic_adar += (
                1.0 /
                np.log(degree)
            )


    # -----------------------------------------
    # Resource Allocation
    # -----------------------------------------
    resource_allocation = 0.0

    for node in common_neighbors:

        degree = graph.degree(node)

        if degree > 0:

            resource_allocation += (
                1.0 /
                degree
            )


    return (
        adamic_adar,
        resource_allocation
    )


# =========================================================
# BUILD ALL PAIRWISE FEATURES
# =========================================================
def build_ranking_features(
    source_id,
    candidates,
    node_lookup,
    network_lookup,
    graph
):

    source_id = str(source_id)

    source_info = node_lookup[
        source_id
    ]

    source_network = network_lookup.loc[
        source_id
    ]


    # -----------------------------------------
    # Source network values
    # -----------------------------------------
    degree_a = float(
        source_network["Degree"]
    )

    pagerank_a = float(
        source_network["PageRank"]
    )

    clustering_a = float(
        source_network["Clustering"]
    )


    # -----------------------------------------
    # Source ESM vector
    # -----------------------------------------
    esm_columns = [
        column
        for column in node_df.columns
        if column.startswith("ESM_")
    ]

    esm_a = source_info[
        esm_columns
    ].to_numpy(
        dtype=float
    )


    rows = []
    valid_candidates = []


    # -----------------------------------------
    # Calculate pairwise features
    # -----------------------------------------
    for candidate in candidates:

        if candidate not in node_lookup:
            continue

        if candidate not in network_lookup.index:
            continue


        candidate_info = node_lookup[
            candidate
        ]

        candidate_network = (
            network_lookup.loc[
                candidate
            ]
        )


        # Network
        degree_b = float(
            candidate_network["Degree"]
        )

        pagerank_b = float(
            candidate_network["PageRank"]
        )

        clustering_b = float(
            candidate_network["Clustering"]
        )


        # ESM
        esm_b = candidate_info[
            esm_columns
        ].to_numpy(
            dtype=float
        )


        # -------------------------------------
        # ESM pair features
        # -------------------------------------
        norm_a = np.linalg.norm(
            esm_a
        )

        norm_b = np.linalg.norm(
            esm_b
        )


        if norm_a > 0 and norm_b > 0:

            cosine = float(
                np.dot(
                    esm_a,
                    esm_b
                )
                /
                (norm_a * norm_b)
            )

        else:

            cosine = 0.0


        esm_difference = (
            esm_a - esm_b
        )

        absolute_difference = (
            np.abs(
                esm_difference
            )
        )


        euclidean = float(
            np.linalg.norm(
                esm_difference
            )
        )


        mean_abs_difference = float(
            np.mean(
                absolute_difference
            )
        )


        # IMPORTANT:
        # This matches the validated feature
        # construction used by the final model.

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


        # -------------------------------------
        # Classical graph features
        # -------------------------------------
        (
            adamic_adar,
            resource_allocation
        ) = calculate_graph_features(
            source_id,
            candidate,
            graph
        )


        preferential_attachment = (
            degree_a *
            degree_b
        )


        # -------------------------------------
        # Final 22-feature row
        # -------------------------------------
        row = {

            "Degree_A":
                degree_a,

            "Degree_B":
                degree_b,

            "Degree_Diff":
                abs(
                    degree_a -
                    degree_b
                ),

            "Degree_Sum":
                degree_a +
                degree_b,


            "PageRank_A":
                pagerank_a,

            "PageRank_B":
                pagerank_b,

            "PageRank_Diff":
                abs(
                    pagerank_a -
                    pagerank_b
                ),

            "PageRank_Sum":
                pagerank_a +
                pagerank_b,


            "Clustering_A":
                clustering_a,

            "Clustering_B":
                clustering_b,

            "Clustering_Diff":
                abs(
                    clustering_a -
                    clustering_b
                ),

            "Clustering_Sum":
                clustering_a +
                clustering_b,


            "ESM_Cosine_Similarity":
                cosine,

            "ESM_Euclidean_Distance":
                euclidean,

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


            "Resource_Allocation":
                resource_allocation,

            "Preferential_Attachment":
                preferential_attachment,

            "Adamic_Adar":
                adamic_adar
        }


        rows.append(row)
        valid_candidates.append(candidate)


    feature_df = pd.DataFrame(
        rows
    )

    feature_df = feature_df[
        MODEL_FEATURES
    ]


    return (
        valid_candidates,
        feature_df
    )


# =========================================================
# RANKING
# =========================================================
st.header(
    "🤖 AI Interaction Ranking"
)

st.markdown(
    f"""
    The selected protein is compared against up to
    **{candidate_pool_size:,} candidate proteins**.
    Known training interactions are excluded from the
    candidate pool.
    """
)


if st.button(
    "🚀 Rank Interaction Partners",
    type="primary"
):

    with st.spinner(
        "Generating pairwise features and ranking candidates..."
    ):

        candidates = get_candidate_proteins(
            selected_protein,
            candidate_pool_size
        )


        if len(candidates) == 0:

            st.error(
                "No candidate proteins are available."
            )

            st.stop()


        valid_candidates, feature_matrix = (
            build_ranking_features(
                selected_protein,
                candidates,
                node_lookup,
                network_df,
                G
            )
        )


        # Numerical validation
        values = feature_matrix.to_numpy(
            dtype=float
        )


        if not np.isfinite(
            values
        ).all():

            st.error(
                "Prediction features contain "
                "NaN or infinite values."
            )

            st.stop()


        # -----------------------------------------
        # LightGBM predictions
        # -----------------------------------------
        probabilities = model.predict(
            feature_matrix
        )


        probabilities = np.clip(
            probabilities,
            0.0,
            1.0
        )


        # -----------------------------------------
        # Ranking table
        # -----------------------------------------
        ranking = pd.DataFrame({

            "Rank": np.arange(
                1,
                len(valid_candidates) + 1
            ),

            "Candidate_Protein":
                valid_candidates,

            "Interaction_Probability":
                probabilities

        })


        ranking = ranking.sort_values(
            "Interaction_Probability",
            ascending=False
        ).reset_index(
            drop=True
        )


        ranking["Rank"] = np.arange(
            1,
            len(ranking) + 1
        )


        # Save ranking into Streamlit session
        st.session_state[
            "ranking"
        ] = ranking

        st.session_state[
            "ranking_features"
        ] = feature_matrix

        st.session_state[
            "ranking_candidates"
        ] = valid_candidates


# =========================================================
# DISPLAY RANKING
# =========================================================
if "ranking" in st.session_state:

    ranking = st.session_state[
        "ranking"
    ]

    feature_matrix = st.session_state[
        "ranking_features"
    ]

    valid_candidates = st.session_state[
        "ranking_candidates"
    ]


    st.success(
        f"Ranking completed for "
        f"{len(ranking):,} candidate proteins."
    )


    # -----------------------------------------
    # Top statistics
    # -----------------------------------------
    top_probability = float(
        ranking.iloc[0][
            "Interaction_Probability"
        ]
    )


    median_probability = float(
        ranking[
            "Interaction_Probability"
        ].median()
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Candidates Ranked",
            f"{len(ranking):,}"
        )


    with col2:

        st.metric(
            "Top Probability",
            f"{top_probability * 100:.2f}%"
        )


    with col3:

        st.metric(
            "Median Probability",
            f"{median_probability * 100:.2f}%"
        )


    st.divider()


    # -----------------------------------------
    # Top ranking table
    # -----------------------------------------
    st.subheader(
        "🏆 Top Predicted Interaction Partners"
    )


    display_ranking = ranking.head(
        top_k
    ).copy()


    display_ranking[
        "Interaction Probability"
    ] = (
        display_ranking[
            "Interaction_Probability"
        ] * 100
    ).map(
        lambda x: f"{x:.2f}%"
    )


    display_ranking = (
        display_ranking[
            [
                "Rank",
                "Candidate_Protein",
                "Interaction Probability"
            ]
        ]
    )


    st.dataframe(
        display_ranking,
        use_container_width=True,
        hide_index=True
    )


    # -----------------------------------------
    # Top 10 chart
    # -----------------------------------------
    st.subheader(
        "📈 Top 10 Predicted Partners"
    )


    chart_data = ranking.head(
        10
    ).copy()


    chart_data = chart_data[
        [
            "Candidate_Protein",
            "Interaction_Probability"
        ]
    ].set_index(
        "Candidate_Protein"
    )


    chart_data[
        "Interaction_Probability"
    ] *= 100


    st.bar_chart(
        chart_data
    )


    st.divider()


    # =====================================================
    # TOP CANDIDATE EXPLANATION
    # =====================================================
    st.header(
        "🔬 Top Candidate Explanation"
    )


    candidate_options = ranking.head(
        top_k
    )[
        "Candidate_Protein"
    ].tolist()


    selected_candidate = st.selectbox(
        "Select a ranked candidate to inspect",
        candidate_options
    )


    selected_rank_row = ranking[
        ranking[
            "Candidate_Protein"
        ]
        ==
        selected_candidate
    ].iloc[0]


    selected_rank = int(
        selected_rank_row["Rank"]
    )


    selected_probability = float(
        selected_rank_row[
            "Interaction_Probability"
        ]
    )


    candidate_index = valid_candidates.index(
        selected_candidate
    )


    selected_feature_row = (
        feature_matrix.iloc[
            candidate_index
        ]
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Selected Protein",
            selected_protein
        )


    with col2:

        st.metric(
            "Candidate",
            selected_candidate
        )


    with col3:

        st.metric(
            "Rank",
            f"#{selected_rank}"
        )


    st.metric(
        "Predicted Interaction Probability",
        f"{selected_probability * 100:.2f}%"
    )


    if selected_probability >= 0.5:

        st.success(
            "LightGBM predicts a relatively high "
            "likelihood of interaction."
        )

    else:

        st.info(
            "LightGBM predicts a lower likelihood "
            "of interaction."
        )


    st.progress(
        selected_probability
    )


    # -----------------------------------------
    # Important features for selected pair
    # -----------------------------------------
    st.subheader(
        "Pairwise Feature Values"
    )


    explanation_features = pd.DataFrame({

        "Feature": MODEL_FEATURES,

        "Value": [
            float(
                selected_feature_row[
                    feature
                ]
            )
            for feature in MODEL_FEATURES
        ]

    })


    st.dataframe(
        explanation_features,
        use_container_width=True,
        hide_index=True
    )


    st.divider()


# =========================================================
# MODEL PERFORMANCE
# =========================================================
st.header(
    "📊 Final LightGBM Model Performance"
)

st.markdown(
    """
    The dashboard uses the final compact **22-feature
    LightGBM model** trained using network topology,
    ESM-2-derived pairwise sequence features, and
    classical graph link-prediction features.
    """
)


metric1, metric2, metric3 = st.columns(3)


with metric1:

    st.metric(
        "Test Accuracy",
        "89.14%"
    )


with metric2:

    st.metric(
        "Test ROC-AUC",
        "95.80%"
    )


with metric3:

    st.metric(
        "Test PR-AUC",
        "96.47%"
    )


metric4, metric5, metric6 = st.columns(3)


with metric4:

    st.metric(
        "Precision",
        "89.66%"
    )


with metric5:

    st.metric(
        "Recall",
        "90.72%"
    )


with metric6:

    st.metric(
        "F1 Score",
        "90.18%"
    )


st.divider()


# =========================================================
# HPC SECTION
# =========================================================
st.header(
    "⚡ HPC Performance"
)

st.markdown(
    """
    The computationally intensive graph-based feature
    generation workload was benchmarked using multi-core
    CPU processing.

    The benchmark compares serial execution with
    2, 4, and 8 workers. The best configuration was
    **4 workers**, achieving a **2.95× speedup** with
    **73.75% parallel efficiency**.
    """
)


# Shared component used by both BioGraph-X interfaces.
render_hpc_panel()


st.divider()


# =========================================================
# ARCHITECTURE
# =========================================================
st.header(
    "🧠 AI + HPC Workflow"
)

st.markdown(
    """
    **Selected Protein**
    
    ↓
    
    **Candidate Protein Generation**
    
    ↓
    
    **Network + Graph Feature Computation**
    
    ↓
    
    **ESM-2 Pairwise Sequence Features**
    
    ↓
    
    **22-Feature LightGBM Model**
    
    ↓
    
    **Interaction Probability**
    
    ↓
    
    **Ranked Protein Interaction Candidates**
    """
)


st.caption(
    "BioGraph-X | Traditional ML + ESM-2 feature extraction + graph-based HPC"
)