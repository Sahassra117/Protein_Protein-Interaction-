import pandas as pd
import networkx as nx
import numpy as np
import multiprocessing as mp
import time
import os

print("=" * 75)
print("BIOGRAPH-X HPC BENCHMARK")
print("=" * 75)

# =========================================================
# Configuration
# =========================================================

BENCHMARK_PAIRS = 100_000

# Use a reasonable number of CPU workers
CPU_COUNT = os.cpu_count() or 4
WORKERS = min(8, max(2, CPU_COUNT // 2))

print(f"\nCPU logical cores available : {CPU_COUNT}")
print(f"Parallel workers used       : {WORKERS}")
print(f"Benchmark pairs             : {BENCHMARK_PAIRS:,}")

# =========================================================
# Load training graph
# =========================================================

print("\n[1/4] Loading PPI graph...")

train_pairs = pd.read_csv(
    "data/processed/ml_data/train_pairs.csv"
)

positive_pairs = train_pairs[
    train_pairs["Label"] == 1
][["Source", "Target"]]

G = nx.Graph()

G.add_edges_from(
    positive_pairs.itertuples(
        index=False,
        name=None
    )
)

print(f"Graph nodes : {G.number_of_nodes():,}")
print(f"Graph edges : {G.number_of_edges():,}")

# =========================================================
# Prepare benchmark pairs
# =========================================================

print("\n[2/4] Preparing benchmark workload...")

test_pairs = pd.read_csv(
    "data/processed/ml_data/test_pairs.csv"
)

# Fixed sample for reproducibility
benchmark_pairs = test_pairs[
    ["Source", "Target"]
].head(BENCHMARK_PAIRS)

pairs = list(
    benchmark_pairs.itertuples(
        index=False,
        name=None
    )
)

# =========================================================
# Precompute adjacency and degrees
# =========================================================

print("Preparing adjacency information...")

adjacency = {
    node: set(G.neighbors(node))
    for node in G.nodes()
}

degrees = dict(G.degree())

# =========================================================
# Feature calculation
# =========================================================

def calculate_pair(pair):

    source, target = pair

    neighbors_a = adjacency.get(source, set())
    neighbors_b = adjacency.get(target, set())

    if not neighbors_a or not neighbors_b:
        common = 0
        jaccard = 0.0
        adamic = 0.0
        resource = 0.0

    else:

        intersection = neighbors_a & neighbors_b
        union = neighbors_a | neighbors_b

        common = len(intersection)

        if union:
            jaccard = len(intersection) / len(union)
        else:
            jaccard = 0.0

        adamic = 0.0
        resource = 0.0

        for node in intersection:

            degree = degrees.get(node, 0)

            if degree > 1:
                adamic += 1.0 / np.log(degree)

            if degree > 0:
                resource += 1.0 / degree

    degree_a = degrees.get(source, 0)
    degree_b = degrees.get(target, 0)

    preferential = degree_a * degree_b

    return (
        common,
        jaccard,
        adamic,
        resource,
        preferential
    )


# =========================================================
# SERIAL COMPUTATION
# =========================================================

print("\n" + "-" * 75)
print("SERIAL CPU COMPUTATION")
print("-" * 75)

serial_start = time.perf_counter()

serial_results = [
    calculate_pair(pair)
    for pair in pairs
]

serial_time = time.perf_counter() - serial_start

print(
    f"Serial runtime : {serial_time:.4f} seconds"
)

# =========================================================
# PARALLEL COMPUTATION
# =========================================================

print("\n" + "-" * 75)
print("MULTI-CORE PARALLEL COMPUTATION")
print("-" * 75)

parallel_start = time.perf_counter()

# Fork allows workers to share the prepared
# read-only graph data efficiently on macOS/Linux.
ctx = mp.get_context("fork")

with ctx.Pool(processes=WORKERS) as pool:

    parallel_results = pool.map(
        calculate_pair,
        pairs,
        chunksize=1000
    )

parallel_time = (
    time.perf_counter() - parallel_start
)

print(
    f"Parallel runtime: {parallel_time:.4f} seconds"
)

# =========================================================
# Validate results
# =========================================================

print("\n" + "-" * 75)
print("RESULT VALIDATION")
print("-" * 75)

serial_array = np.array(
    serial_results,
    dtype=float
)

parallel_array = np.array(
    parallel_results,
    dtype=float
)

results_match = np.allclose(
    serial_array,
    parallel_array,
    rtol=1e-10,
    atol=1e-10
)

print(
    f"Serial and parallel results match: {results_match}"
)

# =========================================================
# HPC METRICS
# =========================================================

speedup = (
    serial_time / parallel_time
    if parallel_time > 0
    else 0
)

efficiency = (
    speedup / WORKERS
    if WORKERS > 0
    else 0
)

throughput_serial = (
    BENCHMARK_PAIRS / serial_time
)

throughput_parallel = (
    BENCHMARK_PAIRS / parallel_time
)

print("\n" + "=" * 75)
print("HPC PERFORMANCE RESULTS")
print("=" * 75)

print(
    f"Benchmark pairs      : {BENCHMARK_PAIRS:,}"
)

print(
    f"Workers              : {WORKERS}"
)

print(
    f"Serial runtime       : {serial_time:.4f} s"
)

print(
    f"Parallel runtime     : {parallel_time:.4f} s"
)

print(
    f"Speedup              : {speedup:.2f}x"
)

print(
    f"Parallel efficiency  : {efficiency * 100:.2f}%"
)

print(
    f"Serial throughput    : "
    f"{throughput_serial:,.0f} pairs/s"
)

print(
    f"Parallel throughput  : "
    f"{throughput_parallel:,.0f} pairs/s"
)

print(
    f"Results identical    : {results_match}"
)

# =========================================================
# Save results
# =========================================================

os.makedirs(
    "results",
    exist_ok=True
)

hpc_results = pd.DataFrame({
    "Configuration": [
        "Serial CPU",
        f"Parallel CPU ({WORKERS} workers)"
    ],
    "Runtime_Seconds": [
        serial_time,
        parallel_time
    ],
    "Speedup": [
        1.0,
        speedup
    ],
    "Parallel_Efficiency": [
        1.0,
        efficiency
    ],
    "Throughput_Pairs_Per_Second": [
        throughput_serial,
        throughput_parallel
    ]
})

output_path = (
    "results/hpc_benchmark_results.csv"
)

hpc_results.to_csv(
    output_path,
    index=False
)

print("\nSaved:")
print(output_path)

print("\n" + "=" * 75)
print("HPC BENCHMARK COMPLETED")
print("=" * 75)