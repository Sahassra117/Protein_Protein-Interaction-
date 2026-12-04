import pandas as pd
import networkx as nx
import numpy as np
import multiprocessing as mp
import time
import os

print("=" * 75)
print("BIOGRAPH-X HPC SCALABILITY BENCHMARK")
print("=" * 75)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BENCHMARK_PAIRS = 100_000

CPU_COUNT = os.cpu_count() or 4

WORKER_COUNTS = [
    1,
    2,
    4,
    min(8, CPU_COUNT)
]

WORKER_COUNTS = sorted(set(WORKER_COUNTS))

print(f"\nCPU logical cores available : {CPU_COUNT}")
print(f"Benchmark pairs             : {BENCHMARK_PAIRS:,}")
print(f"Worker configurations       : {WORKER_COUNTS}")

# ---------------------------------------------------------
# Load graph
# ---------------------------------------------------------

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

# ---------------------------------------------------------
# Prepare benchmark pairs
# ---------------------------------------------------------

print("\n[2/4] Preparing benchmark workload...")

test_pairs = pd.read_csv(
    "data/processed/ml_data/test_pairs.csv"
)

benchmark_pairs = test_pairs[
    ["Source", "Target"]
].head(BENCHMARK_PAIRS)

pairs = list(
    benchmark_pairs.itertuples(
        index=False,
        name=None
    )
)

# ---------------------------------------------------------
# Prepare graph data
# ---------------------------------------------------------

print("Preparing adjacency information...")

adjacency = {
    node: set(G.neighbors(node))
    for node in G.nodes()
}

degrees = dict(G.degree())

# ---------------------------------------------------------
# Feature computation
# ---------------------------------------------------------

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

# ---------------------------------------------------------
# Run scalability benchmark
# ---------------------------------------------------------

print("\n[3/4] Running scalability benchmark...")

results = []

baseline_time = None
baseline_results = None

for workers in WORKER_COUNTS:

    print("\n" + "-" * 75)
    print(f"Testing {workers} worker(s)")
    print("-" * 75)

    start = time.perf_counter()

    if workers == 1:

        current_results = [
            calculate_pair(pair)
            for pair in pairs
        ]

    else:

        ctx = mp.get_context("fork")

        with ctx.Pool(
            processes=workers
        ) as pool:

            current_results = pool.map(
                calculate_pair,
                pairs,
                chunksize=1000
            )

    runtime = time.perf_counter() - start

    # Store baseline
    if workers == 1:

        baseline_time = runtime
        baseline_results = current_results

    # Calculate speedup
    speedup = baseline_time / runtime

    # Parallel efficiency
    efficiency = speedup / workers

    # Throughput
    throughput = BENCHMARK_PAIRS / runtime

    # Correctness
    if baseline_results is not None:

        results_match = np.allclose(
            np.array(
                baseline_results,
                dtype=float
            ),
            np.array(
                current_results,
                dtype=float
            ),
            rtol=1e-10,
            atol=1e-10
        )

    else:

        results_match = True

    print(f"Runtime     : {runtime:.4f} s")
    print(f"Speedup     : {speedup:.2f}x")
    print(
        f"Efficiency  : {efficiency * 100:.2f}%"
    )
    print(
        f"Throughput  : {throughput:,.0f} pairs/s"
    )
    print(
        f"Correct     : {results_match}"
    )

    results.append({
        "Workers": workers,
        "Runtime_Seconds": runtime,
        "Speedup": speedup,
        "Parallel_Efficiency": efficiency,
        "Throughput_Pairs_Per_Second": throughput,
        "Results_Match": results_match
    })

# ---------------------------------------------------------
# Save results
# ---------------------------------------------------------

print("\n[4/4] Saving scalability results...")

results_df = pd.DataFrame(results)

output_path = (
    "results/hpc_scalability_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 75)
print("HPC SCALABILITY RESULTS")
print("=" * 75)

print(
    results_df.to_string(index=False)
)

print("\nSaved:")
print(output_path)

print("\n" + "=" * 75)
print("HPC SCALABILITY BENCHMARK COMPLETED")
print("=" * 75)