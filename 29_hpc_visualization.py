import pandas as pd
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------
# Load HPC scalability results
# ---------------------------------------------------------

input_path = "results/hpc_scalability_results.csv"

df = pd.read_csv(input_path)

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------
# 1. Runtime vs Workers
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    df["Workers"],
    df["Runtime_Seconds"],
    marker="o"
)

plt.xlabel("Number of Worker Processes")
plt.ylabel("Runtime (seconds)")
plt.title("HPC Scalability: Runtime vs Workers")
plt.xticks(df["Workers"])
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/hpc_runtime_vs_workers.png",
    dpi=300
)

plt.show()

# ---------------------------------------------------------
# 2. Speedup vs Workers
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    df["Workers"],
    df["Speedup"],
    marker="o",
    label="Measured Speedup"
)

# Ideal linear speedup
plt.plot(
    df["Workers"],
    df["Workers"],
    linestyle="--",
    label="Ideal Speedup"
)

plt.xlabel("Number of Worker Processes")
plt.ylabel("Speedup")
plt.title("HPC Scalability: Speedup")
plt.xticks(df["Workers"])
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/hpc_speedup.png",
    dpi=300
)

plt.show()

# ---------------------------------------------------------
# 3. Parallel Efficiency vs Workers
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    df["Workers"],
    df["Parallel_Efficiency"] * 100,
    marker="o"
)

plt.xlabel("Number of Worker Processes")
plt.ylabel("Parallel Efficiency (%)")
plt.title("HPC Scalability: Parallel Efficiency")
plt.xticks(df["Workers"])
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/hpc_parallel_efficiency.png",
    dpi=300
)

plt.show()

# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------

best_row = df.loc[
    df["Runtime_Seconds"].idxmin()
]

print("=" * 70)
print("HPC VISUALIZATION COMPLETE")
print("=" * 70)

print(
    f"\nBest configuration:"
)

print(
    f"Workers    : {int(best_row['Workers'])}"
)

print(
    f"Runtime    : {best_row['Runtime_Seconds']:.4f} s"
)

print(
    f"Speedup    : {best_row['Speedup']:.2f}x"
)

print(
    f"Efficiency : "
    f"{best_row['Parallel_Efficiency'] * 100:.2f}%"
)

print("\nGenerated files:")

print("results/hpc_runtime_vs_workers.png")
print("results/hpc_speedup.png")
print("results/hpc_parallel_efficiency.png")

print("=" * 70)