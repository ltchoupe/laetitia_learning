import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# 1. GENERER DES DONNEES SAMPLE
# -----------------------------

np.random.seed(42)
n = 1000

data = pl.DataFrame(
    {
        "policy_id": range(1, n + 1),
        "age": np.random.randint(18, 80, n),
        "premium": np.random.uniform(200, 2000, n),
        "claims": np.random.poisson(0.5, n),
        "claim_amount": np.random.uniform(0, 5000, n),
    }
)

data.write_csv("portfolio.csv")
data.to_pandas().to_excel("portfolio.xlsx", index=False)

# -----------------------------
# 2. LECTURE
# -----------------------------

df = pl.read_csv("portfolio.csv")

# -----------------------------
# 3. TRANSFORMATIONS
# -----------------------------

df = df.with_columns(
    [
        (pl.col("claims") * pl.col("claim_amount")).alias("total_claim"),
        (pl.col("claims") * pl.col("claim_amount") / pl.col("premium")).alias(
            "loss_ratio"
        ),
    ]
)

# ✅ CORRECTION ICI : utiliser pl.lit()
df = df.with_columns(
    [
        pl.when(pl.col("age") < 30)
        .then(pl.lit("jeune"))
        .when(pl.col("age") < 60)
        .then(pl.lit("adulte"))
        .otherwise(pl.lit("senior"))
        .alias("segment")
    ]
)

# -----------------------------
# 4. ANALYSE
# -----------------------------

summary = df.group_by("segment").agg(
    [
        pl.mean("premium").alias("avg_premium"),
        pl.mean("total_claim").alias("avg_claim"),
        pl.mean("loss_ratio").alias("avg_loss_ratio"),
        pl.count().alias("nb_policies"),
    ]
)

print("\nRésumé par segment :")
print(summary)

# -----------------------------
# 5. SIMULATION MONTE CARLO
# -----------------------------


def simulate_losses(n_sim=1000):
    results = []

    for _ in range(n_sim):
        simulated_claims = np.random.poisson(0.5, n)
        simulated_amounts = np.random.uniform(0, 5000, n)
        total_loss = (simulated_claims * simulated_amounts).sum()
        results.append(total_loss)

    return np.array(results)


sim_results = simulate_losses()

sim_df = pl.DataFrame({"simulation_total_loss": sim_results})

# -----------------------------
# 6. EXPORT
# -----------------------------

summary.write_csv("summary.csv")
sim_df.write_csv("simulation.csv")

with pd.ExcelWriter("report.xlsx") as writer:
    summary.to_pandas().to_excel(writer, sheet_name="Summary")
    sim_df.to_pandas().to_excel(writer, sheet_name="Simulation")

# -----------------------------
# 7. GRAPHIQUE (matplotlib)
# -----------------------------

plt.figure()
plt.hist(sim_results, bins=30)
plt.title("Distribution des pertes simulées")
plt.xlabel("Total Loss")
plt.ylabel("Fréquence")

plt.savefig("simulation_plot.png")
plt.show()

print("\nScript exécuté avec succès ✅")
