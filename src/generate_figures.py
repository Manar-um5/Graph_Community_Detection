from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

T = Path("results/tables")
OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.2
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"Figure generee : {name}")

# 1. Comparaison des algorithmes
baseline = pd.concat([
    pd.read_csv(T / f"{a}_metrics.csv")
    for a in ["louvain", "leiden", "girvan_newman"]
], ignore_index=True)

fig, ax = plt.subplots(figsize=(10, 5))
baseline.set_index("algorithm")[
    ["modularity", "nmi", "ari"]
].plot.bar(ax=ax, rot=0)

ax.set_title("Comparaison des algorithmes")
ax.set_ylabel("Score")
ax.set_xlabel("Algorithme")
save(fig, "01_comparaison_algorithmes")

# 2. Temps d'execution
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(
    baseline["algorithm"],
    baseline["runtime_seconds"]
)
ax.set_yscale("log")
ax.set_ylabel("Temps (secondes, echelle log)")
ax.set_title("Temps d'execution")
save(fig, "02_temps_execution")

# 3-6. Optimisation
opt = pd.read_csv(T / "optimization_summary.csv")

for number, metric, label in [
    (3, "nmi", "NMI"),
    (4, "ari", "ARI"),
    (5, "modularity", "Modularite standard"),
    (6, "communities", "Nombre de communautes")
]:
    fig, ax = plt.subplots(figsize=(9, 5))

    for algo, df in opt.groupby("algorithm"):
        df = df.sort_values("resolution")

        if f"{metric}_std" in df.columns:
            ax.errorbar(
                df["resolution"],
                df[f"{metric}_mean"],
                yerr=df[f"{metric}_std"],
                marker="o",
                capsize=4,
                label=algo
            )
        else:
            ax.plot(
                df["resolution"],
                df[f"{metric}_mean"],
                marker="o",
                label=algo
            )

    if metric == "communities":
        ax.axhline(
            42, linestyle="--",
            label="42 departements reels"
        )

    ax.set_xlabel("Resolution")
    ax.set_ylabel(label)
    ax.set_title(f"Influence de la resolution : {label}")
    ax.legend()
    save(fig, f"{number:02d}_optimisation_{metric}")

# 7. Avant / apres
fig, ax = plt.subplots(figsize=(8, 5))

comparison = pd.DataFrame({
    "NMI": [0.5614, 0.7535],
    "ARI": [0.2653, 0.5947],
    "Modularite": [0.4166, 0.3302]
}, index=["Leiden R1", "Leiden R4"])

comparison.plot.bar(ax=ax, rot=0)
ax.set_title("Leiden avant et apres optimisation")
ax.set_ylabel("Score")
save(fig, "07_avant_apres")

# 8. Matrice de correspondance
matrix = pd.read_csv(
    T / "department_community_matrix.csv",
    index_col=0
)

fig, ax = plt.subplots(figsize=(15, 9))
im = ax.imshow(
    matrix.values,
    aspect="auto",
    cmap="Blues"
)
fig.colorbar(im, ax=ax, label="Employes")
ax.set_xlabel("Communautes detectees")
ax.set_ylabel("Departements reels")
ax.set_title("Matrice de correspondance")
save(fig, "08_matrice_correspondance")

# 9. Fragmentation
frag = pd.read_csv(
    T / "department_fragmentation.csv"
)

frag = frag.nlargest(
    10, "detected_communities"
).sort_values("detected_communities")

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(
    frag["department"].astype(str),
    frag["detected_communities"]
)
ax.set_xlabel("Nombre de communautes")
ax.set_ylabel("Departement reel")
ax.set_title("Departements les plus fragmentes")
save(fig, "09_fragmentation")

print("\nGeneration des figures terminee.")
