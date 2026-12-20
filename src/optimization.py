import time
import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg
import community as community_louvain

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)

# Configuration
RESOLUTIONS = [0.5, 1, 1.5, 2, 3, 4, 5]
SEEDS = [42, 123, 2026, 7, 21]

# Chargement du graphe
G = nx.read_graphml(
    "data/processed/graph_undirected.graphml",
    node_type=int
)

labels = pd.read_csv(
    "data/raw/email-Eu-core-department-labels.txt",
    sep=r"\s+",
    names=["node", "department"]
)

nodes = list(G.nodes())
node_index = {node: i for i, node in enumerate(nodes)}

largest = max(nx.connected_components(G), key=len)

# Conversion pour Leiden
g = ig.Graph(
    n=len(nodes),
    edges=[
        (node_index[u], node_index[v])
        for u, v in G.edges()
    ],
    directed=False
)

results = []

# 70 experiences
for algorithm in ["Louvain", "Leiden"]:
    for resolution in RESOLUTIONS:
        for seed in SEEDS:

            start = time.perf_counter()

            if algorithm == "Louvain":
                partition = community_louvain.best_partition(
                    G,
                    resolution=resolution,
                    random_state=seed
                )
            else:
                model = leidenalg.find_partition(
                    g,
                    leidenalg.RBConfigurationVertexPartition,
                    resolution_parameter=resolution,
                    seed=seed,
                    n_iterations=-1
                )

                partition = {
                    node: model.membership[i]
                    for i, node in enumerate(nodes)
                }

            elapsed = time.perf_counter() - start

            # Construction des communautes
            groups = {}

            for node, cid in partition.items():
                groups.setdefault(cid, set()).add(node)

            communities = list(groups.values())

            # Modularite standard pour comparer
            q = nx.community.modularity(
                G, communities, resolution=1
            )

            # Modularite avec resolution testee
            q_resolution = nx.community.modularity(
                G, communities, resolution=resolution
            )

            # Evaluation externe
            df = labels.copy()
            df["community"] = df["node"].map(partition)

            assert df["community"].notna().all()

            nmi = normalized_mutual_info_score(
                df["department"], df["community"]
            )

            ari = adjusted_rand_score(
                df["department"], df["community"]
            )

            # Evaluation sans les 19 isoles initiaux
            main = df[df["node"].isin(largest)]

            nmi_main = normalized_mutual_info_score(
                main["department"], main["community"]
            )

            ari_main = adjusted_rand_score(
                main["department"], main["community"]
            )

            results.append({
                "algorithm": algorithm,
                "resolution": resolution,
                "seed": seed,
                "communities": len(communities),
                "communities_main": main["community"].nunique(),
                "modularity": q,
                "modularity_resolution": q_resolution,
                "nmi": nmi,
                "ari": ari,
                "nmi_main": nmi_main,
                "ari_main": ari_main,
                "runtime_seconds": elapsed
            })

            print(
                f"{algorithm:8s} | "
                f"Resolution={resolution} | "
                f"Seed={seed} | "
                f"Groupes={len(communities)} | "
                f"NMI={nmi:.4f} | "
                f"ARI={ari:.4f}",
                flush=True
            )

# Sauvegarde des 70 experiences
df = pd.DataFrame(results)

assert len(df) == 70

df.to_csv(
    "results/tables/optimization_all_runs.csv",
    index=False
)

# Moyennes et ecarts-types
summary = df.groupby(
    ["algorithm", "resolution"]
).agg(
    communities_mean=("communities", "mean"),
    communities_main_mean=("communities_main", "mean"),
    modularity_mean=("modularity", "mean"),
    modularity_std=("modularity", "std"),
    nmi_mean=("nmi", "mean"),
    nmi_std=("nmi", "std"),
    ari_mean=("ari", "mean"),
    ari_std=("ari", "std"),
    nmi_main_mean=("nmi_main", "mean"),
    ari_main_mean=("ari_main", "mean"),
    runtime_mean=("runtime_seconds", "mean")
).reset_index()

summary.to_csv(
    "results/tables/optimization_summary.csv",
    index=False
)

print("\n=== RESULTATS MOYENS ===")
print(summary.round(4).to_string(index=False))

print("\n=== MEILLEURE MODULARITE STANDARD ===")

for algorithm in ["Louvain", "Leiden"]:
    subset = summary[summary["algorithm"] == algorithm]

    best = subset.loc[subset["modularity_mean"].idxmax()]

    print(best.to_frame().T.round(4).to_string(index=False))
    print()

print("\n=== MEILLEUR NMI EXPLORATOIRE ===")

for algorithm in ["Louvain", "Leiden"]:
    subset = summary[summary["algorithm"] == algorithm]

    best = subset.loc[subset["nmi_mean"].idxmax()]

    print(best.to_frame().T.round(4).to_string(index=False))
    print()

print("Optimisation terminee : 70 experiences.")
