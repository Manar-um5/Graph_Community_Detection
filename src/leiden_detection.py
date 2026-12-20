import time
import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)

# 1. Charger le meme graphe
G = nx.read_graphml(
    "data/processed/graph_undirected.graphml",
    node_type=int
)

# 2. Conversion NetworkX vers igraph
nodes = list(G.nodes())
node_index = {node: i for i, node in enumerate(nodes)}

g = ig.Graph(
    n=len(nodes),
    edges=[
        (node_index[u], node_index[v])
        for u, v in G.edges()
    ],
    directed=False
)

# 3. Detection Leiden
start = time.perf_counter()

partition = leidenalg.find_partition(
    g,
    leidenalg.ModularityVertexPartition,
    seed=42,
    n_iterations=-1
)

elapsed = time.perf_counter() - start

# 4. Recuperer les communautes
predictions = pd.DataFrame({
    "node": nodes,
    "community": partition.membership
})

modularity = partition.modularity

# 5. Charger les vrais departements
labels = pd.read_csv(
    "data/raw/email-Eu-core-department-labels.txt",
    sep=r"\s+",
    names=["node", "department"]
)

results = labels.merge(
    predictions,
    on="node",
    validate="one_to_one"
)

assert len(results) == len(labels)

# 6. Evaluation globale
nmi = normalized_mutual_info_score(
    results["department"],
    results["community"]
)

ari = adjusted_rand_score(
    results["department"],
    results["community"]
)

print("\n=== RESULTATS LEIDEN ===")
print("Departements reels :", labels["department"].nunique())
print("Communautes detectees :", predictions["community"].nunique())
print("Modularite :", round(modularity, 4))
print("NMI :", round(nmi, 4))
print("ARI :", round(ari, 4))
print("Temps (secondes) :", round(elapsed, 4))

# 7. Evaluation composante principale
largest = max(nx.connected_components(G), key=len)
subset = results[results["node"].isin(largest)]

nmi_main = normalized_mutual_info_score(
    subset["department"], subset["community"]
)

ari_main = adjusted_rand_score(
    subset["department"], subset["community"]
)

print("\n=== COMPOSANTE PRINCIPALE ===")
print("Noeuds :", len(subset))
print("Communautes :", subset["community"].nunique())
print("NMI :", round(nmi_main, 4))
print("ARI :", round(ari_main, 4))

print("\n=== TAILLE DES COMMUNAUTES ===")
print(predictions["community"].value_counts().to_string())

# 8. Sauvegarde
results.to_csv(
    "results/tables/leiden_predictions.csv",
    index=False
)

pd.DataFrame([{
    "algorithm": "Leiden",
    "communities": predictions["community"].nunique(),
    "modularity": modularity,
    "nmi": nmi,
    "ari": ari,
    "communities_main": subset["community"].nunique(),
    "nmi_main": nmi_main,
    "ari_main": ari_main,
    "runtime_seconds": elapsed
}]).to_csv(
    "results/tables/leiden_metrics.csv",
    index=False
)

print("\nDetection terminee avec succes.")
