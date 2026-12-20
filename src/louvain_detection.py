import time
import pandas as pd
import networkx as nx
import community as community_louvain

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)

# 1. Charger le graphe
G = nx.read_graphml(
    "data/processed/graph_undirected.graphml",
    node_type=int
)

# 2. Appliquer Louvain
start = time.perf_counter()

partition = community_louvain.best_partition(
    G,
    resolution=1.0,
    random_state=42
)

elapsed = time.perf_counter() - start

# 3. Recuperer les communautes
predictions = pd.DataFrame(
    partition.items(),
    columns=["node", "community"]
)

modularity = community_louvain.modularity(
    partition, G
)

# 4. Charger les vrais departements
# Seulement pour evaluer les resultats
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

# 5. Evaluation
nmi = normalized_mutual_info_score(
    results["department"],
    results["community"]
)

ari = adjusted_rand_score(
    results["department"],
    results["community"]
)

print("\n=== RESULTATS LOUVAIN ===")
print("Departements reels :", labels["department"].nunique())
print("Communautes detectees :", predictions["community"].nunique())
print("Modularite :", round(modularity, 4))
print("NMI :", round(nmi, 4))
print("ARI :", round(ari, 4))
print("Temps (secondes) :", round(elapsed, 4))

# 6. Evaluation sans les noeuds isoles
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

# 7. Taille des communautes
print("\n=== TAILLE DES COMMUNAUTES ===")
print(predictions["community"].value_counts().to_string())

# 8. Sauvegarde
results.to_csv(
    "results/tables/louvain_predictions.csv",
    index=False
)

pd.DataFrame([{
    "algorithm": "Louvain",
    "communities": predictions["community"].nunique(),
    "modularity": modularity,
    "nmi": nmi,
    "ari": ari,
    "communities_main": subset["community"].nunique(),
    "nmi_main": nmi_main,
    "ari_main": ari_main,
    "runtime_seconds": elapsed
}]).to_csv(
    "results/tables/louvain_metrics.csv",
    index=False
)

print("\nDetection terminee avec succes.")
