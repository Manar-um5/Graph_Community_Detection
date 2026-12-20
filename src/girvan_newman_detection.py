import time
import pandas as pd
import networkx as nx

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)

# Configuration
SEED = 42
SAMPLE_SIZE = 50
MAX_SECONDS = 120
MAX_LEVELS = 50

# 1. Charger le graphe
G = nx.read_graphml(
    "data/processed/graph_undirected.graphml",
    node_type=int
)

H = G.copy()

# 2. Partition initiale
best_partition = list(nx.connected_components(H))
best_q = nx.community.modularity(G, best_partition)

start = time.perf_counter()
levels = 0
removed = 0
history = []

print("Demarrage Girvan-Newman...", flush=True)

# 3. Suppression progressive des aretes
while H.number_of_edges() > 0:

    if time.perf_counter() - start >= MAX_SECONDS:
        print("Limite de temps atteinte.")
        break

    if levels >= MAX_LEVELS:
        break

    centrality = nx.edge_betweenness_centrality(
        H,
        k=min(SAMPLE_SIZE, len(H)),
        seed=SEED
    )

    edge = max(centrality, key=centrality.get)
    H.remove_edge(*edge)
    removed += 1

    if removed % 50 == 0:
        print(
            f"Aretes supprimees : {removed}",
            flush=True
        )

    # Verifier si un groupe a ete separe
    if not nx.has_path(H, *edge):

        communities = list(nx.connected_components(H))
        q = nx.community.modularity(G, communities)
        levels += 1

        history.append({
            "level": levels,
            "communities": len(communities),
            "modularity": q,
            "removed_edges": removed
        })

        print(
            f"Niveau {levels} | "
            f"Communautes : {len(communities)} | "
            f"Modularite : {q:.4f}",
            flush=True
        )

        if q > best_q:
            best_q = q
            best_partition = communities

elapsed = time.perf_counter() - start

# 4. Recuperer les communautes
predictions = pd.DataFrame([
    {"node": node, "community": cid}
    for cid, group in enumerate(best_partition)
    for node in group
])

# 5. Charger les departements reels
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

# 6. Evaluation
nmi = normalized_mutual_info_score(
    results["department"], results["community"]
)

ari = adjusted_rand_score(
    results["department"], results["community"]
)

largest = max(nx.connected_components(G), key=len)
subset = results[results["node"].isin(largest)]

nmi_main = normalized_mutual_info_score(
    subset["department"], subset["community"]
)

ari_main = adjusted_rand_score(
    subset["department"], subset["community"]
)

print("\n=== RESULTATS GIRVAN-NEWMAN ===")
print("Departements reels :", labels["department"].nunique())
print("Communautes :", len(best_partition))
print("Modularite :", round(best_q, 4))
print("NMI :", round(nmi, 4))
print("ARI :", round(ari, 4))
print("Temps :", round(elapsed, 4))
print("Aretes supprimees :", removed)
print("Niveaux explores :", levels)

print("\n=== COMPOSANTE PRINCIPALE ===")
print("Communautes :", subset["community"].nunique())
print("NMI :", round(nmi_main, 4))
print("ARI :", round(ari_main, 4))

# 7. Sauvegarde
results.to_csv(
    "results/tables/girvan_newman_predictions.csv",
    index=False
)

pd.DataFrame(history, columns=[
    "level", "communities", "modularity", "removed_edges"
]).to_csv(
    "results/tables/girvan_newman_history.csv",
    index=False
)

pd.DataFrame([{
    "algorithm": "Girvan-Newman approximatif",
    "communities": len(best_partition),
    "modularity": best_q,
    "nmi": nmi,
    "ari": ari,
    "communities_main": subset["community"].nunique(),
    "nmi_main": nmi_main,
    "ari_main": ari_main,
    "runtime_seconds": elapsed
}]).to_csv(
    "results/tables/girvan_newman_metrics.csv",
    index=False
)

print("\nDetection terminee.")
