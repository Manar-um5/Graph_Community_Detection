import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)

# Configuration retenue
RESOLUTION = 4
SEED = 42

# Chargement du graphe
G = nx.read_graphml(
    "data/processed/graph_undirected.graphml",
    node_type=int
)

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

# Detection finale
model = leidenalg.find_partition(
    g,
    leidenalg.RBConfigurationVertexPartition,
    resolution_parameter=RESOLUTION,
    seed=SEED,
    n_iterations=-1
)

predictions = pd.DataFrame({
    "node": nodes,
    "community": model.membership
})

# Departements reels
labels = pd.read_csv(
    "data/raw/email-Eu-core-department-labels.txt",
    sep=r"\s+",
    names=["node", "department"]
)

df = labels.merge(
    predictions,
    on="node",
    validate="one_to_one"
)

assert len(df) == len(labels) == len(G)

df["isolated"] = df["node"].map(
    lambda node: G.degree(node) == 0
)

# Evaluation
nmi = normalized_mutual_info_score(
    df["department"], df["community"]
)

ari = adjusted_rand_score(
    df["department"], df["community"]
)

communities = [
    set(group["node"])
    for _, group in df.groupby("community")
]

q = nx.community.modularity(G, communities)

# Matrice departements / communautes
matrix = pd.crosstab(
    df["department"],
    df["community"]
)

# Fragmentation des departements
department_analysis = df.groupby(
    "department"
).agg(
    employees=("node", "count"),
    detected_communities=("community", "nunique"),
    isolated_employees=("isolated", "sum")
).reset_index()

# Composition des communautes
community_analysis = df.groupby(
    "community"
).agg(
    employees=("node", "count"),
    real_departments=("department", "nunique")
).reset_index()

# Purete
purity = matrix.max(axis=0).sum() / len(df)

# Sauvegarde
df.to_csv(
    "results/tables/final_predictions.csv",
    index=False
)

matrix.to_csv(
    "results/tables/department_community_matrix.csv"
)

department_analysis.to_csv(
    "results/tables/department_fragmentation.csv",
    index=False
)

community_analysis.to_csv(
    "results/tables/community_composition.csv",
    index=False
)

pd.DataFrame([{
    "algorithm": "Leiden",
    "resolution": RESOLUTION,
    "seed": SEED,
    "communities": df["community"].nunique(),
    "modularity": q,
    "nmi": nmi,
    "ari": ari,
    "purity": purity
}]).to_csv(
    "results/tables/final_metrics.csv",
    index=False
)

print("\n=== RESULTATS FINAUX ===")
print("Employes :", len(df))
print("Departements reels :", df["department"].nunique())
print("Communautes detectees :", df["community"].nunique())
print("Employes isoles :", df["isolated"].sum())
print("Modularite :", round(q, 4))
print("NMI :", round(nmi, 4))
print("ARI :", round(ari, 4))
print("Purete :", round(purity, 4))

print("\n=== DEPARTEMENTS LES PLUS FRAGMENTES ===")
print(
    department_analysis.sort_values(
        "detected_communities",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n=== PLUS GRANDES COMMUNAUTES ===")
print(
    community_analysis.sort_values(
        "employees",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nAnalyse finale terminee.")
