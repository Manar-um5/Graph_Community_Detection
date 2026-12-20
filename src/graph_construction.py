import pandas as pd
import networkx as nx

# 1. Chargement des donnees
edges = pd.read_csv(
    "data/raw/email-Eu-core.txt",
    sep=r"\s+",
    names=["source", "target"]
)

labels = pd.read_csv(
    "data/raw/email-Eu-core-department-labels.txt",
    sep=r"\s+",
    names=["node", "department"]
)

# 2. Suppression des self-loops
clean_edges = edges[
    edges["source"] != edges["target"]
].copy()

# 3. Sauvegarde des donnees nettoyees
clean_edges.to_csv(
    "data/processed/edges_clean.csv",
    index=False
)

# 4. Construction du graphe oriente
G_directed = nx.from_pandas_edgelist(
    clean_edges,
    source="source",
    target="target",
    create_using=nx.DiGraph()
)

# Conserver tous les employes
G_directed.add_nodes_from(labels["node"])

# 5. Conversion en graphe non oriente
G = G_directed.to_undirected()

# 6. Statistiques du graphe
print("\n=== GRAPHE ORIENTE ===")
print("Noeuds :", G_directed.number_of_nodes())
print("Aretes :", G_directed.number_of_edges())
print("Densite :", nx.density(G_directed))

print("\n=== GRAPHE NON ORIENTE ===")
print("Noeuds :", G.number_of_nodes())
print("Aretes :", G.number_of_edges())
print("Densite :", nx.density(G))
print("Degre moyen :", sum(dict(G.degree()).values()) / len(G))
print("Noeuds isoles :", nx.number_of_isolates(G))
print("Composantes connexes :", nx.number_connected_components(G))
print("Coefficient de clustering :", nx.average_clustering(G))

# 7. Plus grande composante connexe
largest = max(nx.connected_components(G), key=len)

print("\n=== PLUS GRANDE COMPOSANTE ===")
print("Nombre de noeuds :", len(largest))
print("Pourcentage :", round(100 * len(largest) / len(G), 2))

# 8. Sauvegarde des graphes
nx.write_graphml(
    G_directed,
    "data/processed/graph_directed.graphml"
)

nx.write_graphml(
    G,
    "data/processed/graph_undirected.graphml"
)

print("\nConstruction terminee avec succes.")
