import pandas as pd

# 1. Chargement des données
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

# 2. Statistiques générales
print("\n=== STATISTIQUES GENERALES ===")
print("Nombre de relations :", len(edges))
print("Nombre d'employes :", labels["node"].nunique())
print("Nombre de departements :", labels["department"].nunique())

# 3. Qualité des données
print("\n=== QUALITE DES DONNEES ===")
print("Valeurs manquantes (edges) :", edges.isna().sum().sum())
print("Valeurs manquantes (labels) :", labels.isna().sum().sum())
print("Relations dupliquees :", edges.duplicated().sum())
print("Employes dupliques :", labels["node"].duplicated().sum())
print("Boucles sur soi-meme :", (edges["source"] == edges["target"]).sum())

# 4. Vérification des identifiants
nodes = set(edges["source"]) | set(edges["target"])
label_nodes = set(labels["node"])

print("\n=== VERIFICATION DES IDENTIFIANTS ===")
print("Noeuds dans les relations :", len(nodes))
print("Noeuds sans departement :", len(nodes - label_nodes))
print("Employes sans relation :", len(label_nodes - nodes))

# 5. Distribution des départements
distribution = labels["department"].value_counts()

print("\n=== DISTRIBUTION DES DEPARTEMENTS ===")
print(distribution.to_string())

# 6. Sauvegarde des statistiques
distribution.rename("nombre_employes").to_csv(
    "results/tables/department_distribution.csv"
)

print("\nAnalyse terminee avec succes.")
