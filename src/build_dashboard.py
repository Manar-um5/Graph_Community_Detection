from pathlib import Path

import pandas as pd
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from network_v2 import (
    build_network_v2,
    build_aggregated_graph
)

T = Path("results/tables")
OUT = Path("dashboard")
OUT.mkdir(exist_ok=True)

G = nx.read_graphml(
    "data/processed/graph_undirected.graphml",
    node_type=int
)

pred = pd.read_csv(T / "final_predictions.csv")
final = pd.read_csv(T / "final_metrics.csv").iloc[0]
opt = pd.read_csv(T / "optimization_summary.csv")
runs = pd.read_csv(T / "optimization_all_runs.csv")
frag = pd.read_csv(T / "department_fragmentation.csv")
comp = pd.read_csv(T / "community_composition.csv")

matrix = pd.read_csv(
    T / "department_community_matrix.csv",
    index_col=0
)

assert len(pred) == G.number_of_nodes()
assert len(runs) == 70
assert matrix.values.sum() == len(pred)
assert pred["node"].is_unique
assert set(pred["node"]) == set(G.nodes())

baseline = pd.concat([
    pd.read_csv(T / "louvain_metrics.csv"),
    pd.read_csv(T / "leiden_metrics.csv"),
    pd.read_csv(T / "girvan_newman_metrics.csv")
], ignore_index=True)

parts = []

def add_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131e30",
        plot_bgcolor="#131e30",
        font=dict(color="#e2e8f0"),
        margin=dict(l=50, r=25, t=65, b=50)
    )

    parts.append(
        fig.to_html(
            full_html=False,
            include_plotlyjs=True if not parts else False,
            config={
                "responsive": True,
                "displaylogo": False
            }
        )
    )

# 1. Departements reels
distribution = pred.groupby(
    "department"
).size().reset_index(name="employees")

fig = px.bar(
    distribution,
    x="department",
    y="employees",
    title="Distribution des 42 departements reels",
    labels={
        "department": "Departement",
        "employees": "Employes"
    }
)

add_chart(fig)

# 2. Graphe interactif
print("Calcul du layout du graphe...", flush=True)

pos = nx.spring_layout(
    G,
    seed=42,
    iterations=50
)

edge_x = []
edge_y = []

for u, v in G.edges():
    x0, y0 = pos[u]
    x1, y1 = pos[v]

    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])

fig = go.Figure()

fig.add_trace(go.Scattergl(
    x=edge_x,
    y=edge_y,
    mode="lines",
    line=dict(width=0.4, color="#475569"),
    opacity=0.18,
    hoverinfo="skip",
    name="Relations"
))

for cid, group in pred.groupby("community"):

    fig.add_trace(go.Scattergl(
        x=[pos[n][0] for n in group["node"]],
        y=[pos[n][1] for n in group["node"]],
        mode="markers",
        marker=dict(size=7, opacity=0.9),
        name=f"Communaute {cid}",
        text=[
            f"Employe : {n}<br>"
            f"Departement reel : {d}<br>"
            f"Communaute : {cid}"
            for n, d in zip(
                group["node"],
                group["department"]
            )
        ],
        hoverinfo="text"
    ))

fig.update_layout(
    title="Reseau des 1005 employes - Leiden R=4",
    height=750,
    xaxis=dict(visible=False),
    yaxis=dict(visible=False),
    dragmode="pan"
)

add_chart(fig)

# 3. Comparaison initiale
metrics = baseline.melt(
    id_vars="algorithm",
    value_vars=["modularity", "nmi", "ari"],
    var_name="metric",
    value_name="score"
)

fig = px.bar(
    metrics,
    x="algorithm",
    y="score",
    color="metric",
    barmode="group",
    title="Comparaison initiale des trois algorithmes"
)

add_chart(fig)

fig = px.bar(
    baseline,
    x="algorithm",
    y="runtime_seconds",
    color="algorithm",
    log_y=True,
    title="Temps d execution - echelle logarithmique"
)

add_chart(fig)

# 4. Optimisation
for metric, label in [
    ("nmi", "NMI"),
    ("ari", "ARI"),
    ("modularity", "Modularite standard")
]:
    fig = px.line(
        opt,
        x="resolution",
        y=f"{metric}_mean",
        color="algorithm",
        error_y=f"{metric}_std",
        markers=True,
        title=f"Influence de la resolution sur {label}"
    )

    add_chart(fig)

fig = px.line(
    opt,
    x="resolution",
    y="communities_mean",
    color="algorithm",
    markers=True,
    title="Nombre moyen de communautes"
)

fig.add_hline(
    y=42,
    line_dash="dash",
    annotation_text="42 departements reels"
)

add_chart(fig)

# 5. Stabilite
fig = px.box(
    runs,
    x="resolution",
    y="ari",
    color="algorithm",
    points="all",
    title="Stabilite ARI sur les cinq seeds"
)

add_chart(fig)

# 6. Analyse finale
top = frag.nlargest(
    15, "detected_communities"
).copy()

top["department"] = top["department"].astype(str)

fig = px.bar(
    top,
    x="detected_communities",
    y="department",
    orientation="h",
    color="employees",
    title="Departements les plus fragmentes"
)

fig.update_yaxes(
    categoryorder="total ascending"
)

add_chart(fig)

fig = px.scatter(
    comp,
    x="employees",
    y="real_departments",
    size="employees",
    color="real_departments",
    hover_name="community",
    title="Composition des communautes detectees"
)

add_chart(fig)

fig = px.imshow(
    matrix,
    aspect="auto",
    color_continuous_scale="Blues",
    labels=dict(
        x="Communaute detectee",
        y="Departement reel",
        color="Employes"
    ),
    title="Matrice departements / communautes"
)

fig.update_layout(height=750)

add_chart(fig)

# 7. Purete
majority = int(matrix.max(axis=0).sum())

fig = px.pie(
    names=[
        "Departement majoritaire",
        "Autres departements"
    ],
    values=[
        majority,
        len(pred) - majority
    ],
    hole=0.65,
    title="Purete de la partition finale"
)

add_chart(fig)

# Visualisations supplementaires V2
add_chart(build_network_v2(G, pred))
add_chart(build_aggregated_graph(G, pred))

# Comparaison avant et apres optimisation
comparison = pd.DataFrame([
    {
        "Configuration": "Leiden R1",
        "NMI": float(
            baseline.loc[
                baseline["algorithm"] == "Leiden",
                "nmi"
            ].iloc[0]
        ),
        "ARI": float(
            baseline.loc[
                baseline["algorithm"] == "Leiden",
                "ari"
            ].iloc[0]
        )
    },
    {
        "Configuration": "Leiden R4",
        "NMI": final["nmi"],
        "ARI": final["ari"]
    }
])

fig = px.bar(
    comparison.melt(
        id_vars="Configuration",
        var_name="Metrique",
        value_name="Score"
    ),
    x="Configuration",
    y="Score",
    color="Metrique",
    barmode="group",
    text_auto=".4f",
    title="Leiden avant et apres optimisation"
)

add_chart(fig)

# 8. Interface HTML
kpis = [
    ("Employes", len(pred)),
    ("Aretes", G.number_of_edges()),
    ("Departements", pred["department"].nunique()),
    ("Communautes", int(final["communities"])),
    ("NMI", f'{final["nmi"]:.4f}'),
    ("ARI", f'{final["ari"]:.4f}'),
    ("Purete", f'{final["purity"]:.2%}'),
    ("Modularite", f'{final["modularity"]:.4f}')
]

cards = "".join(
    f'<div class="kpi"><small>{label}</small>'
    f'<strong>{value}</strong></div>'
    for label, value in kpis
)

sections = [
    ("departments", "01 - Departements reels", parts[0:1]),
    ("network", "02 - Graphe interactif", parts[1:2]),
    ("comparison", "03 - Comparaison", parts[2:4]),
    ("optimization", "04 - Optimisation", parts[4:8]),
    ("stability", "05 - Stabilite", parts[8:9]),
    ("analysis", "06 - Analyse finale", parts[9:13]),
    ("explorer", "07 - Explorateur du reseau", parts[13:14]),
    ("aggregate", "08 - Graphe agrege", parts[14:15]),
    ("improvement", "09 - Avant / Apres", parts[15:16])
]

nav = "".join(
    f'<a href="#{sid}">{title}</a>'
    for sid, title, _ in sections
)

body = "".join(
    f'<section id="{sid}"><h2>{title}</h2>'
    + "".join(charts)
    + "</section>"
    for sid, title, charts in sections
)

html = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">
<title>Graph Community Detection</title>
<style>
* {{box-sizing:border-box}}
html {{scroll-behavior:smooth}}
body {{
    margin:0;
    background:#0b1220;
    color:#e2e8f0;
    font-family:Arial,sans-serif;
}}
header {{
    padding:40px;
    background:#131e30;
    border-bottom:1px solid #334155;
}}
h1 {{color:#93c5fd;margin-top:0}}
nav {{
    display:flex;
    gap:18px;
    flex-wrap:wrap;
    padding:18px 30px;
    background:#172337;
}}
nav a {{
    color:#93c5fd;
    text-decoration:none;
}}
main {{
    max-width:1500px;
    margin:auto;
    padding:25px;
}}
.kpis {{
    display:grid;
    grid-template-columns:
        repeat(auto-fit,minmax(150px,1fr));
    gap:15px;
}}
.kpi {{
    padding:22px;
    border-radius:12px;
    background:#172337;
    border:1px solid #334155;
}}
.kpi small {{
    display:block;
    color:#94a3b8;
}}
.kpi strong {{
    display:block;
    font-size:30px;
    color:#93c5fd;
    margin-top:10px;
}}
section {{
    margin-top:30px;
    padding:20px;
    border-radius:12px;
    background:#131e30;
}}
.note {{
    padding:20px;
    margin-top:25px;
    background:#172337;
    border-left:4px solid #60a5fa;
    line-height:1.7;
}}
footer {{
    padding:30px;
    text-align:center;
    color:#94a3b8;
}}
</style>
</head>
<body>
<header>
<h1>Graph Community Detection</h1>
<p>Retrouver les departements d'une entreprise</p>
<p>Master IDLD - Theorie des graphes</p>
<p>Achbani Soukaina &amp; El Mahraz Manar</p>
<p>Dataset : SNAP Email-Eu-core</p>
</header>

<nav>{nav}</nav>

<main>
<h2>Executive Overview</h2>
<div class="kpis">{cards}</div>

<div class="note">
<strong>Configuration exploratoire :</strong>
Leiden, resolution 4, seed 42.
La detection utilise uniquement la structure du graphe.
Les departements reels servent a l'evaluation et
au choix exploratoire de la resolution.
</div>

{body}

<div class="note">
<h2>Limites scientifiques</h2>
<p>Girvan-Newman est une version approximative,
limitee a 50 niveaux et 120 secondes.</p>
<p>Le choix de la resolution 4 repose sur une
analyse exploratoire des etiquettes reelles.
Il ne constitue pas une validation independante.</p>
<p>Les 19 sommets isoles sont conserves.
La purete ne doit pas etre interpretee comme
une accuracy de classification.</p>
<p>La position des sommets dans la visualisation
est issue d'un layout de forces et ne represente
pas leur position physique dans l'entreprise.</p>
</div>

</main>
<footer>
Projet de theorie des graphes - Master IDLD
</footer>
</body>
</html>
"""

path = OUT / "index_v2.html"
path.write_text(html, encoding="utf-8")

print("Dashboard genere :", path)
print("Nombre de graphiques :", len(parts))
print("Taille :", round(path.stat().st_size / 1024**2, 2), "Mo")
