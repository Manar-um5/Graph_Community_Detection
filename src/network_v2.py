import colorsys
from pathlib import Path

import pandas as pd
import networkx as nx
import plotly.graph_objects as go

T = Path("results/tables")


def build_network_v2(G, pred):

    nodes = sorted(G.nodes())
    active = [n for n in nodes if G.degree(n) > 0]
    isolated = [n for n in nodes if G.degree(n) == 0]

    H = G.subgraph(active)

    print("Calcul du nouveau layout...", flush=True)

    pos = nx.spring_layout(
        H,
        seed=42,
        iterations=100,
        k=0.08
    )

    # Partitions disponibles
    partitions = {
        "Departements reels":
            pred.set_index("node")["department"].to_dict(),

        "Leiden optimise R4":
            pred.set_index("node")["community"].to_dict()
    }

    for name, filename in [
        ("Louvain R1", "louvain_predictions.csv"),
        ("Leiden R1", "leiden_predictions.csv"),
        ("Girvan-Newman approximatif",
         "girvan_newman_predictions.csv")
    ]:
        df = pd.read_csv(T / filename)
        partitions[name] = (
            df.set_index("node")["community"].to_dict()
        )

    for partition in partitions.values():
        assert set(partition) == set(nodes)

    def palette(cid):
        hue = (int(cid) * 0.61803398875) % 1
        r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 0.95)
        return f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"

    edge_x, edge_y = [], []

    for u, v in H.edges():
        edge_x.extend([pos[u][0], pos[v][0], None])
        edge_y.extend([pos[u][1], pos[v][1], None])

    fig = go.Figure()

    fig.add_trace(go.Scattergl(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=0.5, color="#64748b"),
        opacity=0.22,
        hoverinfo="skip",
        name="Relations"
    ))

    departments = partitions["Departements reels"]
    final = partitions["Leiden optimise R4"]

    for i, (name, partition) in enumerate(
        partitions.items()
    ):
        fig.add_trace(go.Scattergl(
            x=[pos[n][0] for n in active],
            y=[pos[n][1] for n in active],
            mode="markers",
            marker=dict(
                size=8,
                color=[
                    palette(partition[n])
                    for n in active
                ],
                opacity=0.9
            ),
            text=[
                f"Employe : {n}<br>"
                f"Departement reel : {departments[n]}<br>"
                f"Groupe affiche : {partition[n]}<br>"
                f"Communaute finale : {final[n]}<br>"
                f"Degre : {G.degree(n)}"
                for n in active
            ],
            hoverinfo="text",
            name=name,
            visible=(i == 1)
        ))

    buttons = []

    for i, name in enumerate(partitions):
        visibility = [True] + [
            j == i for j in range(len(partitions))
        ]

        buttons.append(dict(
            label=name,
            method="update",
            args=[
                {"visible": visibility},
                {"title": f"Reseau - {name}"}
            ]
        ))

    fig.update_layout(
        title="Reseau - Leiden optimise R4",
        height=780,
        dragmode="pan",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(
            visible=False,
            scaleanchor="x",
            scaleratio=1
        ),
        updatemenus=[dict(
            buttons=buttons,
            active=1,
            direction="down",
            x=0,
            y=1.0
        )],
        annotations=[dict(
            text=(
                f"{len(active)} employes connectes - "
                f"{len(isolated)} isoles exclus "
                "uniquement de cette vue"
            ),
            x=0.5,
            y=-0.03,
            xref="paper",
            yref="paper",
            showarrow=False
        )]
    )

    return fig


def build_aggregated_graph(G, pred):

    membership = (
        pred.set_index("node")["community"].to_dict()
    )

    sizes = pred.groupby("community").size().to_dict()

    Q = nx.Graph()

    for cid, size in sizes.items():
        Q.add_node(cid, size=size)

    for u, v in G.edges():
        a, b = membership[u], membership[v]

        if a == b:
            continue

        if Q.has_edge(a, b):
            Q[a][b]["weight"] += 1
        else:
            Q.add_edge(a, b, weight=1)

    active = [
        n for n in Q.nodes()
        if Q.degree(n) > 0
    ]

    Qview = Q.subgraph(active)

    pos = nx.spring_layout(
        Qview,
        seed=42,
        weight="weight",
        iterations=100
    )

    fig = go.Figure()

    for u, v, data in Qview.edges(data=True):

        w = data["weight"]

        fig.add_trace(go.Scatter(
            x=[pos[u][0], pos[v][0]],
            y=[pos[u][1], pos[v][1]],
            mode="lines",
            line=dict(
                width=min(6, 0.5 + w**0.5 / 3),
                color="#64748b"
            ),
            opacity=0.35,
            text=f"Communautes {u} - {v}: {w} aretes",
            hoverinfo="text",
            showlegend=False
        ))

    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in active],
        y=[pos[n][1] for n in active],
        mode="markers+text",
        text=[str(n) for n in active],
        textposition="top center",
        marker=dict(
            size=[
                8 + sizes[n]**0.5 * 3
                for n in active
            ],
            color=[sizes[n] for n in active],
            colorscale="Turbo",
            showscale=True,
            colorbar=dict(title="Employes")
        ),
        customdata=[
            [sizes[n], Q.degree(n)]
            for n in active
        ],
        hovertemplate=(
            "Communaute %{text}<br>"
            "Employes : %{customdata[0]}<br>"
            "Communautes voisines : "
            "%{customdata[1]}<extra></extra>"
        ),
        showlegend=False
    ))

    fig.update_layout(
        title="Graphe agrege des communautes",
        height=750,
        xaxis=dict(visible=False),
        yaxis=dict(
            visible=False,
            scaleanchor="x"
        ),
        annotations=[dict(
            text=(
                f"{len(active)} communautes avec liens "
                f"intercommunautaires sur {len(Q)}"
            ),
            x=0.5,
            y=-0.04,
            xref="paper",
            yref="paper",
            showarrow=False
        )]
    )

    return fig
