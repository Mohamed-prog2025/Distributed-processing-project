import matplotlib.pyplot as plt
import networkx as nx


def visualize_graph(graph, title="Graph Visualization", node_values=None, value_label="Value", figsize=(8, 6)):
    nx_graph = graph.to_networkx()
    pos = nx.spring_layout(nx_graph, seed=42)

    plt.figure(figsize=figsize)

    if node_values is not None:
        colors = [node_values.get(node, 0) for node in nx_graph.nodes()]
        nodes = nx.draw_networkx_nodes(
            nx_graph,
            pos,
            node_color=colors,
            cmap=plt.cm.plasma,
            node_size=700,
        )
        plt.colorbar(nodes, label=value_label)
    else:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            node_color="#74b9ff",
            node_size=700,
        )

    nx.draw_networkx_edges(nx_graph, pos, width=1.5, alpha=0.8)
    nx.draw_networkx_labels(nx_graph, pos, font_size=10, font_weight="bold")

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def visualize_degree_centrality(graph, centralities, title="Degree Centrality", figsize=(8, 6)):
    visualize_graph(
        graph,
        title=title,
        node_values=centralities,
        value_label="Degree Centrality",
        figsize=figsize,
    )


def visualize_bfs(graph, distances, source=None, title="BFS Distances", figsize=(8, 6)):
    full_title = f"{title} (Source: {source})" if source is not None else title
    visualize_graph(
        graph,
        title=full_title,
        node_values=distances,
        value_label="Distance from Source",
        figsize=figsize,
    )