import networkx as nx


class Graph:
    def __init__(self, directed=False):
        self.directed = directed
        self.adj = {}
        self.edge_count = 0

    def add_node(self, node):
        if node not in self.adj:
            self.adj[node] = set()

    def add_edge(self, u, v):
        self.add_node(u)
        self.add_node(v)

        if v not in self.adj[u]:
            self.adj[u].add(v)
            self.edge_count += 1

        if not self.directed and u not in self.adj[v]:
            self.adj[v].add(u)

    def get_neighbors(self, node):
        return self.adj.get(node, set())

    def get_nodes(self):
        return list(self.adj.keys())

    def number_of_nodes(self):
        return len(self.adj)

    def number_of_edges(self):
        return self.edge_count

    def get_degree(self, node):
        if node not in self.adj:
            return 0
        out_deg = len(self.adj[node])
        if not self.directed:
            return out_deg
        in_deg = sum(1 for u, neighbors in self.adj.items() if u != node and node in neighbors)
        return in_deg + out_deg

    def to_networkx(self):
        g = nx.DiGraph() if self.directed else nx.Graph()
        g.add_nodes_from(self.adj.keys())
        for u, neighbors in self.adj.items():
            for v in neighbors:
                g.add_edge(u, v)
        return g