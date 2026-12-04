from .base import Algorithm


class DegreeCentralityAlgorithm(Algorithm):
    name = "Degree Centrality"
    description = "Calculate degree centrality for every graph node"

    def split(self, data, chunk_size):
        graph = data["graph"]
        raw_nodes = data.get("nodes", graph.get_nodes())

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        nodes = list(dict.fromkeys(raw_nodes))
        all_nodes = graph.get_nodes()
        total_nodes = len(all_nodes)

        in_degree = {node: 0 for node in all_nodes}
        if graph.directed:
            for u, neighbors in graph.adj.items():
                for v in neighbors:
                    if v in in_degree:
                        in_degree[v] += 1

        chunks = []
        for i in range(0, len(nodes), chunk_size):
            chunks.append({
                "nodes": nodes[i:i + chunk_size],
                "adjacency": graph.adj,
                "in_degree": in_degree,
                "directed": graph.directed,
                "total_nodes": total_nodes,
            })

        return chunks

    def process_chunk(self, chunk, state=None):
        results = {}
        total_nodes = chunk["total_nodes"]
        adjacency = chunk["adjacency"]
        in_degree = chunk["in_degree"]
        directed = chunk["directed"]

        for node in chunk["nodes"]:
            out_degree = len(adjacency.get(node, ()))
            if directed:
                degree = out_degree + in_degree.get(node, 0)
            else:
                degree = out_degree

            if total_nodes <= 1:
                results[node] = 0.0
            else:
                results[node] = degree / (total_nodes - 1)

        return results

    def combine(self, partials):
        results = {}
        for partial in partials:
            results.update(partial)
        return results