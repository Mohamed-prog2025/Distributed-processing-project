from collections import deque
from .base import Algorithm


class BFSAlgorithm(Algorithm):
    name = "BFS"
    description = "Find shortest paths from multiple source nodes"

    def split(self, data, chunk_size):
        graph = data["graph"]
        raw_sources = data.get("sources", graph.get_nodes())

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        sources = list(dict.fromkeys(raw_sources))
        adjacency = graph.adj

        chunks = []
        for i in range(0, len(sources), chunk_size):
            chunks.append({
                "adjacency": adjacency,
                "sources": sources[i:i + chunk_size],
            })

        return chunks

    def process_chunk(self, chunk, state=None):
        adjacency = chunk["adjacency"]
        sources = chunk["sources"]
        results = {}

        for source in sources:
            if source not in adjacency:
                results[source] = {}
                continue

            distances = {source: 0}
            queue = deque([source])

            while queue:
                current = queue.popleft()
                current_dist = distances[current]
                for neighbor in adjacency.get(current, ()):
                    if neighbor not in distances:
                        distances[neighbor] = current_dist + 1
                        queue.append(neighbor)

            results[source] = distances

        return results

    def combine(self, partials):
        results = {}
        for partial in partials:
            results.update(partial)
        return results