# delivery_optimizer_core.py
import heapq
from itertools import combinations

# ------------------------------------------------------
# Dijkstra Algorithm - Single Source Shortest Path
# ------------------------------------------------------
def dijkstra(graph, start):
    dist = {node: float('inf') for node in graph}
    dist[start] = 0
    pq = [(0, start)]

    while pq:
        current_dist, current_node = heapq.heappop(pq)
        if current_dist > dist[current_node]:
            continue

        for neighbor, weight in graph[current_node]:
            distance = current_dist + weight
            if distance < dist[neighbor]:
                dist[neighbor] = distance
                heapq.heappush(pq, (distance, neighbor))

    return dist

# ------------------------------------------------------
# 0/1 Knapsack (DP) - Select Deliveries under Capacity
# ------------------------------------------------------
def knapsack(deliveries, capacity):
    n = len(deliveries)
    dp = [[0]*(capacity+1) for _ in range(n+1)]

    for i in range(1, n+1):
        w = deliveries[i-1]["weight"]
        v = deliveries[i-1]["value"]
        for cap in range(1, capacity+1):
            if w <= cap:
                dp[i][cap] = max(v + dp[i-1][cap-w], dp[i-1][cap])
            else:
                dp[i][cap] = dp[i-1][cap]

    # Reconstruct chosen items
    selected = []
    cap = capacity
    for i in range(n, 0, -1):
        if dp[i][cap] != dp[i-1][cap]:
            selected.append(deliveries[i-1])
            cap -= deliveries[i-1]["weight"]
    selected.reverse()

    return selected, dp[n][capacity]

# ------------------------------------------------------
# Nearest Neighbor - Route Planning (TSP heuristic)
# ------------------------------------------------------
def nearest_neighbor_route(dist_matrix, start, nodes):
    route = [start]
    unvisited = set(nodes)
    current = start

    while unvisited:
        next_node = min(unvisited, key=lambda x: dist_matrix[current][x])
        route.append(next_node)
        unvisited.remove(next_node)
        current = next_node

    route.append(start)
    return route

# ------------------------------------------------------
# Example Scenario
# ------------------------------------------------------
if __name__ == "__main__":
    # Graph: adjacency list
    graph = {
        'Depot': [('A', 4), ('B', 2)],
        'A': [('Depot', 4), ('C', 3), ('D', 5)],
        'B': [('Depot', 2), ('C', 6)],
        'C': [('A', 3), ('B', 6), ('D', 2)],
        'D': [('A', 5), ('C', 2)]
    }

    # Deliveries (weight, value, node)
    deliveries = [
        {"id": 1, "node": "A", "weight": 2, "value": 50},
        {"id": 2, "node": "B", "weight": 1, "value": 30},
        {"id": 3, "node": "C", "weight": 3, "value": 70},
        {"id": 4, "node": "D", "weight": 2, "value": 40},
    ]

    capacity = 4
    start_node = "Depot"

    print("\n🚚 DELIVERY ROUTE OPTIMIZER (Algorithmic Core)\n")

    # Step 1: Compute shortest distances
    dist_matrix = {node: dijkstra(graph, node) for node in graph}
    print("✅ Shortest-path distances computed.")

    # Step 2: Choose best deliveries (Knapsack)
    selected, total_value = knapsack(deliveries, capacity)
    print(f"\n📦 Selected Deliveries (max capacity {capacity}):")
    for d in selected:
        print(f"  → Node {d['node']} | Weight={d['weight']} | Value={d['value']}")
    print(f"Total Value: {total_value}")

    # Step 3: Plan route (Nearest Neighbor)
    selected_nodes = [d["node"] for d in selected]
    route = nearest_neighbor_route(dist_matrix, start_node, selected_nodes)
    total_distance = sum(dist_matrix[route[i]][route[i+1]] for i in range(len(route)-1))

    print(f"\n🗺️  Optimal Route (Nearest Neighbor): {' → '.join(route)}")
    print(f"Total Route Distance: {total_distance}")
