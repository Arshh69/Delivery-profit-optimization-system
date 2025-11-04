# delivery_optimizer_final.py
import streamlit as st
import heapq
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import math
from itertools import permutations, combinations

# -----------------------------
# Utilities & Algorithms
# -----------------------------
def dijkstra(graph_adj, start):
    dist = {node: float('inf') for node in graph_adj}
    dist[start] = 0.0
    pq = [(0.0, start)]
    while pq:
        cd, u = heapq.heappop(pq)
        if cd > dist[u]:
            continue
        for v, w in graph_adj[u].items():
            nd = cd + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

def compute_pairwise_distances(graph_adj, nodes):
    """Return dict of dicts distances[u][v] via repeated Dijkstra."""
    distances = {}
    for u in nodes:
        distances[u] = dijkstra(graph_adj, u)
    # keep only requested pairs
    pruned = {u: {v: distances[u].get(v, float('inf')) for v in nodes} for u in nodes}
    return pruned

def greedy_rank(deliveries, per_km_cost):
    ranked = []
    for loc, data in deliveries.items():
        profit = data["profit"]
        dist = data["distance"]
        real_profit = profit - (dist * per_km_cost)
        ratio = real_profit / dist if dist > 0 else float('inf')
        ranked.append((loc, profit, dist, real_profit, ratio))
    ranked.sort(key=lambda x: x[4], reverse=True)
    return ranked

def knapsack_scaled(deliveries, max_distance, per_km_cost, scale=10):
    """
    Select subset to maximize total real profit given max_distance.
    distances are float -> scaled to integers for DP.
    real_profit = profit - (distance * per_km_cost)
    """
    items = []
    for loc, d in deliveries.items():
        rp = d["profit"] - (d["distance"] * per_km_cost)
        items.append((loc, rp, d["distance"], d["profit"]))
    n = len(items)
    W = int(round(max_distance * scale))
    dp = [[-1e18] * (W + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    scaled = [int(round(items[i][2] * scale)) for i in range(n)]
    vals = [items[i][1] for i in range(n)]

    for i in range(1, n + 1):
        wt = scaled[i - 1]
        val = vals[i - 1]
        for w in range(0, W + 1):
            # not take
            dp[i][w] = max(dp[i][w], dp[i - 1][w])
            # take
            if wt <= w and dp[i - 1][w - wt] > -1e17:
                dp[i][w] = max(dp[i][w], dp[i - 1][w - wt] + val)

    # find best w
    best_val = -1e18
    best_w = 0
    for w in range(0, W + 1):
        if dp[n][w] > best_val:
            best_val = dp[n][w]
            best_w = w

    # backtrack
    chosen = []
    w = best_w
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            loc = items[i - 1][0]
            chosen.append(loc)
            w -= scaled[i - 1]
    chosen.reverse()
    # best_val may be negative if costs exceed profit; allow that
    return best_val, chosen

# Held-Karp exact TSP for small n
def held_karp_tsp(dist_matrix, start):
    """
    dist_matrix: dict[u][v] distances
    start: starting node name
    returns: (best_distance, best_route_list starting at start)
    This solves TSP returning to start (closed tour). For open tour, caller can remove final leg.
    """
    nodes = [n for n in dist_matrix.keys() if n != start]
    n = len(nodes)
    if n == 0:
        return 0.0, [start]
    # map node to index
    idx = {nodes[i]: i for i in range(n)}
    # dp[mask][i] = min cost to reach nodes[i] with visited mask
    INF = float('inf')
    size = 1 << n
    dp = [[INF]*n for _ in range(size)]
    parent = [[-1]*n for _ in range(size)]

    # base
    for i, node in enumerate(nodes):
        dp[1 << i][i] = dist_matrix[start][node]

    for mask in range(size):
        for u in range(n):
            if not (mask & (1 << u)):
                continue
            for v in range(n):
                if mask & (1 << v):
                    continue
                new_mask = mask | (1 << v)
                alt = dp[mask][u] + dist_matrix[nodes[u]][nodes[v]]
                if alt < dp[new_mask][v]:
                    dp[new_mask][v] = alt
                    parent[new_mask][v] = u

    # close tour
    best_cost = INF
    last = -1
    full_mask = size - 1
    for i in range(n):
        cost = dp[full_mask][i] + dist_matrix[nodes[i]][start]
        if cost < best_cost:
            best_cost = cost
            last = i

    # reconstruct path
    route_nodes = []
    mask = full_mask
    cur = last
    while cur != -1:
        route_nodes.append(nodes[cur])
        prev = parent[mask][cur]
        mask = mask & ~(1 << cur)
        cur = prev
    route_nodes.reverse()
    route = [start] + route_nodes + [start]
    return best_cost, route

# Nearest neighbor + 2-opt
def nearest_neighbor(dist_matrix, start, targets):
    unvisited = set(targets)
    route = [start]
    curr = start
    while unvisited:
        nxt = min(unvisited, key=lambda x: dist_matrix[curr].get(x, float('inf')))
        route.append(nxt)
        unvisited.remove(nxt)
        curr = nxt
    return route

def route_distance(route, dist_matrix, return_to_start=False):
    total = 0.0
    for i in range(len(route)-1):
        total += dist_matrix[route[i]][route[i+1]]
    if return_to_start:
        total += dist_matrix[route[-1]][route[0]]
    return total

def two_opt(route, dist_matrix):
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best)-2):
            for j in range(i+1, len(best)-1):
                if j - i == 1:
                    continue
                newr = best[:i] + best[i:j+1][::-1] + best[j+1:]
                if route_distance(newr, dist_matrix, return_to_start=False) < route_distance(best, dist_matrix, return_to_start=False):
                    best = newr
                    improved = True
        # loop until no improvement
    return best

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Delivery Route Optimizer (DAA)", page_icon="🚚", layout="wide")
st.title("🚚 Delivery Route Optimizer — Dijkstra + Knapsack + TSP")
st.write("Add dispatch and deliveries (float distances allowed). Choose One-way or Round-trip. "
         "Knapsack selects best subset (maximize real profit), then TSP/heuristic finds visiting order. "
         "Dijkstra distances are shown for demo (Option A model).")

# session
if "deliveries" not in st.session_state:
    st.session_state.deliveries = {}
if "dispatch" not in st.session_state:
    st.session_state.dispatch = ""

# left panel inputs
left, right = st.columns([1,2])

with left:
    st.subheader("Configuration")
    dispatch_name = st.text_input("Dispatch point name", value=st.session_state.dispatch)
    if st.button("Set Dispatch Name"):
        if dispatch_name.strip() == "":
            st.warning("Enter valid dispatch name.")
        else:
            st.session_state.dispatch = dispatch_name.strip()
            st.success(f"Dispatch set: {st.session_state.dispatch}")

    st.markdown("---")
    st.subheader("Add Delivery (float values)")
    loc = st.text_input("Location name (unique)", key="loc_in")
    profit = st.number_input("Profit (₹)", min_value=0.0, value=100.0, step=1.0, key="profit_in")
    distance = st.number_input("Distance from Dispatch (km)", min_value=0.0, value=5.0, step=0.1, key="dist_in")
    per_km = st.number_input("Travel cost per km (₹)", min_value=0.0, value=10.0, step=0.5)

    if st.button("Add Delivery"):
        if not st.session_state.dispatch:
            st.warning("Set a dispatch name first.")
        elif not loc.strip():
            st.warning("Enter valid location name.")
        else:
            travel_cost = float(distance) * float(per_km)
            real_profit = float(profit) - travel_cost
            st.session_state.deliveries[loc.strip()] = {
                "profit": float(profit),
                "distance": float(distance),
                "cost": travel_cost,
                "real_profit": real_profit
            }
            st.success(f"Added {loc.strip()} (profit ₹{profit}, dist {distance} km, real profit ₹{real_profit:.2f})")

    if st.button("Clear All"):
        st.session_state.deliveries = {}
        st.session_state.dispatch = ""
        st.info("Cleared deliveries and dispatch name.")

with right:
    st.subheader("Current Deliveries & Parameters")
    if st.session_state.deliveries:
        df_show = pd.DataFrame([
            {"Location": k,
             "Profit (₹)": v["profit"],
             "Distance (km)": v["distance"],
             "Travel Cost (₹)": round(v["cost"],2),
             "Real Profit (₹)": round(v["real_profit"],2)}
            for k, v in st.session_state.deliveries.items()
        ])
        st.dataframe(df_show, use_container_width=True)
    else:
        st.info("No deliveries yet. Add deliveries on the left.")

    st.markdown("---")
    st.subheader("Optimization Options")
    max_distance = st.slider("Driver's available travel distance (km)", 1.0, 500.0, 50.0, step=0.5)
    trip_mode = st.radio("Trip mode", ("One-way (do not return)", "Round-trip (return to dispatch)"))
    run_opt = st.button("Optimize (Knapsack + TSP)")

# Run optimization
if run_opt:
    if not st.session_state.dispatch:
        st.warning("Set dispatch point first.")
    elif not st.session_state.deliveries:
        st.warning("Add at least one delivery.")
    else:
        deliveries = st.session_state.deliveries.copy()
        dispatch = st.session_state.dispatch
        # build star adjacency (dispatch <-> each loc)
        graph_adj = {dispatch: {}}
        for loc in deliveries:
            graph_adj[loc] = {}
        for loc, d in deliveries.items():
            graph_adj[dispatch][loc] = d["distance"]
            graph_adj[loc][dispatch] = d["distance"]

        # Dijkstra (for demo) from dispatch
        dijk = dijkstra(graph_adj, dispatch)
        st.subheader("🔎 Dijkstra distances from dispatch")
        dijk_df = pd.DataFrame([
            {"Location": loc, "Dijkstra Distance (km)": round(dijk.get(loc, float('inf')), 2)}
            for loc in deliveries.keys()
        ])
        st.table(dijk_df)

        # Recompute real_profit using per_km (allow user to change per_km by editing last added; use stored cost)
        # For consistency, use the stored real_profit (computed at insert). If you want to recompute with a new per_km,
        # you'd need to ask user and recompute here.
        # Knapsack uses stored distance and stored real_profit.
        best_val, chosen = knapsack_scaled(deliveries, max_distance, per_km, scale=10)

        st.subheader("📋 Knapsack Selection (subset to maximize real profit under distance limit)")
        st.write(f"Chosen deliveries: {chosen if chosen else 'None'}")
        st.write(f"Knapsack total real profit: ₹{best_val:.2f}")

        # For chosen subset compute pairwise distances (via graph_adj + dijkstra)
        nodes_for_tsp = [dispatch] + chosen  # include dispatch for pairwise
        pairwise = compute_pairwise_distances(graph_adj, nodes_for_tsp)

        # build distance matrix for TSP (only nodes in chosen)
        # We want distances between dispatch and chosen and among chosen.
        # pairwise contains those values.
        # TSP nodes list = dispatch + chosen
        tsp_nodes = nodes_for_tsp[:]  # start + chosen

        # If no chosen items, just display nothing
        if not chosen:
            st.warning("No deliveries selected by knapsack under the distance limit.")
        else:
            # Build dist_matrix for TSP: dict of dicts
            dist_matrix = {u: {v: pairwise[u].get(v, float('inf')) for v in tsp_nodes} for u in tsp_nodes}

            # Solve TSP: if len(chosen) <= 10 use Held-Karp for optimal (closed tour),
            # otherwise use heuristic (nearest neighbor + 2-opt)
            k = len(chosen)
            st.subheader("🚦 Route computation (TSP)")

            # For one-way we want an open path starting at dispatch and visiting all chosen (no return)
            # Held-Karp returns closed tour (start...start). We'll adapt.
            if k <= 10:
                # Use Held-Karp (closed) then convert to one-way if needed by dropping last leg
                hk_cost, hk_route = held_karp_tsp(dist_matrix, dispatch)
                if trip_mode.startswith("Round"):
                    route = hk_route  # closed route
                    total_distance = hk_cost
                else:
                    # find best open route by removing final return leg
                    # hk_route is [dispatch, a,b,...,dispatch]
                    route = hk_route[:-1]  # drop last dispatch
                    # total_distance is sum of edges along route without return
                    total_distance = route_distance(route, dist_matrix, return_to_start=False)
                st.write("Used Held-Karp (optimal) TSP.")
            else:
                # heuristic
                nn_route = nearest_neighbor(dist_matrix, dispatch, chosen)
                # nearest_neighbor doesn't return to start; add return if round trip
                route = nn_route[:] if not trip_mode.startswith("Round") else nn_route + [dispatch]
                # improve with 2-opt (only on sequence excluding dispatch endpoints)
                # create route for 2-opt: keep dispatch at start, then optimize middle
                opt_route = [dispatch] + nn_route[1:] if len(nn_route) > 1 else nn_route
                # For simplicity run 2-opt on full route (it expects no return)
                improved = two_opt(nn_route, dist_matrix) if len(nn_route) > 2 else nn_route
                if trip_mode.startswith("Round"):
                    route = improved + [dispatch]
                else:
                    route = improved
                total_distance = route_distance(route, dist_matrix, return_to_start=trip_mode.startswith("Round"))
                st.write("Used heuristic (Nearest Neighbor + 2-opt).")

            # compute totals
            total_travel_cost = total_distance * per_km
            total_profit_raw = sum(deliveries[l]["profit"] for l in chosen)
            final_real_profit = total_profit_raw - total_travel_cost

            st.markdown("**Route result**")
            st.write(" → ".join(route))
            st.write(f"Total route distance: {total_distance:.2f} km")
            st.write(f"Total travel cost (@ ₹{per_km}/km): ₹{total_travel_cost:.2f}")
            st.write(f"Total profit from deliveries: ₹{total_profit_raw:.2f}")
            st.success(f"Final Real Profit (profit - travel cost): ₹{final_real_profit:.2f}")

            # Show table of chosen with details
            chosen_df = pd.DataFrame([
                {"Location": loc,
                 "Profit (₹)": deliveries[loc]["profit"],
                 "Declared Distance (km)": deliveries[loc]["distance"],
                 "Declared Travel Cost (₹)": round(deliveries[loc]["cost"],2),
                 "Declared Real Profit (₹)": round(deliveries[loc]["real_profit"],2)}
                for loc in chosen
            ])
            st.subheader("📚 Chosen deliveries details")
            st.dataframe(chosen_df, use_container_width=True)

            # Graph: draw nodes and highlight route edges
            st.subheader("📍 Route Graph (Dispatch red, chosen green, others blue)")
            G = nx.Graph()
            # add all nodes
            G.add_node(dispatch)
            for loc in deliveries:
                G.add_node(loc)
                G.add_edge(dispatch, loc, weight=deliveries[loc]["distance"])
            pos = nx.spring_layout(G, seed=42)
            colors = []
            for n in G.nodes():
                if n == dispatch:
                    colors.append("red")
                elif n in chosen:
                    colors.append("limegreen")
                else:
                    colors.append("skyblue")

            plt.figure(figsize=(8,5))
            nx.draw(G, pos, with_labels=True, node_color=colors, node_size=900, font_weight="bold")
            labels = nx.get_edge_attributes(G, 'weight')
            nx.draw_networkx_edge_labels(G, pos, edge_labels={k: f"{v:.2f}" for k,v in labels.items()})

            # draw route edges in bold red
            route_edges = [(route[i], route[i+1]) for i in range(len(route)-1)]
            nx.draw_networkx_edges(G, pos, edgelist=route_edges, edge_color='darkred', width=2.5)
            st.pyplot(plt)

# End of app
