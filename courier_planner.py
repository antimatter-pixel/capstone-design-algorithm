#!/usr/bin/env python3
"""
Intelligent Courier Planning System
====================================
Design and Analysis of Algorithms - Capstone Project

This system integrates four algorithmic paradigms to solve the urban courier delivery problem:
  1. Graph Algorithms      : Adjacency graph representation, Dijkstra's Single-Source Shortest Path,
                             and full road transit reconstruction.
  2. Sorting Algorithms    : Custom Merge Sort and Quick Sort for parcel prioritization by
                             delivery deadline (EDD) and priority urgency.
  3. Dynamic Programming   : 0/1 Knapsack for capacity-constrained box filling and optimal value selection;
                             Held-Karp bitmask DP for exact TSP verification on small instances.
  4. Approximation / TSP   : Nearest-Neighbor heuristic (greedy TSP approximation), 2-Opt local search refinement,
                             and MST-based 2-approximation.
"""

from __future__ import annotations
import argparse
import csv
import heapq
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ============================================================================
# PHASE 1: DATA STRUCTURES & PROBLEM DESIGN
# ============================================================================

@dataclass
class DeliveryPoint:
    """Represents a customer location or depot in the delivery network."""
    point_id: int
    x: float
    y: float
    name: str
    address: str = ""

    def coordinates(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass
class Parcel:
    """
    Represents an item to be delivered.
    Attributes:
      pid         : Unique parcel identifier
      dest        : Destination delivery point ID (corresponds to DeliveryPoint.point_id)
      weight      : Weight in kilograms (integer or rounded float for DP)
      priority    : Urgency score (1=standard, 5=high, 10=critical)
      deadline    : Delivery deadline hour (e.g. 1 to 12 hours from shift start)
      customer    : Customer name or reference tag
    """
    pid: int
    dest: int
    weight: int
    priority: int
    deadline: int = 12
    customer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoadGraph:
    """Weighted road network represented using adjacency lists."""
    points: Dict[int, DeliveryPoint]
    adj: Dict[int, Dict[int, float]]

    @classmethod
    def generate_random(cls, num_points: int, rng: random.Random, k_neighbors: int = 3) -> "RoadGraph":
        """
        Generates a connected random geometric graph with Euclidean distances
        scaled by a random road curvature factor (1.0 to 1.35).
        Node 0 is always designated as the Central Depot.
        """
        pts: Dict[int, DeliveryPoint] = {}
        # Node 0 is Depot (centered in city)
        pts[0] = DeliveryPoint(0, 50.0, 50.0, "Central Logistics Depot", "0 Depot Ave")

        # Customer nodes
        for i in range(1, num_points):
            pts[i] = DeliveryPoint(
                point_id=i,
                x=round(rng.uniform(5.0, 95.0), 2),
                y=round(rng.uniform(5.0, 95.0), 2),
                name=f"Customer Point {i}",
                address=f"Location #{i}, City Zone {i % 4 + 1}"
            )

        adj: Dict[int, Dict[int, float]] = {i: {} for i in range(num_points)}

        def distance(a: int, b: int) -> float:
            p1, p2 = pts[a], pts[b]
            return math.hypot(p1.x - p2.x, p1.y - p2.y)

        def add_road(a: int, b: int) -> None:
            if a == b:
                return
            road_factor = rng.uniform(1.05, 1.30)
            cost = round(distance(a, b) * road_factor, 2)
            adj[a][b] = cost
            adj[b][a] = cost

        # Connect each node to its k nearest neighbors
        for i in range(num_points):
            neighbors = sorted((j for j in range(num_points) if j != i), key=lambda x: distance(i, x))
            for j in neighbors[:k_neighbors]:
                add_road(i, j)
            # Ensure connectivity to previous node set
            if i > 0 and not any(j < i for j in adj[i]):
                closest_prev = min(range(i), key=lambda x: distance(i, x))
                add_road(i, closest_prev)

        return cls(points=pts, adj=adj)


# ============================================================================
# PHASE 2: SORTING & PACKAGE PRIORITIZATION
# ============================================================================

def merge_sort(items: List[Any], key: Callable[[Any], Any] = lambda x: x) -> List[Any]:
    """
    Custom Merge Sort algorithm.
    Time Complexity: O(n log n) best/average/worst case.
    Space Complexity: O(n) auxiliary.
    Stable: preserves relative order of equal keys.
    """
    if len(items) <= 1:
        return list(items)

    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)

    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def quick_sort(items: List[Any], key: Callable[[Any], Any] = lambda x: x) -> List[Any]:
    """
    Custom Quick Sort algorithm with 3-way partitioning (Dutch National Flag)
    to handle duplicate keys efficiently.
    Average Time Complexity: O(n log n).
    """
    if len(items) <= 1:
        return list(items)

    pivot = key(items[len(items) // 2])
    less = [x for x in items if key(x) < pivot]
    equal = [x for x in items if key(x) == pivot]
    greater = [x for x in items if key(x) > pivot]

    return quick_sort(less, key) + equal + quick_sort(greater, key)


def prioritize_parcels(parcels: List[Parcel], strategy: str = "deadline_priority") -> List[Parcel]:
    """
    Sorts parcels based on operational prioritization strategies.
    Strategies:
      - 'deadline_priority': Earliest Deadline First (EDD), tie-break with priority (desc), weight (asc)
      - 'priority_deadline': Highest Priority first, tie-break with deadline (asc), weight (asc)
      - 'priority_weight'  : Priority descending, tie-break with weight ascending
    """
    if strategy == "deadline_priority":
        # Key: (deadline ASC, priority DESC, weight ASC)
        return merge_sort(parcels, key=lambda p: (p.deadline, -p.priority, p.weight))
    elif strategy == "priority_deadline":
        return merge_sort(parcels, key=lambda p: (-p.priority, p.deadline, p.weight))
    elif strategy == "priority_weight":
        return merge_sort(parcels, key=lambda p: (-p.priority, p.weight))
    else:
        raise ValueError(f"Unknown prioritization strategy: {strategy}")


# ============================================================================
# PHASE 2: DYNAMIC PROGRAMMING - 0/1 KNAPSACK FOR VEHICLE PACKING
# ============================================================================

@dataclass
class KnapsackResult:
    selected_parcels: List[Parcel]
    total_value: int
    total_weight: int
    capacity: int
    dp_table: List[List[int]]
    item_count: int

    def print_dp_subtable(self, max_items: int = 8, max_weight_cols: int = 15) -> str:
        """
        Formats a legible representation of the DP recurrence table for reports & evaluation.
        DP[i][w] = maximum total priority attainable with first i items and capacity w.
        """
        lines = []
        rows = min(len(self.dp_table), max_items + 1)
        step = max(1, (self.capacity + 1) // max_weight_cols)
        weight_cols = list(range(0, self.capacity + 1, step))
        if weight_cols[-1] != self.capacity:
            weight_cols.append(self.capacity)

        header = f"{'Item (i)':<18} | " + " | ".join(f"W={w:2d}" for w in weight_cols)
        lines.append(header)
        lines.append("-" * len(header))

        lines.append(f"{'Init (i=0)':<18} | " + " | ".join(f"{self.dp_table[0][w]:4d}" for w in weight_cols))
        for i in range(1, rows):
            p = self.selected_parcels[i - 1] if i - 1 < len(self.selected_parcels) else None
            label = f"P{i} (wt={p.weight if p else '?'}, v={p.priority if p else '?'})"
            row_str = f"{label:<18} | " + " | ".join(f"{self.dp_table[i][w]:4d}" for w in weight_cols)
            lines.append(row_str)

        if len(self.dp_table) > rows:
            lines.append(f"... [{len(self.dp_table) - rows} more parcel items in DP state table]")
        return "\n".join(lines)


def knapsack_01(items: List[Parcel], capacity: int) -> KnapsackResult:
    """
    Solves 0/1 Knapsack using Dynamic Programming.
    Objective: Maximize sum of parcel priorities without exceeding vehicle capacity.
    Recurrence:
      DP[i][w] = DP[i-1][w]                                    if item[i].weight > w
               = max(DP[i-1][w], DP[i-1][w - weight_i] + val_i) otherwise
    Time Complexity: O(n * W)
    Space Complexity: O(n * W) for full state table and backtracking.
    """
    n = len(items)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        item = items[i - 1]
        w_i = item.weight
        v_i = item.priority
        for w in range(capacity + 1):
            if w_i <= w:
                include_val = dp[i - 1][w - w_i] + v_i
                exclude_val = dp[i - 1][w]
                dp[i][w] = include_val if include_val > exclude_val else exclude_val
            else:
                dp[i][w] = dp[i - 1][w]

    # Backtracking to reconstruct optimal subset
    selected: List[Parcel] = []
    curr_w = capacity
    for i in range(n, 0, -1):
        if dp[i][curr_w] != dp[i - 1][curr_w]:
            selected.append(items[i - 1])
            curr_w -= items[i - 1].weight

    selected.reverse()
    total_val = dp[n][capacity]
    total_wt = sum(p.weight for p in selected)

    return KnapsackResult(
        selected_parcels=selected,
        total_value=total_val,
        total_weight=total_wt,
        capacity=capacity,
        dp_table=dp,
        item_count=n
    )


# ============================================================================
# PHASE 3: GRAPH PROCESSING & SHORTEST PATHS (DIJKSTRA)
# ============================================================================

def dijkstra_shortest_path(adj: Dict[int, Dict[int, float]], src: int) -> Tuple[Dict[int, float], Dict[int, int]]:
    """
    Computes single-source shortest paths using Dijkstra's Algorithm with a min-heap priority queue.
    Time Complexity: O((V + E) log V).
    Returns:
      dist: Dict[node, shortest_distance]
      prev: Dict[node, predecessor_node] for path reconstruction
    """
    dist: Dict[int, float] = {v: math.inf for v in adj}
    prev: Dict[int, int] = {}
    dist[src] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, src)]

    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u]:
            continue

        for v, weight in adj[u].items():
            cost = d_u + weight
            if cost < dist[v]:
                dist[v] = cost
                prev[v] = u
                heapq.heappush(pq, (cost, v))

    return dist, prev


def reconstruct_road_path(prev_map: Dict[int, int], source: int, target: int) -> List[int]:
    """Reconstructs the full sequence of graph vertices traversed between source and target."""
    if source == target:
        return [source]
    path = [target]
    curr = target
    while curr != source:
        if curr not in prev_map:
            raise ValueError(f"No path exists from {source} to {target}")
        curr = prev_map[curr]
        path.append(curr)
    return path[::-1]


def compute_all_pairs_shortest_paths(adj: Dict[int, Dict[int, float]]) -> Tuple[Dict[int, Dict[int, float]], Dict[int, Dict[int, int]]]:
    """
    Computes all-pairs shortest paths by executing Dijkstra from each node.
    Returns:
      all_dist[u][v] -> shortest travel distance
      all_prev[u][v] -> predecessor map for paths rooted at u
    """
    all_dist: Dict[int, Dict[int, float]] = {}
    all_prev: Dict[int, Dict[int, int]] = {}
    for node in adj:
        d, p = dijkstra_shortest_path(adj, node)
        all_dist[node] = d
        all_prev[node] = p
    return all_dist, all_prev


# ============================================================================
# PHASE 3: ROUTE PLANNING & TSP APPROXIMATION
# ============================================================================

def nearest_neighbor_tsp(cost_matrix: List[List[float]], start_idx: int = 0) -> Tuple[float, List[int]]:
    """
    Nearest-Neighbor Heuristic for the Traveling Salesperson Problem (TSP).
    Required by Phase 3:
      - Starts at the Depot (start_idx = 0).
      - At each step, selects the closest unvisited customer stop.
      - Returns back to Depot upon completing all deliveries.
    Time Complexity: O(k^2) where k is number of stops.
    Returns:
      (total_tour_distance, tour_index_list)
    """
    k = len(cost_matrix)
    if k <= 1:
        return 0.0, [0, 0]

    visited = [False] * k
    visited[start_idx] = True
    tour = [start_idx]
    current = start_idx
    total_cost = 0.0

    for _ in range(k - 1):
        nearest_node = -1
        nearest_dist = math.inf
        for nxt in range(k):
            if not visited[nxt] and cost_matrix[current][nxt] < nearest_dist:
                nearest_dist = cost_matrix[current][nxt]
                nearest_node = nxt

        if nearest_node == -1:
            break
        visited[nearest_node] = True
        tour.append(nearest_node)
        total_cost += nearest_dist
        current = nearest_node

    # Complete tour back to start node
    total_cost += cost_matrix[current][start_idx]
    tour.append(start_idx)
    return total_cost, tour


def two_opt_refinement(tour: List[int], cost_matrix: List[List[float]], max_iterations: int = 200) -> Tuple[float, List[int]]:
    """
    2-Opt local search refinement for TSP.
    Removes edge crossings by iteratively reversing sub-tours that yield distance improvements.
    Time Complexity: O(iterations * k^2).
    """
    best_tour = list(tour)
    k = len(best_tour)

    def calc_length(t: List[int]) -> float:
        return sum(cost_matrix[t[i]][t[i + 1]] for i in range(len(t) - 1))

    best_distance = calc_length(best_tour)
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1
        for i in range(1, k - 2):
            for j in range(i + 1, k - 1):
                # Delta calculation
                a, b = best_tour[i - 1], best_tour[i]
                c, d = best_tour[j], best_tour[j + 1]
                old_edges = cost_matrix[a][b] + cost_matrix[c][d]
                new_edges = cost_matrix[a][c] + cost_matrix[b][d]
                if new_edges < old_edges - 1e-6:
                    best_tour[i:j + 1] = reversed(best_tour[i:j + 1])
                    best_distance = best_distance - old_edges + new_edges
                    improved = True
                    break
            if improved:
                break

    return best_distance, best_tour


def held_karp_exact_tsp(cost_matrix: List[List[float]]) -> Tuple[float, List[int]]:
    """
    Held-Karp Dynamic Programming Algorithm for Exact TSP with Bitmasking.
    Used for small instances (stops <= 12) as a gold standard to compute
    approximation ratios of Nearest-Neighbor.
    Time Complexity: O(2^m * m^2) where m = num_stops - 1.
    """
    n = len(cost_matrix)
    m = n - 1
    if m <= 0:
        return 0.0, [0, 0]

    num_subsets = 1 << m
    INF = math.inf
    # dp[mask][j]: min cost to visit subset `mask` ending at node j+1
    dp = [[INF] * m for _ in range(num_subsets)]
    parent = [[-1] * m for _ in range(num_subsets)]

    # Base cases: direct from depot (0) to each customer
    for j in range(m):
        dp[1 << j][j] = cost_matrix[0][j + 1]

    # Iterate over subset bitmasks
    for mask in range(1, num_subsets):
        for j in range(m):
            if not ((mask >> j) & 1) or dp[mask][j] == INF:
                continue
            for k in range(m):
                if (mask >> k) & 1:
                    continue
                next_mask = mask | (1 << k)
                cand_cost = dp[mask][j] + cost_matrix[j + 1][k + 1]
                if cand_cost < dp[next_mask][k]:
                    dp[next_mask][k] = cand_cost
                    parent[next_mask][k] = j

    full_mask = num_subsets - 1
    best_cost = INF
    last_node = -1
    for j in range(m):
        cost_back_to_depot = dp[full_mask][j] + cost_matrix[j + 1][0]
        if cost_back_to_depot < best_cost:
            best_cost = cost_back_to_depot
            last_node = j

    # Tour reconstruction
    order = []
    curr_mask = full_mask
    curr_j = last_node
    while curr_j != -1:
        order.append(curr_j + 1)
        prev_j = parent[curr_mask][curr_j]
        curr_mask ^= (1 << curr_j)
        curr_j = prev_j

    tour = [0] + order[::-1] + [0]
    return best_cost, tour


def mst_2approx_tsp(cost_matrix: List[List[float]]) -> Tuple[float, List[int]]:
    """
    MST-based 2-Approximation for metric TSP (Prim's algorithm + DFS preorder tree walk).
    Guaranteed approximation ratio <= 2.0 under triangle inequality.
    """
    n = len(cost_matrix)
    in_tree = [False] * n
    min_edge = [math.inf] * n
    parent = [-1] * n
    min_edge[0] = 0.0
    tree_adj: Dict[int, List[int]] = {i: [] for i in range(n)}

    for _ in range(n):
        u = min((i for i in range(n) if not in_tree[i]), key=lambda i: min_edge[i])
        in_tree[u] = True
        if parent[u] != -1:
            tree_adj[parent[u]].append(u)

        for v in range(n):
            if not in_tree[v] and cost_matrix[u][v] < min_edge[v]:
                min_edge[v] = cost_matrix[u][v]
                parent[v] = u

    # Preorder traversal with shortcutting
    tour = []
    stack = [0]
    while stack:
        curr = stack.pop()
        tour.append(curr)
        for child in reversed(tree_adj[curr]):
            stack.append(child)
    tour.append(0)

    total_dist = sum(cost_matrix[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))
    return total_dist, tour


# ============================================================================
# PHASE 1-3: INTEGRATED TRIP PLANNING & PACKING LOGIC
# ============================================================================

@dataclass
class VehicleTrip:
    vehicle_id: int
    loaded_parcels: List[Parcel]
    packing_order_lifo: List[Parcel]
    stop_sequence: List[int]
    full_road_path: List[int]
    route_distance: float
    total_weight: int
    capacity: int
    total_priority: int
    algorithm_used: str
    approx_ratio_vs_exact: Optional[float] = None


@dataclass
class MasterDeliveryPlan:
    trips: List[VehicleTrip]
    deferred_parcels: List[Parcel]
    total_distance: float
    total_priority_delivered: float
    total_system_priority: float
    fleet_utilization_pct: float


def plan_courier_operations(
    parcels: List[Parcel],
    road_graph: RoadGraph,
    num_vehicles: int = 3,
    vehicle_capacity: int = 50,
    sort_strategy: str = "deadline_priority",
    use_2opt: bool = True,
    exact_tsp_limit: int = 10,
    verbose: bool = True
) -> MasterDeliveryPlan:
    """
    Executes the complete integrated intelligent courier planning pipeline:
      1. Precompute all-pairs shortest paths on road graph via Dijkstra.
      2. Prioritize parcels using custom Merge Sort (EDD / urgency).
      3. For each available vehicle:
         a. Select optimal payload via 0/1 Knapsack Dynamic Programming.
         b. Extract distinct customer delivery points.
         c. Build metric cost matrix using Dijkstra shortest distances.
         d. Determine route using Nearest-Neighbor TSP approximation (+ optional 2-Opt refinement).
         e. Compare against Held-Karp exact TSP if stop count <= exact_tsp_limit.
         f. Determine LIFO truck packing order: parcels for earlier delivery stops
            are packed LAST so they are accessible first at the vehicle doors.
         g. Reconstruct full turn-by-turn road paths.
      4. Aggregate overall delivery metrics and deferred items.
    """
    # 1. Dijkstra All-Pairs
    all_dist, all_prev = compute_all_pairs_shortest_paths(road_graph.adj)

    # 2. Prioritization
    pending_parcels = prioritize_parcels(parcels, strategy=sort_strategy)

    trips: List[VehicleTrip] = []
    total_dist = 0.0
    total_priority_delivered = 0
    total_capacity_available = num_vehicles * vehicle_capacity
    total_weight_loaded = 0

    if verbose:
        print("=" * 78)
        print(" INTELLIGENT COURIER PLANNING SYSTEM - EXECUTION PIPELINE")
        print("=" * 78)
        print(f"Total Parcels    : {len(parcels)} | Total Weight: {sum(p.weight for p in parcels)} kg")
        print(f"Fleet Dimensions : {num_vehicles} vehicle(s) x {vehicle_capacity} kg capacity")
        print(f"Prioritization   : {sort_strategy}")
        print("=" * 78)

    for vid in range(1, num_vehicles + 1):
        if not pending_parcels:
            break

        # 3a. DP Knapsack for vehicle vid
        knap_res = knapsack_01(pending_parcels, vehicle_capacity)
        selected_parcels = knap_res.selected_parcels

        if not selected_parcels:
            if verbose:
                print(f"[Vehicle {vid}] Insufficient capacity to load any remaining parcel.")
            break

        # Remove loaded parcels from pending list
        selected_pids = {p.pid for p in selected_parcels}
        pending_parcels = [p for p in pending_parcels if p.pid not in selected_pids]

        # 3b. Extract unique delivery stops
        unique_stops = sorted(list({p.dest for p in selected_parcels}))
        # Sub-graph nodes: 0 (depot) followed by unique delivery stops
        tour_nodes = [0] + unique_stops
        node_idx_map = {node_id: idx for idx, node_id in enumerate(tour_nodes)}
        k = len(tour_nodes)

        # 3c. Cost matrix for tour nodes based on Dijkstra shortest paths
        cost_matrix = [[all_dist[u][v] for v in tour_nodes] for u in tour_nodes]

        # 3d. Nearest-Neighbor TSP Approximation
        nn_dist, nn_tour_indices = nearest_neighbor_tsp(cost_matrix, start_idx=0)
        final_dist = nn_dist
        final_tour_indices = nn_tour_indices
        algo_name = "Nearest-Neighbor TSP (Approx)"

        if use_2opt and k > 3:
            opt_dist, opt_tour_indices = two_opt_refinement(nn_tour_indices, cost_matrix)
            if opt_dist < final_dist - 1e-4:
                final_dist = opt_dist
                final_tour_indices = opt_tour_indices
                algo_name = "Nearest-Neighbor + 2-Opt Refinement"

        # Compare with Exact Held-Karp if small
        approx_ratio = None
        if (k - 1) <= exact_tsp_limit:
            hk_dist, _ = held_karp_exact_tsp(cost_matrix)
            if hk_dist > 0:
                approx_ratio = round(final_dist / hk_dist, 4)

        # Map tour indices back to node IDs
        stop_sequence = [tour_nodes[idx] for idx in final_tour_indices]

        # 3e. Reconstruct full turn-by-turn road paths between consecutive stops
        full_road_path = [0]
        for step_i in range(len(stop_sequence) - 1):
            src_node = stop_sequence[step_i]
            dst_node = stop_sequence[step_i + 1]
            segment = reconstruct_road_path(all_prev[src_node], src_node, dst_node)
            full_road_path.extend(segment[1:])

        # 3f. LIFO Packing Order: Delivery stops sequence in order
        customer_delivery_order = [s for s in stop_sequence[1:-1]]
        # A parcel delivering to the last stop should be loaded first (deep inside van);
        # A parcel delivering to the first stop should be loaded last (near van door).
        # Packing key: reverse of customer stop index
        def lifo_key(p: Parcel) -> int:
            try:
                stop_idx = customer_delivery_order.index(p.dest)
            except ValueError:
                stop_idx = 0
            return -stop_idx

        packing_order = merge_sort(selected_parcels, key=lifo_key)

        trip = VehicleTrip(
            vehicle_id=vid,
            loaded_parcels=selected_parcels,
            packing_order_lifo=packing_order,
            stop_sequence=stop_sequence,
            full_road_path=full_road_path,
            route_distance=round(final_dist, 2),
            total_weight=knap_res.total_weight,
            capacity=vehicle_capacity,
            total_priority=knap_res.total_value,
            algorithm_used=algo_name,
            approx_ratio_vs_exact=approx_ratio
        )
        trips.append(trip)
        total_dist += trip.route_distance
        total_priority_delivered += trip.total_priority
        total_weight_loaded += trip.total_weight

        if verbose:
            print(f"\n TRIP #{vid} - VEHICLE {vid} SPECIFICATION")
            print("-" * 55)
            print(f" Payload       : {trip.total_weight}/{vehicle_capacity} kg ({trip.total_weight / vehicle_capacity * 100:.1f}%) | Total Priority: {trip.total_priority}")
            print(f" Parcels Loaded: {[f'P{p.pid}(dest={p.dest}, wt={p.weight}kg, pri={p.priority}, dline={p.deadline}h)' for p in selected_parcels]}")
            print(f" LIFO Pack Box : {[f'P{p.pid}->Stop{p.dest}' for p in trip.packing_order_lifo]} (Door -> Rear)")
            print(f" Stop Sequence : {' -> '.join(f'Node_{s}' for s in trip.stop_sequence)}")
            print(f" Full Road Path: {' -> '.join(str(n) for n in trip.full_road_path)}")
            ratio_str = f" | Approx Ratio vs Exact OPT: {trip.approx_ratio_vs_exact:.3f}" if trip.approx_ratio_vs_exact else ""
            print(f" Route Distance: {trip.route_distance} km [{algo_name}{ratio_str}]")

    total_sys_priority = sum(p.priority for p in parcels)
    fleet_util = (total_weight_loaded / total_capacity_available * 100.0) if total_capacity_available > 0 else 0.0

    if verbose:
        print("\n" + "=" * 78)
        print(" FINAL DISPATCH SUMMARY")
        print("=" * 78)
        print(f"Completed Trips          : {len(trips)}")
        print(f"Total Road Distance      : {total_dist:.2f} km")
        print(f"Priority Delivered       : {total_priority_delivered} / {total_sys_priority} ({total_priority_delivered / max(1, total_sys_priority) * 100:.1f}%)")
        print(f"Fleet Weight Utilization : {total_weight_loaded} / {total_capacity_available} kg ({fleet_util:.1f}%)")
        if pending_parcels:
            print(f"Deferred to Next Window  : {len(pending_parcels)} parcel(s) -> {[f'P{p.pid}' for p in pending_parcels]}")
        else:
            print("All parcels successfully scheduled for dispatch!")
        print("=" * 78)

    return MasterDeliveryPlan(
        trips=trips,
        deferred_parcels=pending_parcels,
        total_distance=round(total_dist, 2),
        total_priority_delivered=total_priority_delivered,
        total_system_priority=total_sys_priority,
        fleet_utilization_pct=round(fleet_util, 2)
    )


# ============================================================================
# DATASET SERIALIZATION / DESERIALIZATION HELPERS
# ============================================================================

def export_dataset_json(parcels: List[Parcel], road_graph: RoadGraph, file_path: str) -> None:
    """Saves parcel set and road graph structure to a clean JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    payload = {
        "points": [asdict(pt) for pt in road_graph.points.values()],
        "edges": [
            {"u": u, "v": v, "weight": w}
            for u in road_graph.adj
            for v, w in road_graph.adj[u].items()
            if u < v
        ],
        "parcels": [p.to_dict() for p in parcels]
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_dataset_json(file_path: str) -> Tuple[List[Parcel], RoadGraph]:
    """Loads parcel list and road network from a JSON dataset."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pts: Dict[int, DeliveryPoint] = {}
    for p in data["points"]:
        pts[p["point_id"]] = DeliveryPoint(
            point_id=p["point_id"],
            x=p["x"],
            y=p["y"],
            name=p.get("name", f"Point {p['point_id']}"),
            address=p.get("address", "")
        )

    adj: Dict[int, Dict[int, float]] = {pid: {} for pid in pts}
    for e in data["edges"]:
        u, v, w = e["u"], e["v"], float(e["weight"])
        adj[u][v] = w
        adj[v][u] = w

    parcels = [
        Parcel(
            pid=p["pid"],
            dest=p["dest"],
            weight=int(p["weight"]),
            priority=int(p["priority"]),
            deadline=int(p.get("deadline", 12)),
            customer=p.get("customer", "")
        )
        for p in data["parcels"]
    ]

    return parcels, RoadGraph(points=pts, adj=adj)


# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Intelligent Courier Planning System (DAA Capstone Project)")
    parser.add_argument("--parcels", type=int, default=15, help="Number of random parcels to generate")
    parser.add_argument("--points", type=int, default=8, help="Number of customer delivery points (excluding depot)")
    parser.add_argument("--vehicles", type=int, default=3, help="Number of delivery vehicles in fleet")
    parser.add_argument("--cap", type=int, default=50, help="Vehicle carrying weight capacity (kg)")
    parser.add_argument("--seed", type=int, default=42, help="Pseudorandom generator seed for reproducibility")
    parser.add_argument("--strategy", type=str, default="deadline_priority",
                        choices=["deadline_priority", "priority_deadline", "priority_weight"],
                        help="Parcel prioritization strategy")
    parser.add_argument("--load-json", type=str, default=None, help="Path to input JSON dataset")
    parser.add_argument("--save-json", type=str, default=None, help="Save generated dataset to JSON file")
    parser.add_argument("--show-dp", action="store_true", help="Print sample DP table evidence for Phase 2")
    args = parser.parse_args()

    if args.load_json:
        parcels, graph = load_dataset_json(args.load_json)
        print(f"Loaded dataset from {args.load_json}: {len(parcels)} parcels, {len(graph.points)} nodes.")
    else:
        rng = random.Random(args.seed)
        graph = RoadGraph.generate_random(args.points + 1, rng)
        parcels = [
            Parcel(
                pid=i + 1,
                dest=rng.randint(1, args.points),
                weight=rng.randint(3, 20),
                priority=rng.randint(1, 10),
                deadline=rng.randint(1, 8),
                customer=f"Client_{i + 1}"
            )
            for i in range(args.parcels)
        ]

    if args.save_json:
        export_dataset_json(parcels, graph, args.save_json)
        print(f"Dataset successfully exported to {args.save_json}")

    if args.show_dp:
        print("\n--- PHASE 2: SAMPLE DYNAMIC PROGRAMMING EVIDENCE TABLE ---")
        sample_knap = knapsack_01(parcels[:6], capacity=min(args.cap, 25))
        print(sample_knap.print_dp_subtable())
        print(f"Optimal subset value: {sample_knap.total_value} | Selected weight: {sample_knap.total_weight} kg\n")

    plan_courier_operations(
        parcels=parcels,
        road_graph=graph,
        num_vehicles=args.vehicles,
        vehicle_capacity=args.cap,
        sort_strategy=args.strategy,
        use_2opt=True
    )


if __name__ == "__main__":
    main()
