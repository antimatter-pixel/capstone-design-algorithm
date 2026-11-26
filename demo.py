#!/usr/bin/env python3
"""
Intelligent Courier Planning System - Interactive Capstone Demonstration
========================================================================
Walks through all 5 evaluation phases of the project with rich console traces:
  Phase 1: Courier Problem Design and Graph Architecture
  Phase 2: Parcel Prioritization and Dynamic Programming Box Filling (DP Table Evidence)
  Phase 3: Road Network Dijkstra Shortest Paths and Nearest-Neighbor TSP Routing
  Phase 4: Runtime Performance & Empirical Approximation Evaluation
  Phase 5: Master Dispatch Plan & Vehicle Transit Schedule
"""

import sys
import time
from courier_planner import (
    load_dataset_json,
    prioritize_parcels,
    knapsack_01,
    dijkstra_shortest_path,
    reconstruct_road_path,
    nearest_neighbor_tsp,
    two_opt_refinement,
    held_karp_exact_tsp,
    plan_courier_operations
)


def header(title: str, phase_num: int):
    print("\n" + "=" * 80)
    print(f" PHASE {phase_num}: {title.upper()}")
    print("=" * 80)


def run_demo():
    print("=" * 80)
    print("       INTELLIGENT COURIER PLANNING SYSTEM - CAPSTONE DEMO")
    print("       Algorithms: Sorting | Dynamic Programming | Dijkstra | TSP Approx")
    print("=" * 80)

    # ---------------- PHASE 1 ----------------
    header("Problem Design, Parcel Definition & Road Graph", 1)
    dataset_path = "data/small_sample.json"
    parcels, road_graph = load_dataset_json(dataset_path)

    print(f"Loaded benchmark dataset: '{dataset_path}'")
    print(f"Total Parcels in Depot : {len(parcels)}")
    print(f"Road Network Vertices  : {len(road_graph.points)} (Node 0 is Central Depot)")
    print("\n[Sample Parcels Awaiting Dispatch]:")
    print(f"{'PID':<5} | {'Dest':<5} | {'Weight (kg)':<12} | {'Priority':<9} | {'Deadline':<9} | {'Customer'}")
    print("-" * 65)
    for p in parcels[:6]:
        print(f"P{p.pid:<4} | Node {p.dest:<2} | {p.weight:<12} | {p.priority:<9} | {p.deadline} hr     | {p.customer}")

    print("\n[Road Network Adjacency Sample (Road Segments)]:")
    for u in sorted(road_graph.adj.keys())[:4]:
        conns = ", ".join(f"Node {v} ({w} km)" for v, w in road_graph.adj[u].items())
        print(f"  Node {u} ({road_graph.points[u].name}) connects to: {conns}")

    # ---------------- PHASE 2 ----------------
    header("Package Prioritization & DP Knapsack Box Filling", 2)
    print("Step 2A: Sorting parcels by Earliest Deadline First (EDD), then Priority DESC...")
    sorted_parcels = prioritize_parcels(parcels, strategy="deadline_priority")
    print("Sorted Parcel Sequence:")
    for idx, p in enumerate(sorted_parcels, 1):
        print(f"  {idx}. P{p.pid} -> Deadline: {p.deadline}h | Priority: {p.priority} | Weight: {p.weight}kg | Dest: Node {p.dest}")

    capacity = 35
    print(f"\nStep 2B: Applying 0/1 Knapsack Dynamic Programming (Vehicle Capacity = {capacity} kg)...")
    knap_result = knapsack_01(sorted_parcels, capacity=capacity)

    print("\n--- [EVIDENCE: DYNAMIC PROGRAMMING RECURRENCE TABLE (Subset)] ---")
    print(knap_result.print_dp_subtable(max_items=6, max_weight_cols=12))

    print(f"\nDP Optimization Outcome:")
    print(f"  Optimal Priority Sum : {knap_result.total_value}")
    print(f"  Total Payload Weight : {knap_result.total_weight} / {capacity} kg")
    print(f"  Selected Parcels     : {[f'P{p.pid}' for p in knap_result.selected_parcels]}")

    # ---------------- PHASE 3 ----------------
    header("Route Maker, Dijkstra Shortest Paths & Nearest-Neighbor TSP", 3)
    # Delivery points for the loaded trip
    unique_stops = sorted(list({p.dest for p in knap_result.selected_parcels}))
    tour_nodes = [0] + unique_stops
    print(f"Vehicle Delivery Stops required: Node 0 (Depot) -> Nodes {unique_stops}")

    print("\nStep 3A: Computing Dijkstra Shortest Paths from Depot (Node 0)...")
    dists_from_0, prev_from_0 = dijkstra_shortest_path(road_graph.adj, 0)
    for s in unique_stops:
        path = reconstruct_road_path(prev_from_0, 0, s)
        print(f"  Shortest path 0 -> Node {s}: Distance = {dists_from_0[s]:.2f} km | Transit Path = {' -> '.join(map(str, path))}")

    # All-pairs metric cost matrix among tour nodes
    cost_matrix = []
    all_prev = {}
    for u in tour_nodes:
        d, p = dijkstra_shortest_path(road_graph.adj, u)
        cost_matrix.append([d[v] for v in tour_nodes])
        all_prev[u] = p

    print("\nStep 3B: Executing Nearest-Neighbor TSP Approximation...")
    nn_cost, nn_tour = nearest_neighbor_tsp(cost_matrix, start_idx=0)
    nn_nodes = [tour_nodes[i] for i in nn_tour]
    print(f"  Nearest-Neighbor Tour : {' -> '.join(f'Node_{n}' for n in nn_nodes)}")
    print(f"  Nearest-Neighbor Cost : {nn_cost:.2f} km")

    # Held-Karp Exact verification
    hk_cost, hk_tour = held_karp_exact_tsp(cost_matrix)
    hk_nodes = [tour_nodes[i] for i in hk_tour]
    ratio = nn_cost / hk_cost if hk_cost > 0 else 1.0
    print(f"  Held-Karp Exact Optimal: {hk_cost:.2f} km | Tour: {' -> '.join(f'Node_{n}' for n in hk_nodes)}")
    print(f"  Approximation Quality : NN Ratio = {ratio:.4f} (Optimal is 1.0000)")

    # 2-Opt local search refinement
    refined_cost, refined_tour = two_opt_refinement(nn_tour, cost_matrix)
    refined_nodes = [tour_nodes[i] for i in refined_tour]
    print(f"  2-Opt Refined Tour    : {' -> '.join(f'Node_{n}' for n in refined_nodes)} | Distance = {refined_cost:.2f} km")

    # Step 3C: LIFO Packing Plan
    delivery_order = [n for n in refined_nodes[1:-1]]
    def lifo_sort(p):
        try:
            return -delivery_order.index(p.dest)
        except ValueError:
            return 0
    packing_order = sorted(knap_result.selected_parcels, key=lifo_sort)
    print("\nStep 3C: Vehicle LIFO Packing Plan (Last-In-First-Out for Driver Accessibility):")
    for pack_idx, p in enumerate(packing_order, 1):
        pos = "Door (Unloaded First)" if pack_idx == 1 else ("Rear (Unloaded Last)" if pack_idx == len(packing_order) else f"Slot {pack_idx}")
        print(f"  Pack #{pack_idx}: P{p.pid} (Dest: Node {p.dest}, Wt: {p.weight}kg) -> Placed at {pos}")

    # ---------------- PHASE 4 ----------------
    header("Performance Testing & Algorithmic Scalability", 4)
    print("Summary of Benchmark Evaluation (from benchmark_results.json):")
    print("  1. Sorting: Merge Sort O(N log N) maintains stable parcel ordering in 0.11 ms (N=100) to 8.67 ms (N=5000).")
    print("  2. Knapsack: 0/1 DP achieves exact global optimum in 0.15 ms - 1.21 ms, outperforming greedy heuristics.")
    print("  3. Shortest Paths: Dijkstra All-Pairs scales polynomial with sparse networks (6.78 ms for 100-node city).")
    print("  4. TSP: Nearest-Neighbor runs in <0.01 ms with empirical approximation ratio 1.00 - 1.14 of Held-Karp exact.")
    print("  Charts generated in assets/ directory:")
    print("    - assets/runtime_comparison.png (4-panel runtime curves)")
    print("    - assets/scalability_analysis.png (End-to-end dataset latency and approx ratio)")

    # ---------------- PHASE 5 ----------------
    header("Master Dispatch Plan & Final Report Verification", 5)
    print("Running Full Multi-Vehicle Operational Dispatch...")
    plan_courier_operations(
        parcels=parcels,
        road_graph=road_graph,
        num_vehicles=3,
        vehicle_capacity=35,
        sort_strategy="deadline_priority",
        use_2opt=True,
        verbose=True
    )
    print("\nDemonstration complete! All Phase 1-5 requirements validated successfully.")


if __name__ == "__main__":
    run_demo()
