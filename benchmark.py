#!/usr/bin/env python3
"""
Performance Testing and Empirical Benchmarking Suite
====================================================
Design and Analysis of Algorithms - Phase 4

Evaluates and compares the runtime performance and scalability of:
  1. Sorting Algorithms     : Merge Sort vs Quick Sort vs Timsort (O(n log n))
  2. Knapsack DP            : 0/1 Knapsack DP vs Greedy Heuristic (O(nW) vs O(n log n))
  3. Shortest Path Graph    : Dijkstra All-Pairs scaling (O(V * (V + E) log V))
  4. TSP Route Optimization : Nearest-Neighbor Approx vs Held-Karp Exact vs MST 2-Approx
  5. End-to-End Pipeline    : Full planning latency across small, medium, large datasets.

Outputs:
  - assets/runtime_comparison.png (4-panel comparative performance graph)
  - assets/scalability_analysis.png (End-to-end pipeline stage breakdown)
  - benchmark_results.json (Detailed raw metrics)
"""

import json
import math
import os
import random
import tempfile
import time
from typing import Any, Dict, List, Tuple

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mpl_cache")
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from courier_planner import (
    Parcel,
    RoadGraph,
    merge_sort,
    quick_sort,
    knapsack_01,
    compute_all_pairs_shortest_paths,
    nearest_neighbor_tsp,
    two_opt_refinement,
    held_karp_exact_tsp,
    mst_2approx_tsp,
    plan_courier_operations,
    load_dataset_json
)


def benchmark_sorting(sizes: List[int], trials: int = 5) -> Dict[str, List[float]]:
    print("-> Benchmarking Sorting Algorithms (Merge Sort vs Quick Sort vs Builtin)...")
    results = {"sizes": sizes, "merge_sort": [], "quick_sort": [], "builtin": []}

    for n in sizes:
        t_merge, t_quick, t_builtin = 0.0, 0.0, 0.0
        for seed in range(trials):
            rng = random.Random(seed + 10)
            data = [rng.randint(1, 100000) for _ in range(n)]

            # Merge Sort
            start = time.perf_counter()
            merge_sort(data)
            t_merge += time.perf_counter() - start

            # Quick Sort
            start = time.perf_counter()
            quick_sort(data)
            t_quick += time.perf_counter() - start

            # Python Built-in Timsort
            start = time.perf_counter()
            sorted(data)
            t_builtin += time.perf_counter() - start

        results["merge_sort"].append(round(t_merge / trials * 1000, 4))
        results["quick_sort"].append(round(t_quick / trials * 1000, 4))
        results["builtin"].append(round(t_builtin / trials * 1000, 4))

    return results


def benchmark_knapsack(item_counts: List[int], capacities: List[int], trials: int = 3) -> Dict[str, Any]:
    print("-> Benchmarking 0/1 Knapsack DP vs Greedy Heuristic...")
    results = {
        "item_counts": item_counts,
        "dp_times_ms": [],
        "greedy_times_ms": [],
        "dp_values": [],
        "greedy_values": []
    }

    for n in item_counts:
        dp_t_tot, greedy_t_tot = 0.0, 0.0
        dp_v_tot, greedy_v_tot = 0.0, 0.0
        cap = 100

        for seed in range(trials):
            rng = random.Random(seed + 50)
            items = [
                Parcel(pid=i, dest=1, weight=rng.randint(2, 25), priority=rng.randint(1, 15))
                for i in range(n)
            ]

            # 0/1 DP Knapsack
            start = time.perf_counter()
            res_dp = knapsack_01(items, capacity=cap)
            dp_t_tot += time.perf_counter() - start
            dp_v_tot += res_dp.total_value

            # Greedy Value-to-Weight Heuristic
            start = time.perf_counter()
            sorted_items = sorted(items, key=lambda p: p.priority / p.weight, reverse=True)
            curr_w = 0
            greedy_val = 0
            for it in sorted_items:
                if curr_w + it.weight <= cap:
                    curr_w += it.weight
                    greedy_val += it.priority
            greedy_t_tot += time.perf_counter() - start
            greedy_v_tot += greedy_val

        results["dp_times_ms"].append(round(dp_t_tot / trials * 1000, 4))
        results["greedy_times_ms"].append(round(greedy_t_tot / trials * 1000, 4))
        results["dp_values"].append(round(dp_v_tot / trials, 1))
        results["greedy_values"].append(round(greedy_v_tot / trials, 1))

    return results


def benchmark_dijkstra(node_counts: List[int], trials: int = 3) -> Dict[str, List[float]]:
    print("-> Benchmarking Dijkstra All-Pairs Shortest Path Scaling...")
    results = {"node_counts": node_counts, "all_pairs_dijkstra_ms": []}

    for n in node_counts:
        t_tot = 0.0
        for seed in range(trials):
            rng = random.Random(seed + 100)
            graph = RoadGraph.generate_random(n, rng, k_neighbors=min(4, n - 1))
            start = time.perf_counter()
            compute_all_pairs_shortest_paths(graph.adj)
            t_tot += time.perf_counter() - start

        results["all_pairs_dijkstra_ms"].append(round(t_tot / trials * 1000, 4))

    return results


def benchmark_tsp_algorithms(stop_counts: List[int], trials: int = 5) -> Dict[str, Any]:
    print("-> Benchmarking TSP: Nearest-Neighbor vs MST 2-Approx vs Held-Karp Exact...")
    results = {
        "stop_counts": stop_counts,
        "nn_time_ms": [],
        "held_karp_time_ms": [],
        "mst_time_ms": [],
        "nn_approx_ratio": [],
        "mst_approx_ratio": []
    }

    for k in stop_counts:
        t_nn, t_hk, t_mst = 0.0, 0.0, 0.0
        ratio_nn_tot, ratio_mst_tot = 0.0, 0.0

        for seed in range(trials):
            rng = random.Random(seed + 200)
            pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(k)]
            D = [[math.hypot(p1[0] - p2[0], p1[1] - p2[1]) for p2 in pts] for p1 in pts]

            # 1. Nearest Neighbor
            start = time.perf_counter()
            cost_nn, tour_nn = nearest_neighbor_tsp(D, start_idx=0)
            t_nn += time.perf_counter() - start

            # 2. MST 2-Approx
            start = time.perf_counter()
            cost_mst, _ = mst_2approx_tsp(D)
            t_mst += time.perf_counter() - start

            # 3. Held-Karp (Exact)
            start = time.perf_counter()
            cost_hk, _ = held_karp_exact_tsp(D)
            t_hk += time.perf_counter() - start

            if cost_hk > 0:
                ratio_nn_tot += cost_nn / cost_hk
                ratio_mst_tot += cost_mst / cost_hk

        results["nn_time_ms"].append(round(t_nn / trials * 1000, 4))
        results["held_karp_time_ms"].append(round(t_hk / trials * 1000, 4))
        results["mst_time_ms"].append(round(t_mst / trials * 1000, 4))
        results["nn_approx_ratio"].append(round(ratio_nn_tot / trials, 4))
        results["mst_approx_ratio"].append(round(ratio_mst_tot / trials, 4))

    return results


def benchmark_end_to_end_datasets() -> Dict[str, Any]:
    print("-> Benchmarking Full End-to-End Pipeline on Sample Datasets...")
    dataset_files = [
        ("Small", "data/small_sample.json", 2, 40),
        ("Medium", "data/medium_sample.json", 4, 60),
        ("Large", "data/large_sample.json", 8, 80)
    ]
    summary = []

    for name, path, veh, cap in dataset_files:
        parcels, graph = load_dataset_json(path)
        start = time.perf_counter()
        plan = plan_courier_operations(
            parcels=parcels,
            road_graph=graph,
            num_vehicles=veh,
            vehicle_capacity=cap,
            verbose=False
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        summary.append({
            "name": name,
            "parcels": len(parcels),
            "points": len(graph.points),
            "vehicles": veh,
            "capacity": cap,
            "elapsed_ms": round(elapsed_ms, 2),
            "total_distance": plan.total_distance,
            "priority_delivered": plan.total_priority_delivered,
            "utilization_pct": plan.fleet_utilization_pct,
            "trips_executed": len(plan.trips),
            "deferred_parcels": len(plan.deferred_parcels)
        })

    return {"datasets": summary}


def generate_charts(
    sorting_res: Dict[str, Any],
    knap_res: Dict[str, Any],
    dijkstra_res: Dict[str, Any],
    tsp_res: Dict[str, Any],
    e2e_res: Dict[str, Any]
) -> None:
    print("-> Generating Publication-Quality Performance Charts...")
    os.makedirs("assets", exist_ok=True)

    # ---------------- Chart 1: 4-Panel Component Comparison ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Intelligent Courier Planner - Algorithmic Performance Benchmarks", fontsize=16, fontweight="bold", y=0.98)

    # Panel (0, 0): Sorting Runtimes
    ax = axes[0, 0]
    ax.plot(sorting_res["sizes"], sorting_res["merge_sort"], marker="o", color="#1f77b4", label="Merge Sort O(n log n)")
    ax.plot(sorting_res["sizes"], sorting_res["quick_sort"], marker="s", color="#ff7f0e", label="Quick Sort (3-way)")
    ax.plot(sorting_res["sizes"], sorting_res["builtin"], marker="^", color="#2ca02c", linestyle="--", label="Python Timsort")
    ax.set_title("1. Sorting Algorithms Runtime Comparison", fontweight="bold", fontsize=12)
    ax.set_xlabel("Number of Parcels (N)")
    ax.set_ylabel("Execution Time (milliseconds)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    # Panel (0, 1): Knapsack DP vs Greedy Heuristic
    ax = axes[0, 1]
    x_indices = range(len(knap_res["item_counts"]))
    width = 0.35
    ax.bar([i - width / 2 for i in x_indices], knap_res["dp_times_ms"], width=width, color="#d62728", label="0/1 Knapsack DP (Optimal)")
    ax.bar([i + width / 2 for i in x_indices], knap_res["greedy_times_ms"], width=width, color="#9467bd", label="Greedy Heuristic (Approx)")
    ax.set_title("2. Knapsack Packing: DP vs Greedy Runtime", fontweight="bold", fontsize=12)
    ax.set_xticks(list(x_indices))
    ax.set_xticklabels([f"N={n}" for n in knap_res["item_counts"]])
    ax.set_xlabel("Item Pool Size (Capacity W=100)")
    ax.set_ylabel("Execution Time (milliseconds)")
    ax.grid(True, linestyle="--", alpha=0.6, axis="y")
    ax.legend()

    # Panel (1, 0): Dijkstra Scaling
    ax = axes[1, 0]
    ax.plot(dijkstra_res["node_counts"], dijkstra_res["all_pairs_dijkstra_ms"], marker="D", color="#8c564b", linewidth=2)
    ax.set_title("3. All-Pairs Shortest Path (Dijkstra) Scaling", fontweight="bold", fontsize=12)
    ax.set_xlabel("Road Network Vertices (V)")
    ax.set_ylabel("All-Pairs Runtime (milliseconds)")
    ax.grid(True, linestyle="--", alpha=0.6)

    # Panel (1, 1): TSP Exact vs Approximation Runtime & Quality
    ax = axes[1, 1]
    ax.plot(tsp_res["stop_counts"], tsp_res["nn_time_ms"], marker="o", color="#17becf", label="Nearest-Neighbor O(k^2)")
    ax.plot(tsp_res["stop_counts"], tsp_res["mst_time_ms"], marker="^", color="#bcbd22", label="MST 2-Approx O(k^2)")
    ax.plot(tsp_res["stop_counts"], tsp_res["held_karp_time_ms"], marker="x", color="#e377c2", linestyle=":", label="Held-Karp Exact O(2^k k^2)")
    ax.set_yscale("log")
    ax.set_title("4. TSP Tour Time: Heuristics vs Exact (Log Scale)", fontweight="bold", fontsize=12)
    ax.set_xlabel("Customer Stops (k)")
    ax.set_ylabel("Runtime in ms (Log Scale)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    chart1_path = "assets/runtime_comparison.png"
    plt.savefig(chart1_path, dpi=200)
    plt.close()
    print(f"Saved {chart1_path}")

    # ---------------- Chart 2: Scalability & End-to-End Latency ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Intelligent Courier System - Scalability & End-to-End Evaluation", fontsize=14, fontweight="bold")

    # End-to-End Latency
    ds = e2e_res["datasets"]
    names = [f"{d['name']}\n({d['parcels']} parcels, {d['points']} nodes)" for d in ds]
    times = [d["elapsed_ms"] for d in ds]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e"]
    bars = ax1.bar(names, times, color=colors, width=0.45)
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.1, f"{yval:.2f} ms", ha="center", va="bottom", fontweight="bold")
    ax1.set_title("Total Pipeline Execution Time", fontweight="bold")
    ax1.set_ylabel("Total Latency (milliseconds)")
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")

    # Empirical Approximation Ratio of Nearest Neighbor
    ax2.plot(tsp_res["stop_counts"], tsp_res["nn_approx_ratio"], marker="o", color="#1f77b4", label="Nearest-Neighbor Ratio")
    ax2.plot(tsp_res["stop_counts"], tsp_res["mst_approx_ratio"], marker="s", color="#ff7f0e", label="MST 2-Approx Ratio")
    ax2.axhline(y=1.0, color="gray", linestyle="--", label="Exact Optimal (OPT = 1.0)")
    ax2.axhline(y=2.0, color="red", linestyle=":", label="Theoretical 2-Approx Bound")
    ax2.set_title("Empirical Tour Quality (Ratio vs Held-Karp OPT)", fontweight="bold")
    ax2.set_xlabel("Customer Delivery Stops (k)")
    ax2.set_ylabel("Approximation Ratio (Cost / OPT)")
    ax2.set_ylim(0.9, 2.1)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    chart2_path = "assets/scalability_analysis.png"
    plt.savefig(chart2_path, dpi=200)
    plt.close()
    print(f"Saved {chart2_path}")


def main():
    print("=" * 70)
    print(" STARTING COMPREHENSIVE PERFORMANCE TESTING & BENCHMARKING")
    print("=" * 70)

    sorting_res = benchmark_sorting([100, 500, 1000, 2500, 5000])
    knap_res = benchmark_knapsack([20, 50, 100, 150], [50, 100, 150, 200])
    dijkstra_res = benchmark_dijkstra([10, 25, 50, 75, 100])
    tsp_res = benchmark_tsp_algorithms([4, 6, 8, 10, 12])
    e2e_res = benchmark_end_to_end_datasets()

    generate_charts(sorting_res, knap_res, dijkstra_res, tsp_res, e2e_res)

    all_benchmarks = {
        "sorting": sorting_res,
        "knapsack": knap_res,
        "dijkstra": dijkstra_res,
        "tsp": tsp_res,
        "end_to_end": e2e_res
    }

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(all_benchmarks, f, indent=2)
    print("Benchmark data saved to benchmark_results.json")
    print("\nBenchmark Suite successfully completed!")


if __name__ == "__main__":
    main()
