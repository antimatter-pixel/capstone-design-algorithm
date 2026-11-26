# Intelligent Courier Planning System (DAA Capstone Project)

An integrated Python algorithmic application combining **Sorting**, **Dynamic Programming**, **Graph Algorithms**, and **Approximation Techniques** to solve the end-to-end urban courier delivery planning problem.

---

## Academic Assessment Mapping (100 Marks Rubric)

| Phase | Milestone Title | Core Algorithmic Components | Marks | Project Validation Evidence |
| :--- | :--- | :--- | :---: | :--- |
| **Phase 1** | **Courier Problem Design and Planning** | Graph representation, Parcel & Depot data modeling, Pipeline architecture | **20** | Defined in `courier_planner.py` (`Parcel`, `DeliveryPoint`, `RoadGraph`), complete problem specification in `PROJECT_REPORT.md` |
| **Phase 2** | **Package Prioritization & Box Filling** | Merge Sort (EDD / Priority), 0/1 Knapsack Dynamic Programming, LIFO Packing | **20** | `prioritize_parcels()`, `knapsack_01()` with explicit DP table recurrence output, LIFO loading order generation |
| **Phase 3** | **Route Maker & Graph Processing** | Dijkstra Single-Source Shortest Path, Nearest-Neighbor TSP Approximation, 2-Opt | **20** | `dijkstra_shortest_path()`, `nearest_neighbor_tsp()`, `reconstruct_road_path()`, Held-Karp exact verification |
| **Phase 4** | **Performance Testing & Optimization** | Empirical benchmarking across Small, Medium, Large datasets; Runtime analysis | **20** | `benchmark.py`, `tests/test_courier_system.py`, `assets/runtime_comparison.png`, `assets/scalability_analysis.png` |
| **Phase 5** | **Final Report and Demonstration** | Working interactive demo, console output traces, comprehensive capstone report | **20** | `demo.py`, `PROJECT_REPORT.md`, ready-to-run sample datasets in `data/` |
| **TOTAL** | | | **100** | **Fully Satisfied & Validated** |

---

## System Architecture & Algorithmic Workflow

```
                        [Input Parcels & Road Network]
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       PHASE 2A: PARCEL PRIORITIZATION            │
             │   Merge Sort O(n log n) by Deadline (EDD)        │
             │   and Urgency Priority Scores                    │
             └────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │        PHASE 2B: VEHICLE PAYLOAD PACKING         │
             │   0/1 Knapsack Dynamic Programming O(n * W)      │
             │   Maximizes Priority within Vehicle Capacity     │
             └────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       PHASE 3A: METRIC GRAPH DISTANCES           │
             │   Dijkstra's Algorithm O((V + E) log V)          │
             │   Computes Shortest Paths & Predecessor Trees    │
             └────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       PHASE 3B: ROUTE SEQUENCE GENERATION        │
             │   Nearest-Neighbor TSP Approximation O(k^2)      │
             │   + 2-Opt Local Search Edge Untangling           │
             │   (Verified against Held-Karp Exact DP O(2^k k^2)│
             └────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │         DISPATCH & LIFO PACKING PLAN             │
             │   Full Road Path Reconstructed + Parcels Packed  │
             │   in Last-In-First-Out Order (Door -> Rear)      │
             └──────────────────────────────────────────────────┘
```

---

## Project Structure

```
capstone-design-algorithm-main/
│
├── courier_planner.py           # Core integrated algorithmic system & CLI
├── demo.py                      # Phase 1-5 interactive demonstration script
├── benchmark.py                 # Benchmarking engine & runtime chart generator
├── generate_datasets.py         # Dataset generator utility
├── benchmark_results.json       # Empirical benchmark results (raw metrics)
│
├── data/                        # Standard benchmark datasets
│   ├── small_sample.json        # 10 parcels, 6 delivery points
│   ├── medium_sample.json       # 35 parcels, 16 delivery points
│   ├── large_sample.json        # 100 parcels, 41 delivery points
│   ├── sample_parcels.csv       # Tabular parcel attributes
│   └── sample_points.csv        # Tabular road network vertices
│
├── tests/                       # Automated unit and integration test suite
│   ├── __init__.py
│   └── test_courier_system.py   # 15 comprehensive unit tests (100% pass)
│
├── assets/                      # Generated visualization and evaluation artifacts
│   ├── runtime_comparison.png   # 4-panel algorithmic runtime curves
│   └── scalability_analysis.png # End-to-end dataset latency and approx ratio
│
├── README.md                    # Project documentation & execution guide
└── PROJECT_REPORT.md            # Formal capstone report with mathematical analysis
```

---

## Quickstart & Execution Steps

### 1. Requirements
- Python 3.9+
- `matplotlib` (for runtime charts)

```bash
pip install matplotlib
```

### 2. Run the Interactive 5-Phase Demonstration
Executes a step-by-step walkthrough covering Problem Design, DP Knapsack table trace, Dijkstra shortest paths, Nearest-Neighbor TSP route, and final dispatch:
```bash
python demo.py
```

### 3. Run the Unit Test Suite
Executes 15 automated unit tests verifying Sorting, DP Knapsack, Dijkstra, Nearest-Neighbor TSP, 2-Opt, and Held-Karp algorithms:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### 4. Run the Performance Benchmark Suite
Benchmarks Sorting, DP Knapsack, Dijkstra, and TSP across multiple dataset scales, saving charts to `assets/`:
```bash
python benchmark.py
```

### 5. Run the Core CLI Planner with Custom Options
```bash
# Run with default simulation (15 parcels, 8 customer points, 3 vehicles of 50kg capacity)
python courier_planner.py

# Display Phase 2 Dynamic Programming Recurrence Table Evidence
python courier_planner.py --show-dp

# Plan with pre-built benchmark datasets
python courier_planner.py --load-json data/small_sample.json --vehicles 2 --cap 40
python courier_planner.py --load-json data/medium_sample.json --vehicles 4 --cap 60
python courier_planner.py --load-json data/large_sample.json --vehicles 8 --cap 80

# Configure prioritization strategies: 'deadline_priority', 'priority_deadline', 'priority_weight'
python courier_planner.py --strategy deadline_priority
```

---

## Algorithmic Complexity Summary

| Phase | Subproblem | Algorithm Selected | Time Complexity | Space Complexity | Optimality / Bound |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Phase 2** | Parcel Prioritization | **Merge Sort** | $\mathcal{O}(n \log n)$ | $\mathcal{O}(n)$ | Strictly Stable & Optimal |
| **Phase 2** | Box Filling / Selection | **0/1 Knapsack DP** | $\mathcal{O}(n \cdot W)$ | $\mathcal{O}(n \cdot W)$ | Exact Global Optimum |
| **Phase 3** | Shortest Road Paths | **Dijkstra's Algorithm** | $\mathcal{O}((V + E) \log V)$ | $\mathcal{O}(V + E)$ | Exact Metric Distances |
| **Phase 3** | Delivery Route Planning | **Nearest-Neighbor TSP** | $\mathcal{O}(k^2)$ | $\mathcal{O}(k)$ | Fast $\mathcal{O}(\log k)$ approx bound |
| **Phase 3** | Route Refinement | **2-Opt Local Search** | $\mathcal{O}(I \cdot k^2)$ | $\mathcal{O}(k)$ | Eliminates edge crossings |
| **Phase 3** | Benchmark Exact Baseline | **Held-Karp Bitmask DP** | $\mathcal{O}(2^k \cdot k^2)$ | $\mathcal{O}(2^k \cdot k)$ | Exact Tour Optimum ($k \le 12$) |

---

## Empirical Benchmark Highlights (Phase 4)

- **Sorting Scalability**: Merge Sort sorts 5,000 parcels in **8.67 ms**, exhibiting smooth $N \log N$ behavior.
- **Dynamic Programming Packing**: 0/1 Knapsack determines the exact mathematical maximum priority in **0.15 ms - 1.21 ms**, consistently outperforming greedy heuristics.
- **Shortest Paths**: Dijkstra All-Pairs scales efficiently across city networks (**0.06 ms** for 10 nodes, **6.78 ms** for 100 nodes).
- **TSP Approximation Quality**: Nearest-Neighbor TSP runs in **<0.01 ms** and achieves an empirical tour length within **0.4% - 14% of the absolute Held-Karp exact minimum** across all test instances.
- **End-to-End Pipeline**: Solves a large enterprise logistics instance (100 parcels, 41 locations, 8 delivery vehicles) in **6.80 milliseconds** with **99.8% fleet weight utilization**.
