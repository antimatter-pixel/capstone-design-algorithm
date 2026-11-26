"""
Unit and Integration Tests for Intelligent Courier Planning System
===================================================================
Validates algorithm correctness across all project phases:
  - Phase 2: Sorting (Merge Sort, Quick Sort, Prioritization)
  - Phase 2: 0/1 Knapsack Dynamic Programming
  - Phase 3: Dijkstra Shortest Paths and Road Path Reconstruction
  - Phase 3: Nearest-Neighbor TSP, 2-Opt Refinement, and Held-Karp Exact TSP
  - Phase 1-3: Integrated Trip Planning and LIFO Packing Plan
"""

import math
import random
import unittest
from courier_planner import (
    DeliveryPoint,
    Parcel,
    RoadGraph,
    merge_sort,
    quick_sort,
    prioritize_parcels,
    knapsack_01,
    dijkstra_shortest_path,
    reconstruct_road_path,
    compute_all_pairs_shortest_paths,
    nearest_neighbor_tsp,
    two_opt_refinement,
    held_karp_exact_tsp,
    mst_2approx_tsp,
    plan_courier_operations
)


class TestSortingAlgorithms(unittest.TestCase):
    def test_merge_sort_numeric(self):
        data = [9, 3, 7, 1, 5, 2, 8, 4, 6]
        sorted_data = merge_sort(data)
        self.assertEqual(sorted_data, sorted(data))

    def test_quick_sort_numeric(self):
        data = [9, 3, 7, 1, 5, 2, 8, 4, 6]
        sorted_data = quick_sort(data)
        self.assertEqual(sorted_data, sorted(data))

    def test_sorting_empty_and_single(self):
        self.assertEqual(merge_sort([]), [])
        self.assertEqual(merge_sort([42]), [42])
        self.assertEqual(quick_sort([]), [])
        self.assertEqual(quick_sort([42]), [42])

    def test_merge_sort_stability_and_keys(self):
        # Pairs: (priority, id)
        parcels = [(5, 'A'), (3, 'B'), (5, 'C'), (1, 'D'), (5, 'E')]
        # Sort descending by priority
        sorted_parcels = merge_sort(parcels, key=lambda x: -x[0])
        self.assertEqual([p[1] for p in sorted_parcels], ['A', 'C', 'E', 'B', 'D'])

    def test_parcel_prioritization(self):
        p1 = Parcel(pid=1, dest=2, weight=10, priority=5, deadline=3)
        p2 = Parcel(pid=2, dest=3, weight=5, priority=8, deadline=1)  # earliest deadline
        p3 = Parcel(pid=3, dest=1, weight=8, priority=9, deadline=3)  # same deadline as p1, higher priority
        parcels = [p1, p2, p3]

        sorted_edd = prioritize_parcels(parcels, strategy="deadline_priority")
        self.assertEqual([p.pid for p in sorted_edd], [2, 3, 1])


class TestDynamicProgrammingKnapsack(unittest.TestCase):
    def test_knapsack_basic(self):
        # Classic textbook knapsack instance
        # Items: (wt, val): (2, 3), (3, 4), (4, 5), (5, 6)
        # Cap = 5 -> Optimal is (2,3) + (3,4) = wt 5, val 7
        items = [
            Parcel(pid=1, dest=1, weight=2, priority=3),
            Parcel(pid=2, dest=2, weight=3, priority=4),
            Parcel(pid=3, dest=3, weight=4, priority=5),
            Parcel(pid=4, dest=4, weight=5, priority=6),
        ]
        result = knapsack_01(items, capacity=5)
        self.assertEqual(result.total_value, 7)
        self.assertEqual(result.total_weight, 5)
        self.assertEqual({p.pid for p in result.selected_parcels}, {1, 2})

    def test_knapsack_zero_and_over_capacity(self):
        items = [Parcel(pid=1, dest=1, weight=10, priority=10)]
        result_zero = knapsack_01(items, capacity=0)
        self.assertEqual(result_zero.total_value, 0)
        self.assertEqual(len(result_zero.selected_parcels), 0)

        result_fit = knapsack_01(items, capacity=10)
        self.assertEqual(result_fit.total_value, 10)
        self.assertEqual(len(result_fit.selected_parcels), 1)

    def test_knapsack_dp_table_structure(self):
        items = [
            Parcel(pid=1, dest=1, weight=2, priority=5),
            Parcel(pid=2, dest=2, weight=3, priority=8)
        ]
        result = knapsack_01(items, capacity=5)
        # Table shape: (len(items) + 1) x (capacity + 1)
        self.assertEqual(len(result.dp_table), 3)
        self.assertEqual(len(result.dp_table[0]), 6)
        self.assertEqual(result.dp_table[2][5], 13)


class TestGraphAndDijkstra(unittest.TestCase):
    def setUp(self):
        # Triangle graph: 0 - 1 (wt 10), 1 - 2 (wt 5), 0 - 2 (wt 20)
        # Shortest 0 -> 2 should be 0 -> 1 -> 2 (10 + 5 = 15)
        self.adj = {
            0: {1: 10.0, 2: 20.0},
            1: {0: 10.0, 2: 5.0},
            2: {0: 20.0, 1: 5.0}
        }

    def test_dijkstra_shortest_paths(self):
        dist, prev = dijkstra_shortest_path(self.adj, 0)
        self.assertEqual(dist[0], 0.0)
        self.assertEqual(dist[1], 10.0)
        self.assertEqual(dist[2], 15.0)

    def test_road_path_reconstruction(self):
        _, prev = dijkstra_shortest_path(self.adj, 0)
        path = reconstruct_road_path(prev, 0, 2)
        self.assertEqual(path, [0, 1, 2])

    def test_all_pairs_dijkstra(self):
        all_dist, all_prev = compute_all_pairs_shortest_paths(self.adj)
        self.assertEqual(all_dist[0][2], 15.0)
        self.assertEqual(all_dist[2][0], 15.0)


class TestTSPAlgorithms(unittest.TestCase):
    def setUp(self):
        # Symmetric 4-node metric distance matrix:
        # Nodes: 0, 1, 2, 3 in a square on Cartesian plane:
        # 0: (0,0), 1: (0,1), 2: (1,1), 3: (1,0)
        # Perimeter tour: 0 -> 1 -> 2 -> 3 -> 0 has cost 4.0
        pts = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
        self.cost_matrix = [
            [math.hypot(p1[0] - p2[0], p1[1] - p2[1]) for p2 in pts]
            for p1 in pts
        ]

    def test_nearest_neighbor_tsp(self):
        cost, tour = nearest_neighbor_tsp(self.cost_matrix, start_idx=0)
        self.assertEqual(tour[0], 0)
        self.assertEqual(tour[-1], 0)
        self.assertEqual(set(tour), {0, 1, 2, 3})
        self.assertAlmostEqual(cost, 4.0, places=4)

    def test_held_karp_exact_tsp(self):
        opt_cost, opt_tour = held_karp_exact_tsp(self.cost_matrix)
        self.assertAlmostEqual(opt_cost, 4.0, places=4)
        self.assertEqual(opt_tour[0], 0)
        self.assertEqual(opt_tour[-1], 0)

    def test_mst_2approx_tsp(self):
        mst_cost, mst_tour = mst_2approx_tsp(self.cost_matrix)
        self.assertEqual(mst_tour[0], 0)
        self.assertEqual(mst_tour[-1], 0)
        # 2-approx bound: cost <= 2 * OPT = 8.0
        self.assertLessEqual(mst_cost, 8.0)


class TestIntegratedCourierPlanner(unittest.TestCase):
    def test_end_to_end_plan(self):
        rng = random.Random(101)
        graph = RoadGraph.generate_random(6, rng)
        parcels = [
            Parcel(pid=1, dest=1, weight=10, priority=5, deadline=2),
            Parcel(pid=2, dest=2, weight=15, priority=8, deadline=1),
            Parcel(pid=3, dest=3, weight=20, priority=4, deadline=4),
            Parcel(pid=4, dest=4, weight=12, priority=9, deadline=2),
            Parcel(pid=5, dest=5, weight=8, priority=7, deadline=3),
        ]
        plan = plan_courier_operations(
            parcels=parcels,
            road_graph=graph,
            num_vehicles=2,
            vehicle_capacity=30,
            verbose=False
        )
        self.assertGreater(len(plan.trips), 0)
        self.assertGreater(plan.total_distance, 0.0)
        self.assertGreater(plan.total_priority_delivered, 0)

        # Verify capacity constraints for every vehicle
        for trip in plan.trips:
            self.assertLessEqual(trip.total_weight, trip.capacity)
            self.assertEqual(trip.stop_sequence[0], 0)
            self.assertEqual(trip.stop_sequence[-1], 0)
            self.assertEqual(trip.full_road_path[0], 0)
            self.assertEqual(trip.full_road_path[-1], 0)


if __name__ == "__main__":
    unittest.main()
