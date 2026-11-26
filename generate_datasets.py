#!/usr/bin/env python3
"""
Generate standard benchmark datasets for the Intelligent Courier Planning System.
Creates:
  - data/small_sample.json  (6 points, 10 parcels)
  - data/medium_sample.json (15 points, 35 parcels)
  - data/large_sample.json  (40 points, 100 parcels)
  - data/sample_parcels.csv
  - data/sample_points.csv
"""

import csv
import json
import os
import random
from courier_planner import Parcel, RoadGraph, export_dataset_json


def generate_all_datasets():
    os.makedirs("data", exist_ok=True)

    # 1. Small Sample
    rng_s = random.Random(42)
    graph_s = RoadGraph.generate_random(6, rng_s, k_neighbors=3)
    parcels_s = [
        Parcel(
            pid=i + 1,
            dest=rng_s.randint(1, 5),
            weight=rng_s.randint(2, 16),
            priority=rng_s.randint(1, 10),
            deadline=rng_s.randint(1, 6),
            customer=f"SmallClient_{i + 1}"
        )
        for i in range(10)
    ]
    export_dataset_json(parcels_s, graph_s, "data/small_sample.json")
    print("Generated data/small_sample.json (10 parcels, 6 points)")

    # 2. Medium Sample
    rng_m = random.Random(1337)
    graph_m = RoadGraph.generate_random(16, rng_m, k_neighbors=4)
    parcels_m = [
        Parcel(
            pid=i + 1,
            dest=rng_m.randint(1, 15),
            weight=rng_m.randint(2, 22),
            priority=rng_m.randint(1, 10),
            deadline=rng_m.randint(1, 10),
            customer=f"MedClient_{i + 1}"
        )
        for i in range(35)
    ]
    export_dataset_json(parcels_m, graph_m, "data/medium_sample.json")
    print("Generated data/medium_sample.json (35 parcels, 16 points)")

    # 3. Large Sample
    rng_l = random.Random(9999)
    graph_l = RoadGraph.generate_random(41, rng_l, k_neighbors=5)
    parcels_l = [
        Parcel(
            pid=i + 1,
            dest=rng_l.randint(1, 40),
            weight=rng_l.randint(2, 25),
            priority=rng_l.randint(1, 10),
            deadline=rng_l.randint(1, 12),
            customer=f"Enterprise_{i + 1}"
        )
        for i in range(100)
    ]
    export_dataset_json(parcels_l, graph_l, "data/large_sample.json")
    print("Generated data/large_sample.json (100 parcels, 41 points)")

    # 4. CSV Exports (from small dataset for tabular inspection)
    with open("data/sample_parcels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Parcel_ID", "Destination_Node", "Weight_KG", "Priority_Score", "Deadline_Hour", "Customer_Name"])
        for p in parcels_s:
            writer.writerow([p.pid, p.dest, p.weight, p.priority, p.deadline, p.customer])
    print("Generated data/sample_parcels.csv")

    with open("data/sample_points.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Point_ID", "X_Coord", "Y_Coord", "Location_Name", "Address"])
        for pt in graph_s.points.values():
            writer.writerow([pt.point_id, pt.x, pt.y, pt.name, pt.address])
    print("Generated data/sample_points.csv")


if __name__ == "__main__":
    generate_all_datasets()
