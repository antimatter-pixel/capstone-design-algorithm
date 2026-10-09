#!/usr/bin/env python3
"""
Intelligent Courier Planner - Design & Analysis of Algorithms project
Pipeline:
  1. Graph      : road network + Dijkstra (shortest paths / metric closure)
  2. Sorting    : merge sort parcels by priority (desc), weight (asc)
  3. DP         : 0/1 knapsack packs max-priority parcels per vehicle
                  Held-Karp DP gives the exact optimal tour (small stop count)
  4. Approx     : MST-based 2-approx TSP (graph + preorder walk)
                  First-Fit-Decreasing bin packing (11/9 OPT + 6/9) as bound
Usage: python courier_planner.py [--parcels 15 --points 8 --vehicles 3 --cap 50 --seed 7]
"""
import argparse, heapq, math, random
from dataclasses import dataclass


@dataclass
class Parcel:
    pid: int
    weight: int
    priority: int
    dest: int


# ---------------- 1. GRAPH: road network + Dijkstra ----------------
def build_graph(n, rng, k=3):
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]
    d = lambda a, b: math.dist(pts[a], pts[b])
    adj = {i: {} for i in range(n)}

    def link(a, b):
        w = round(d(a, b) * rng.uniform(1.0, 1.3), 2)  # road factor
        adj[a][b] = adj[b][a] = w

    for i in range(n):
        for j in sorted(range(n), key=lambda x: d(i, x))[1:k + 1]:
            link(i, j)
        if i:  # guarantees connectivity
            link(i, min(range(i), key=lambda x: d(i, x)))
    return pts, adj


def dijkstra(adj, src):
    dist = {v: math.inf for v in adj}
    prev = {}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist[u]:
            continue
        for v, w in adj[u].items():
            if du + w < dist[v]:
                dist[v], prev[v] = du + w, u
                heapq.heappush(pq, (dist[v], v))
    return dist, prev


def road_path(prev, s, t):
    p = [t]
    while p[-1] != s:
        p.append(prev[p[-1]])
    return p[::-1]


# ---------------- 2. SORTING: merge sort O(n log n) ----------------
def merge_sort(a, key):
    if len(a) <= 1:
        return a
    m = len(a) // 2
    L, R = merge_sort(a[:m], key), merge_sort(a[m:], key)
    out, i, j = [], 0, 0
    while i < len(L) and j < len(R):
        if key(L[i]) <= key(R[j]):
            out.append(L[i]); i += 1
        else:
            out.append(R[j]); j += 1
    return out + L[i:] + R[j:]


# ---------------- 3a. DP: 0/1 knapsack O(nW) ----------------
def knapsack(items, cap):
    n = len(items)
    dp = [[0] * (cap + 1) for _ in range(n + 1)]
    for i, p in enumerate(items, 1):
        for w in range(cap + 1):
            dp[i][w] = dp[i - 1][w]
            if p.weight <= w:
                dp[i][w] = max(dp[i][w], dp[i - 1][w - p.weight] + p.priority)
    chosen, w = [], cap
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(items[i - 1]); w -= items[i - 1].weight
    return chosen[::-1], dp[n][cap]


# ---------------- 3b. DP: Held-Karp TSP O(2^m m^2) ----------------
def held_karp(D):
    m = len(D) - 1
    if m == 0:
        return 0, [0, 0]
    N, INF = 1 << m, math.inf
    dp = [[INF] * m for _ in range(N)]
    par = [[-1] * m for _ in range(N)]
    for j in range(m):
        dp[1 << j][j] = D[0][j + 1]
    for mask in range(1, N):
        for j in range(m):
            if not (mask >> j) & 1 or dp[mask][j] == INF:
                continue
            for k in range(m):
                if (mask >> k) & 1:
                    continue
                nm, c = mask | (1 << k), dp[mask][j] + D[j + 1][k + 1]
                if c < dp[nm][k]:
                    dp[nm][k], par[nm][k] = c, j
    full = N - 1
    best, j = min((dp[full][j] + D[j + 1][0], j) for j in range(m))
    order, mask = [], full
    while j != -1:
        order.append(j + 1)
        pj = par[mask][j]; mask ^= 1 << j; j = pj
    return best, [0] + order[::-1] + [0]


# ---------------- 4a. APPROX: MST 2-approximation TSP ----------------
def mst_tsp(D):
    n = len(D)
    inT, key, par = [False] * n, [math.inf] * n, [-1] * n
    key[0] = 0
    kids = {i: [] for i in range(n)}
    for _ in range(n):
        u = min((i for i in range(n) if not inT[i]), key=lambda i: key[i])
        inT[u] = True
        if par[u] != -1:
            kids[par[u]].append(u)
        for v in range(n):
            if not inT[v] and D[u][v] < key[v]:
                key[v], par[v] = D[u][v], u
    tour, st = [], [0]
    while st:  # preorder walk (shortcutting is valid: triangle inequality)
        u = st.pop(); tour.append(u); st.extend(reversed(kids[u]))
    tour.append(0)
    return sum(D[a][b] for a, b in zip(tour, tour[1:])), tour


# ---------------- 4b. APPROX: First-Fit Decreasing bin packing ----------------
def ffd_bins(parcels, cap):
    bins = []
    for p in merge_sort(parcels, key=lambda p: -p.weight):
        for b in bins:
            if b[0] + p.weight <= cap:
                b[0] += p.weight; b[1].append(p); break
        else:
            bins.append([p.weight, [p]])
    return bins


# ---------------- PLANNER ----------------
def plan(parcels, adj, vehicles, cap, hk_limit=12):
    DIST = {v: dijkstra(adj, v) for v in adj}  # all-pairs via Dijkstra
    remaining = merge_sort(parcels, key=lambda p: (-p.priority, p.weight))
    print(f"Parcels: {len(parcels)} | total weight {sum(p.weight for p in parcels)}"
          f" | fleet {vehicles} x cap {cap}")
    print(f"FFD approx bound: {len(ffd_bins(parcels, cap))} vehicles needed for everything\n")
    total_dist = total_val = 0
    for v in range(1, vehicles + 1):
        load, val = knapsack(remaining, cap)
        if not load:
            break
        ids = {p.pid for p in load}
        remaining = [p for p in remaining if p.pid not in ids]
        stops = merge_sort(list({p.dest for p in load}), key=lambda s: DIST[0][0][s])
        nodes = [0] + stops
        D = [[DIST[a][0][b] for b in nodes] for a in nodes]
        mst_c, mst_t = mst_tsp(D)
        if len(stops) <= hk_limit:
            cost, tour = held_karp(D)
            note = f"Held-Karp optimal; MST 2-approx = {mst_c:.1f} (ratio {mst_c / cost:.2f}, bound 2.00)"
        else:
            cost, tour, note = mst_c, mst_t, "MST 2-approximation"
        order = [nodes[i] for i in tour]
        full = [0]
        for a, b in zip(order, order[1:]):
            full += road_path(DIST[a][1], a, b)[1:]
        seq = [s for s in order[1:-1]]
        loading = merge_sort(load, key=lambda p: -seq.index(p.dest))  # last stop loaded first (LIFO)
        print(f"Vehicle {v}: weight {sum(p.weight for p in load)}/{cap}, priority {val}")
        print(f"  Load order  : {[f'P{p.pid}(d{p.dest},{p.weight}kg)' for p in loading]}")
        print(f"  Stop order  : {' -> '.join(map(str, order))}")
        print(f"  Road path   : {' -> '.join(map(str, full))}")
        print(f"  Distance    : {cost:.1f}  [{note}]\n")
        total_dist += cost; total_val += val
    print(f"TOTAL distance {total_dist:.1f} | priority delivered {total_val}"
          f"/{sum(p.priority for p in parcels)}")
    if remaining:
        print("Deferred to next run:", [f"P{p.pid}(pri {p.priority})" for p in remaining])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parcels", type=int, default=15)
    ap.add_argument("--points", type=int, default=8)
    ap.add_argument("--vehicles", type=int, default=3)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pts, adj = build_graph(a.points + 1, rng)  # node 0 = depot
    parcels = [Parcel(i + 1, rng.randint(2, 20), rng.randint(1, 10), rng.randint(1, a.points))
               for i in range(a.parcels)]
    plan(parcels, adj, a.vehicles, a.cap)
