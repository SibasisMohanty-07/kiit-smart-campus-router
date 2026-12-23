from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import networkx as nx

from backend.algorithms.graph_loader import CampusGraph

Mode = Literal["time", "distance"]
PathPreference = Literal["any", "prefer_covered_indoor", "covered_or_indoor_only"]
AlgorithmName = Literal["dijkstra", "astar"]


@dataclass
class RoutingOptions:
    mode: Mode = "time"
    accessible_only: bool = False
    path_preference: PathPreference = "any"
    outdoor_penalty: float = 1.35
    walking_speed_mps: float | None = None
    closed_edges: frozenset[tuple[str, str]] = frozenset()
    congestion_overrides: dict[tuple[str, str], float] = field(default_factory=dict)


@dataclass
class RouteResult:
    algorithm: AlgorithmName
    path: list[str]
    total_cost: float
    total_distance_m: float
    total_time_s: float
    nodes_expanded: int
    segments: list[dict[str, Any]]


@dataclass
class MultiStopResult:
    strategy: str
    ordered_stops: list[str]
    full_path: list[str]
    legs: list[RouteResult]
    total_cost: float
    total_distance_m: float
    total_time_s: float


def _effective_speed(graph: CampusGraph, options: RoutingOptions) -> float:
    speed = options.walking_speed_mps if options.walking_speed_mps is not None else graph.walking_speed_mps
    if speed <= 0:
        raise ValueError(f"walking_speed_mps must be > 0, got {speed}")
    return speed


def _is_edge_closed(u: str, edge: dict[str, Any], options: RoutingOptions) -> bool:
    v = edge["to"]
    if not edge["is_open"]:
        return True
    if (u, v) in options.closed_edges:
        return True
    return edge["bidirectional"] and (v, u) in options.closed_edges


def _get_congestion(u: str, edge: dict[str, Any], options: RoutingOptions) -> float:
    v = edge["to"]
    if (u, v) in options.congestion_overrides:
        level = options.congestion_overrides[(u, v)]
    elif edge["bidirectional"] and (v, u) in options.congestion_overrides:
        level = options.congestion_overrides[(v, u)]
    else:
        level = edge["congestion_level"]

    if level < 1.0:
        raise ValueError(f"congestion_level for {u}->{v} must be >= 1.0, got {level}")
    return float(level)


def compute_edge_metrics(
    u: str,
    edge: dict[str, Any],
    options: RoutingOptions,
    speed_mps: float,
) -> tuple[float, float, float, float] | None:
    """
    Returns (optimization_cost, distance_m, est_time_s, congestion_level),
    or None if the edge cannot be traversed under the given options.
    """
    if _is_edge_closed(u, edge, options):
        return None
    if options.accessible_only and not edge["is_accessible"]:
        return None
    if options.path_preference == "covered_or_indoor_only" and edge["path_type"] == "outdoor":
        return None

    distance_m = edge["distance_m"]
    congestion = _get_congestion(u, edge, options)
    est_time_s = (distance_m / speed_mps) * congestion

    penalty = (
        max(1.0, options.outdoor_penalty)
        if options.path_preference == "prefer_covered_indoor" and edge["path_type"] == "outdoor"
        else 1.0
    )

    base_cost = distance_m if options.mode == "distance" else est_time_s
    return base_cost * penalty, distance_m, est_time_s, congestion


def _build_route_result(
    algorithm: AlgorithmName,
    start: str,
    goal: str,
    total_cost: float,
    nodes_expanded: int,
    prev_edge: dict[str, tuple[str, dict[str, Any]]],
) -> RouteResult:
    path: list[str] = [goal]
    segments: list[dict[str, Any]] = []
    curr = goal
    while curr != start:
        parent, seg = prev_edge[curr]
        segments.append(seg)
        path.append(parent)
        curr = parent

    path.reverse()
    segments.reverse()

    total_distance_m = sum(s["distance_m"] for s in segments)
    total_time_s = sum(s["time_s"] for s in segments)
    return RouteResult(
        algorithm=algorithm,
        path=path,
        total_cost=round(total_cost, 2),
        total_distance_m=round(total_distance_m, 2),
        total_time_s=round(total_time_s, 2),
        nodes_expanded=nodes_expanded,
        segments=segments,
    )


def _validate_endpoints(graph: CampusGraph, start: str, goal: str) -> None:
    if start not in graph.nodes:
        raise ValueError(f"Unknown start node: '{start}'")
    if goal not in graph.nodes:
        raise ValueError(f"Unknown goal node: '{goal}'")


def dijkstra(
    graph: CampusGraph,
    start: str,
    goal: str,
    options: RoutingOptions | None = None,
) -> RouteResult | None:
    """Custom Dijkstra's algorithm using a binary min-heap (O((V + E) log V))."""
    _validate_endpoints(graph, start, goal)
    opts = options or RoutingOptions()
    speed = _effective_speed(graph, opts)

    pq: list[tuple[float, str]] = [(0.0, start)]
    best_cost: dict[str, float] = {start: 0.0}
    prev_edge: dict[str, tuple[str, dict[str, Any]]] = {}
    nodes_expanded = 0

    while pq:
        cost_u, u = heapq.heappop(pq)
        if cost_u > best_cost.get(u, math.inf):
            continue  # Lazy deletion: skip outdated heap entry
        nodes_expanded += 1
        if u == goal:
            return _build_route_result("dijkstra", start, goal, cost_u, nodes_expanded, prev_edge)

        for edge in graph.adj[u]:
            v = edge["to"]
            metrics = compute_edge_metrics(u, edge, opts, speed)
            if metrics is None:
                continue
            edge_cost, dist_m, time_s, congestion = metrics
            cand_cost = cost_u + edge_cost
            if cand_cost < best_cost.get(v, math.inf):
                best_cost[v] = cand_cost
                prev_edge[v] = (
                    u,
                    {
                        "from": u,
                        "to": v,
                        "distance_m": dist_m,
                        "time_s": time_s,
                        "cost": edge_cost,
                        "path_type": edge["path_type"],
                        "congestion_level": congestion,
                        "is_accessible": edge["is_accessible"],
                    },
                )
                heapq.heappush(pq, (cand_cost, v))

    return None


def astar(
    graph: CampusGraph,
    start: str,
    goal: str,
    options: RoutingOptions | None = None,
) -> RouteResult | None:
    """Custom A* search using Haversine lower bound as an admissible heuristic."""
    _validate_endpoints(graph, start, goal)
    opts = options or RoutingOptions()
    speed = _effective_speed(graph, opts)

    start_h = graph.heuristic(start, goal, opts.mode, speed)
    pq: list[tuple[float, float, str]] = [(start_h, 0.0, start)]
    g_score: dict[str, float] = {start: 0.0}
    prev_edge: dict[str, tuple[str, dict[str, Any]]] = {}
    nodes_expanded = 0

    while pq:
        _f, g_u, u = heapq.heappop(pq)
        if g_u > g_score.get(u, math.inf):
            continue
        nodes_expanded += 1
        if u == goal:
            return _build_route_result("astar", start, goal, g_u, nodes_expanded, prev_edge)

        for edge in graph.adj[u]:
            v = edge["to"]
            metrics = compute_edge_metrics(u, edge, opts, speed)
            if metrics is None:
                continue
            edge_cost, dist_m, time_s, congestion = metrics
            tentative_g = g_u + edge_cost
            if tentative_g < g_score.get(v, math.inf):
                g_score[v] = tentative_g
                prev_edge[v] = (
                    u,
                    {
                        "from": u,
                        "to": v,
                        "distance_m": dist_m,
                        "time_s": time_s,
                        "cost": edge_cost,
                        "path_type": edge["path_type"],
                        "congestion_level": congestion,
                        "is_accessible": edge["is_accessible"],
                    },
                )
                f_v = tentative_g + graph.heuristic(v, goal, opts.mode, speed)
                heapq.heappush(pq, (f_v, tentative_g, v))

    return None


def verify_with_networkx(
    graph: CampusGraph,
    start: str,
    goal: str,
    options: RoutingOptions | None = None,
) -> tuple[list[str], float] | None:
    """Reference check using NetworkX's DiGraph Dijkstra (handles one-way edges too)."""
    _validate_endpoints(graph, start, goal)
    opts = options or RoutingOptions()
    speed = _effective_speed(graph, opts)

    G = nx.DiGraph()
    for nid in graph.nodes:
        G.add_node(nid)
    for u, edges in graph.adj.items():
        for edge in edges:
            metrics = compute_edge_metrics(u, edge, opts, speed)
            if metrics is not None:
                cost, _dist_m, _time_s, _cong = metrics
                G.add_edge(u, edge["to"], weight=cost)

    try:
        path = nx.dijkstra_path(G, start, goal, weight="weight")
        total_cost = nx.dijkstra_path_length(G, start, goal, weight="weight")
        return path, round(float(total_cost), 2)
    except nx.NetworkXNoPath:
        return None


def find_route(
    graph: CampusGraph,
    start: str,
    goal: str,
    options: RoutingOptions | None = None,
    algorithm: AlgorithmName = "astar",
) -> RouteResult | None:
    if algorithm == "dijkstra":
        return dijkstra(graph, start, goal, options)
    return astar(graph, start, goal, options)


def optimize_multi_stop(
    graph: CampusGraph,
    start: str,
    stops: list[str],
    end: str | None = None,
    options: RoutingOptions | None = None,
    algorithm: AlgorithmName = "astar",
    exact_limit: int = 8,
) -> MultiStopResult | None:
    """
    Order intermediate stops to minimize total routing cost.
    - Uses exact permutation search when len(stops) <= exact_limit.
    - Falls back to greedy Nearest Neighbor for larger stop counts.
    """
    opts = options or RoutingOptions()
    for nid in [start, *stops, *([end] if end else [])]:
        if nid not in graph.nodes:
            raise ValueError(f"Unknown node in multi-stop request: '{nid}'")

    # Deduplicate intermediate stops; keep start/end clean (round trips still work!)
    excluded = {start} if end is None else {start, end}
    clean_stops = [s for s in dict.fromkeys(stops) if s not in excluded]

    if not clean_stops:
        if end is None:
            single = find_route(graph, start, start, opts, algorithm)
            assert single is not None
            return MultiStopResult("trivial", [start], [start], [single], 0.0, 0.0, 0.0)
        leg = find_route(graph, start, end, opts, algorithm)
        if leg is None:
            return None
        return MultiStopResult(
            "direct", [start, end], leg.path, [leg], leg.total_cost, leg.total_distance_m, leg.total_time_s
        )

    # Precompute pairwise shortest paths across all relevant waypoints
    waypoints = list(dict.fromkeys([start, *clean_stops, *([end] if end else [])]))
    pair_cache: dict[tuple[str, str], RouteResult | None] = {}
    for a in waypoints:
        for b in waypoints:
            if a != b:
                pair_cache[(a, b)] = find_route(graph, a, b, opts, algorithm)

    best_order: list[str] | None = None
    best_legs: list[RouteResult] | None = None
    best_cost = math.inf

    if len(clean_stops) <= exact_limit:
        strategy = "exact_permutations"
        for perm in itertools.permutations(clean_stops):
            seq = [start, *perm, *([end] if end is not None else [])]
            legs: list[RouteResult] = []
            total = 0.0
            feasible = True
            for i in range(len(seq) - 1):
                leg = pair_cache[(seq[i], seq[i + 1])]
                if leg is None:
                    feasible = False
                    break
                legs.append(leg)
                total += leg.total_cost
            if feasible and total < best_cost:
                best_cost = total
                best_order = seq
                best_legs = legs
    else:
        strategy = "nearest_neighbor"
        remaining = set(clean_stops)
        seq = [start]
        legs = []
        curr = start
        feasible = True
        while remaining:
            candidates = [(pair_cache[(curr, s)], s) for s in remaining]
            reachable = [(r, s) for r, s in candidates if r is not None]
            if not reachable:
                feasible = False
                break
            next_leg, next_stop = min(reachable, key=lambda item: item[0].total_cost)
            legs.append(next_leg)
            seq.append(next_stop)
            remaining.remove(next_stop)
            curr = next_stop

        if feasible and end is not None:
            final_leg = pair_cache[(curr, end)]
            if final_leg is None:
                feasible = False
            else:
                legs.append(final_leg)
                seq.append(end)

        if feasible:
            best_order = seq
            best_legs = legs
            best_cost = sum(leg.total_cost for leg in legs)

    if best_order is None or best_legs is None:
        return None

    full_path = [best_order[0]]
    for leg in best_legs:
        full_path.extend(leg.path[1:])

    return MultiStopResult(
        strategy=strategy,
        ordered_stops=best_order,
        full_path=full_path,
        legs=best_legs,
        total_cost=round(best_cost, 2),
        total_distance_m=round(sum(leg.total_distance_m for leg in best_legs), 2),
        total_time_s=round(sum(leg.total_time_s for leg in best_legs), 2),
    )