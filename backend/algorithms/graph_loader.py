from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_GRAPH_PATH = Path(__file__).resolve().parent.parent / "data" / "campus_graph.json"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line surface distance between two GPS coordinates in meters."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@dataclass
class CampusGraph:
    nodes: dict[str, dict[str, Any]]
    adj: dict[str, list[dict[str, Any]]]
    walking_speed_mps: float = 1.35
    metadata: dict[str, Any] | None = None

    def heuristic(self, node_id: str, goal_id: str, mode: str, speed_mps: float) -> float:
        """
        Admissible, consistent straight-line heuristic for A*.
        - mode='distance': lower bound in meters.
        - mode='time': lower bound in seconds (assumes congestion >= 1.0 and penalties >= 1.0).
        """
        u = self.nodes[node_id]
        g = self.nodes[goal_id]
        straight_m = haversine_m(u["lat"], u["lon"], g["lat"], g["lon"])
        if mode == "distance":
            return straight_m
        return straight_m / speed_mps


def load_campus_graph(path: Path = DEFAULT_GRAPH_PATH) -> CampusGraph:
    """Load campus_graph.json into an adjacency-list graph representation."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes: dict[str, dict[str, Any]] = {n["id"]: n for n in data["nodes"]}
    adj: dict[str, list[dict[str, Any]]] = {nid: [] for nid in nodes}

    for edge in data["edges"]:
        u, v = edge["from"], edge["to"]
        common = {
            "distance_m": float(edge["distance_m"]),
            "path_type": edge["path_type"],
            "is_accessible": bool(edge["is_accessible"]),
            "is_open": bool(edge["is_open"]),
            "congestion_level": float(edge["congestion_level"]),
            "bidirectional": bool(edge["bidirectional"]),
        }
        adj[u].append({"to": v, **common})
        if common["bidirectional"]:
            adj[v].append({"to": u, **common})

    meta = data.get("metadata", {})
    speed = float(meta.get("default_walking_speed_mps", 1.35))
    return CampusGraph(nodes=nodes, adj=adj, walking_speed_mps=speed, metadata=meta)