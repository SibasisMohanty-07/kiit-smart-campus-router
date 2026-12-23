import json
import math
from collections import deque
from pathlib import Path

EARTH_RADIUS_M = 6_371_000.0
VALID_PATH_TYPES = {"outdoor", "covered", "indoor"}
DATA_PATH = Path(__file__).parent / "campus_graph.json"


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


def validate_graph(path: Path) -> None:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    errors: list[str] = []
    warnings: list[str] = []

    nodes_list = data.get("nodes", [])
    edges_list = data.get("edges", [])

    # 1. Validate nodes
    nodes: dict[str, dict] = {}
    required_node_keys = {"id", "name", "category", "lat", "lon"}
    for i, node in enumerate(nodes_list):
        missing = required_node_keys - node.keys()
        if missing:
            errors.append(f"Node index {i} missing keys: {sorted(missing)}")
            continue
        nid = node["id"]
        if nid in nodes:
            errors.append(f"Duplicate node ID: '{nid}'")
            continue
        if not (-90 <= node["lat"] <= 90 and -180 <= node["lon"] <= 180):
            errors.append(f"Node '{nid}' has invalid lat/lon: ({node['lat']}, {node['lon']})")
        nodes[nid] = node

    # 2. Validate edges and build adjacency map for connectivity check
    adj: dict[str, list[str]] = {nid: [] for nid in nodes}
    seen_edges: set[tuple[str, str]] = set()
    required_edge_keys = {
        "from",
        "to",
        "distance_m",
        "path_type",
        "is_accessible",
        "is_open",
        "congestion_level",
        "bidirectional",
    }

    for i, edge in enumerate(edges_list):
        missing = required_edge_keys - edge.keys()
        if missing:
            errors.append(f"Edge index {i} missing keys: {sorted(missing)}")
            continue

        u, v = edge["from"], edge["to"]
        if u not in nodes:
            errors.append(f"Edge {i}: unknown 'from' node '{u}'")
            continue
        if v not in nodes:
            errors.append(f"Edge {i}: unknown 'to' node '{v}'")
            continue
        if u == v:
            errors.append(f"Edge {i}: self-loop on '{u}'")
            continue

        edge_key = (u, v) if not edge["bidirectional"] else tuple(sorted((u, v)))
        if edge_key in seen_edges:
            errors.append(f"Edge {i}: duplicate edge between '{u}' and '{v}'")
        seen_edges.add(edge_key)

        if edge["path_type"] not in VALID_PATH_TYPES:
            errors.append(f"Edge {u}->{v}: invalid path_type '{edge['path_type']}'")
        if not isinstance(edge["is_accessible"], bool) or not isinstance(edge["is_open"], bool):
            errors.append(f"Edge {u}->{v}: is_accessible and is_open must be booleans")
        if not isinstance(edge["bidirectional"], bool):
            errors.append(f"Edge {u}->{v}: bidirectional must be a boolean")
        if not (1.0 <= edge["congestion_level"] <= 3.0):
            errors.append(f"Edge {u}->{v}: congestion_level {edge['congestion_level']} out of [1.0, 3.0]")
        if edge["distance_m"] <= 0:
            errors.append(f"Edge {u}->{v}: distance_m must be > 0")
            continue

        # Haversine admissibility check for A*
        straight_m = haversine_m(
            nodes[u]["lat"], nodes[u]["lon"], nodes[v]["lat"], nodes[v]["lon"]
        )
        if edge["distance_m"] + 1e-6 < straight_m:
            warnings.append(
                f"Edge {u}->{v}: distance_m ({edge['distance_m']} m) < straight-line "
                f"({straight_m:.1f} m). This breaks A* heuristic admissibility!"
            )

        if edge["is_open"]:
            adj[u].append(v)
            if edge["bidirectional"]:
                adj[v].append(u)

    # 3. Check reachability (BFS from first node)
    unreachable: list[str] = []
    if nodes:
        start = next(iter(nodes))
        visited = {start}
        queue = deque([start])
        while queue:
            curr = queue.popleft()
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        unreachable = sorted(set(nodes) - visited)
        if unreachable:
            errors.append(f"Unreachable nodes from '{start}': {unreachable}")

    # 4. Print report
    print(f"Nodes loaded: {len(nodes)}")
    print(f"Edges loaded: {len(edges_list)}")
    if nodes:
        avg_deg = sum(len(nbrs) for nbrs in adj.values()) / len(nodes)
        print(f"Average open degree: {avg_deg:.2f}")

    if data.get("metadata", {}).get("is_placeholder_coordinates"):
        print("NOTE: Using placeholder coordinates (swap with real KIIT GPS points when ready).")

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)

    print("\nALL CHECKS PASSED!" if not warnings else "\nSCHEMA OK (review warnings above).")


if __name__ == "__main__":
    validate_graph(DATA_PATH)