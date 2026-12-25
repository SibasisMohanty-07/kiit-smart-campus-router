from __future__ import annotations

import argparse

from backend.algorithms.routing import RoutingOptions, astar
from backend.db.database import DB_PATH, load_graph_from_db, seed_from_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize and seed campus.db from campus_graph.json")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Overwrite existing nodes/edges from campus_graph.json (keeps walk_observations).",
    )
    args = parser.parse_args()

    nodes_n, edges_n = seed_from_json(overwrite=args.reset)
    print(f"Database ready at: {DB_PATH}")
    print(f"Nodes in SQLite: {nodes_n} | Edges in SQLite: {edges_n}")

    graph = load_graph_from_db()
    route = astar(graph, "hostel_q", "library", RoutingOptions(mode="time"))
    assert route is not None, "Expected a valid route from hostel_q to library"
    names = " -> ".join(graph.nodes[n]["name"] for n in route.path)
    print(f"SQLite routing check (QC3 -> Library): {names} ({route.total_distance_m:.1f} m, {route.total_time_s:.1f} s)")


if __name__ == "__main__":
    main()