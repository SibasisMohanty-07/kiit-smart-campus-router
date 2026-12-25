from __future__ import annotations

import math

from backend.algorithms.graph_loader import load_campus_graph
from backend.algorithms.routing import (
    RoutingOptions,
    astar,
    dijkstra,
    optimize_multi_stop,
    verify_with_networkx,
)


def fmt_path(path: list[str], nodes: dict) -> str:
    return " -> ".join(nodes[n]["name"] for n in path)


def check_scenario(title: str, start: str, goal: str, opts: RoutingOptions) -> None:
    graph = load_campus_graph()
    print(f"\n=== {title} ===")
    d_res = dijkstra(graph, start, goal, opts)
    a_res = astar(graph, start, goal, opts)
    nx_res = verify_with_networkx(graph, start, goal, opts)

    if d_res is None or a_res is None or nx_res is None:
        assert d_res is None and a_res is None and nx_res is None, "Mismatch in reachability!"
        print("Result: No valid route under these constraints (verified by Dijkstra, A*, NetworkX).")
        return

    _nx_path, nx_cost = nx_res
    assert math.isclose(d_res.total_cost, a_res.total_cost, abs_tol=0.02), (
        f"Cost mismatch: Dijkstra={d_res.total_cost}, A*={a_res.total_cost}"
    )
    assert math.isclose(d_res.total_cost, nx_cost, abs_tol=0.02), (
        f"NetworkX mismatch: custom={d_res.total_cost}, nx={nx_cost}"
    )

    print(f"Route:        {fmt_path(a_res.path, graph.nodes)}")
    print(f"Distance:     {a_res.total_distance_m:.1f} m")
    print(f"Est. time:    {a_res.total_time_s:.1f} s ({a_res.total_time_s / 60:.1f} min)")
    print(f"Opt. cost:    {a_res.total_cost:.2f} (mode={opts.mode}, pref={opts.path_preference})")
    print(f"Expanded:     Dijkstra={d_res.nodes_expanded} | A*={a_res.nodes_expanded}  [NetworkX OK]")


def main() -> None:
    graph = load_campus_graph()

    # 1. Baseline fastest route (allows non-accessible shortcut)
    check_scenario(
        "1. Fastest: QC3 -> KIIT Central Library",
        "hostel_q",
        "library",
        RoutingOptions(mode="time"),
    )

    # 2. Accessibility filter (avoids direct library-hostel_q shortcut)
    check_scenario(
        "2. Accessible Only: QC3 -> KIIT Central Library",
        "hostel_q",
        "library",
        RoutingOptions(mode="time", accessible_only=True),
    )

    # 3. Covered/indoor preference flips route away from direct outdoor c2->c3 edge
    check_scenario(
        "3a. Standard (any path): Campus 2 -> Campus 3",
        "c2",
        "c3",
        RoutingOptions(mode="time", path_preference="any"),
    )
    check_scenario(
        "3b. Prefer Covered/Indoor: Campus 2 -> Campus 3",
        "c2",
        "c3",
        RoutingOptions(mode="time", path_preference="prefer_covered_indoor"),
    )

    # 4. Strict covered/indoor only from KP 7AB (no covered exit -> graceful None)
    check_scenario(
        "4. Strict Covered/Indoor Only: KP 7AB -> KIIT Central Library",
        "hostel_kp",
        "library",
        RoutingOptions(mode="time", path_preference="covered_or_indoor_only"),
    )

    # 5. Temporary closure forces detour via Campus 6 & Campus 3
    check_scenario(
        "5. Accessible + Food Court->Library CLOSED",
        "hostel_q",
        "library",
        RoutingOptions(
            mode="time",
            accessible_only=True,
            closed_edges=frozenset({("foodcourt", "library")}),
        ),
    )

    # 6. Multi-destination route optimization
    print("\n=== 6. Multi-Stop: KP 7AB -> [Library, Food Court 1, Campus 6] -> Main Gate ===")
    multi = optimize_multi_stop(
        graph,
        start="hostel_kp",
        stops=["library", "foodcourt", "c6"],
        end="gate",
        options=RoutingOptions(mode="time"),
        algorithm="astar",
    )
    assert multi is not None
    print(f"Strategy:     {multi.strategy}")
    print(f"Stop order:   {fmt_path(multi.ordered_stops, graph.nodes)}")
    print(f"Full path:    {fmt_path(multi.full_path, graph.nodes)}")
    print(f"Total dist:   {multi.total_distance_m:.1f} m")
    print(f"Total time:   {multi.total_time_s:.1f} s ({multi.total_time_s / 60:.1f} min)")

    print("\nALL ROUTING TESTS PASSED!")


if __name__ == "__main__":
    main()