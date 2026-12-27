from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.algorithms.graph_loader import CampusGraph, haversine_m
from backend.algorithms.routing import RouteResult, RoutingOptions
from backend.api.ml_service import (
    get_model_bundle,
    reload_model_bundle,
    resolve_time_context,
    run_multi_stop,
    run_route,
)
from backend.api.schemas import (
    AdminEdgeCreate,
    AdminEdgeUpdate,
    AdminNodeCreate,
    AdminNodeUpdate,
    AdminResponse,
    CompareRoutesRequest,
    CongestionOverride,
    CongestionReportRequest,
    EdgeOut,
    EdgeRef,
    EdgeStatusRequest,
    MultiStopRequest,
    MultiStopResponse,
    NodeOut,
    ObservationRequest,
    RetrainRequest,
    RouteMode,
    RouteRequest,
    RouteResponse,
    SegmentOut,
)
from backend.db.database import (
    DB_PATH,
    DEFAULT_SPEED_MPS,
    db_session,
    find_edge_row,
    init_db,
    load_graph_from_db,
    log_walk_observation,
    report_congestion,
    seed_from_json,
    set_edge_open_status,
)
from backend.ml.walking_time_model import predict_travel_time_s, train_and_compare_models


def get_db_path() -> Path:
    env_path = os.getenv("CAMPUS_DB_PATH")
    return Path(env_path) if env_path else DB_PATH


def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("ADMIN_API_KEY", "").strip()
    if expected and not hmac.compare_digest(x_admin_key or "", expected):
        raise HTTPException(status_code=403, detail="Invalid or missing X-Admin-Key header.")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db_path = get_db_path()
    init_db(db_path)
    with db_session(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    if count == 0:
        seed_from_json(db_path=db_path, overwrite=False)
    get_model_bundle()
    yield


app = FastAPI(
    title="KIIT Smart Campus Route Optimizer API",
    version="0.5.0",
    description="Multi-factor Dijkstra & A* routing, congestion/closure simulation, ML walking-time prediction, and campus graph administration.",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_routing_options(
    *,
    mode: RouteMode,
    accessible_only: bool,
    path_preference: str,
    outdoor_penalty: float,
    walking_speed_mps: float | None,
    closed_edges: list[EdgeRef],
    congestion_overrides: list[CongestionOverride],
) -> RoutingOptions:
    closed = frozenset((e.from_node, e.to_node) for e in closed_edges)
    overrides = {(e.from_node, e.to_node): e.congestion_level for e in congestion_overrides}
    return RoutingOptions(
        mode=mode,
        accessible_only=accessible_only,
        path_preference=path_preference,  # type: ignore[arg-type]
        outdoor_penalty=outdoor_penalty,
        walking_speed_mps=walking_speed_mps,
        closed_edges=closed,
        congestion_overrides=overrides,
    )


def _serialize_route(
    result: RouteResult,
    graph: CampusGraph,
    mode: RouteMode,
    ml_used: bool,
    ml_note: str | None,
) -> RouteResponse:
    segments = [
        SegmentOut(
            from_node=s["from"],
            from_name=graph.nodes[s["from"]]["name"],
            to_node=s["to"],
            to_name=graph.nodes[s["to"]]["name"],
            distance_m=round(float(s["distance_m"]), 2),
            time_s=round(float(s["time_s"]), 2),
            baseline_time_s=round(float(s.get("baseline_time_s", s["time_s"])), 2),
            ml_time_s=s.get("ml_time_s"),
            cost=round(float(s["cost"]), 2),
            path_type=s["path_type"],
            congestion_level=round(float(s["congestion_level"]), 2),
            is_accessible=bool(s["is_accessible"]),
        )
        for s in result.segments
    ]
    return RouteResponse(
        algorithm=result.algorithm,
        mode=mode,
        ml_used=ml_used,
        ml_note=ml_note,
        path=result.path,
        path_names=[graph.nodes[nid]["name"] for nid in result.path],
        coordinates=[[graph.nodes[nid]["lat"], graph.nodes[nid]["lon"]] for nid in result.path],
        total_cost=result.total_cost,
        total_distance_m=result.total_distance_m,
        total_time_s=result.total_time_s,
        total_time_min=round(result.total_time_s / 60.0, 2),
        nodes_expanded=result.nodes_expanded,
        segments=segments,
    )


# ---------------------------------------------------------------------------
# Health & Graph Read Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "KIIT Smart Campus Route Optimizer API is running.",
        "docs": "/docs",
        "health": "/health",
    }
@app.get("/health")
def health(db_path: Path = Depends(get_db_path)) -> dict[str, Any]:
    with db_session(db_path) as conn:
        nodes_n = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edges_n = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        obs_n = conn.execute("SELECT COUNT(*) FROM walk_observations").fetchone()[0]
    bundle = get_model_bundle()
    return {
        "status": "ok",
        "nodes": int(nodes_n),
        "edges": int(edges_n),
        "observations": int(obs_n),
        "ml_model_loaded": bundle is not None,
        "ml_model_name": bundle["model_name"] if bundle else None,
        "admin_key_enabled": bool(os.getenv("ADMIN_API_KEY", "").strip()),
    }


@app.get("/nodes", response_model=list[NodeOut])
def list_nodes(db_path: Path = Depends(get_db_path)) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT id, name, category, lat, lon FROM nodes ORDER BY name"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/edges", response_model=list[EdgeOut])
def list_edges(db_path: Path = Depends(get_db_path)) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, from_node, to_node, distance_m, path_type,
                   is_accessible, is_open, congestion_level, bidirectional, updated_at
            FROM edges
            ORDER BY from_node, to_node
            """
        ).fetchall()
    return [
        {
            **dict(r),
            "is_accessible": bool(r["is_accessible"]),
            "is_open": bool(r["is_open"]),
            "bidirectional": bool(r["bidirectional"]),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Routing Endpoints
# ---------------------------------------------------------------------------
@app.post("/route", response_model=RouteResponse)
def compute_route(req: RouteRequest, db_path: Path = Depends(get_db_path)) -> RouteResponse:
    graph = load_graph_from_db(db_path)
    opts = _to_routing_options(
        mode=req.mode,
        accessible_only=req.accessible_only,
        path_preference=req.path_preference,
        outdoor_penalty=req.outdoor_penalty,
        walking_speed_mps=req.walking_speed_mps,
        closed_edges=req.closed_edges,
        congestion_overrides=req.congestion_overrides,
    )
    try:
        res, ml_used, ml_note = run_route(
            graph,
            req.start,
            req.goal,
            opts,
            req.algorithm,
            use_ml=req.use_ml,
            hour_of_day=req.hour_of_day,
            is_weekend=req.is_weekend,
            weather=req.weather,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if res is None:
        raise HTTPException(
            status_code=404,
            detail="No valid route found under the selected accessibility, path, or closure constraints.",
        )
    return _serialize_route(res, graph, req.mode, ml_used, ml_note)


@app.post("/route/compare")
def compare_routes(req: CompareRoutesRequest, db_path: Path = Depends(get_db_path)) -> dict[str, Any]:
    graph = load_graph_from_db(db_path)
    dist_opts = _to_routing_options(
        mode="distance",
        accessible_only=req.accessible_only,
        path_preference=req.path_preference,
        outdoor_penalty=req.outdoor_penalty,
        walking_speed_mps=req.walking_speed_mps,
        closed_edges=req.closed_edges,
        congestion_overrides=req.congestion_overrides,
    )
    time_opts = _to_routing_options(
        mode="time",
        accessible_only=req.accessible_only,
        path_preference=req.path_preference,
        outdoor_penalty=req.outdoor_penalty,
        walking_speed_mps=req.walking_speed_mps,
        closed_edges=req.closed_edges,
        congestion_overrides=req.congestion_overrides,
    )

    try:
        d_res, d_ml, d_note = run_route(
            graph, req.start, req.goal, dist_opts, "astar",
            use_ml=False, hour_of_day=req.hour_of_day, is_weekend=req.is_weekend, weather=req.weather,
        )
        t_res, t_ml, t_note = run_route(
            graph, req.start, req.goal, time_opts, "astar",
            use_ml=False, hour_of_day=req.hour_of_day, is_weekend=req.is_weekend, weather=req.weather,
        )
        dijk_res, _, _ = run_route(
            graph, req.start, req.goal, time_opts, "dijkstra",
            use_ml=False, hour_of_day=req.hour_of_day, is_weekend=req.is_weekend, weather=req.weather,
        )
        ml_res, ml_used, ml_note = run_route(
            graph, req.start, req.goal, time_opts, "astar",
            use_ml=True, hour_of_day=req.hour_of_day, is_weekend=req.is_weekend, weather=req.weather,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if d_res is None or t_res is None or dijk_res is None:
        raise HTTPException(
            status_code=404,
            detail="No valid route found under the selected constraints.",
        )

    return {
        "shortest_distance": _serialize_route(d_res, graph, "distance", d_ml, d_note).model_dump(),
        "fastest_baseline": _serialize_route(t_res, graph, "time", t_ml, t_note).model_dump(),
        "fastest_ml": (
            _serialize_route(ml_res, graph, "time", ml_used, ml_note).model_dump()
            if (ml_res is not None and ml_used)
            else None
        ),
        "ml_note": ml_note,
        "algorithm_benchmark": {
            "dijkstra_nodes_expanded": dijk_res.nodes_expanded,
            "astar_nodes_expanded": t_res.nodes_expanded,
            "baseline_cost_match": abs(dijk_res.total_cost - t_res.total_cost) <= 0.02,
        },
    }


@app.post("/route/multi-stop", response_model=MultiStopResponse)
def compute_multi_stop(
    req: MultiStopRequest,
    db_path: Path = Depends(get_db_path),
) -> MultiStopResponse:
    graph = load_graph_from_db(db_path)
    opts = _to_routing_options(
        mode=req.mode,
        accessible_only=req.accessible_only,
        path_preference=req.path_preference,
        outdoor_penalty=req.outdoor_penalty,
        walking_speed_mps=req.walking_speed_mps,
        closed_edges=req.closed_edges,
        congestion_overrides=req.congestion_overrides,
    )
    try:
        multi, ml_used, ml_note = run_multi_stop(
            graph,
            req.start,
            req.stops,
            req.end,
            opts,
            req.algorithm,
            use_ml=req.use_ml,
            hour_of_day=req.hour_of_day,
            is_weekend=req.is_weekend,
            weather=req.weather,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if multi is None:
        raise HTTPException(
            status_code=404,
            detail="No feasible multi-stop route found under the selected constraints.",
        )

    legs = [_serialize_route(leg, graph, req.mode, ml_used, ml_note) for leg in multi.legs]
    return MultiStopResponse(
        strategy=multi.strategy,
        ml_used=ml_used,
        ml_note=ml_note,
        ordered_stops=multi.ordered_stops,
        ordered_stop_names=[graph.nodes[nid]["name"] for nid in multi.ordered_stops],
        full_path=multi.full_path,
        full_path_names=[graph.nodes[nid]["name"] for nid in multi.full_path],
        coordinates=[[graph.nodes[nid]["lat"], graph.nodes[nid]["lon"]] for nid in multi.full_path],
        total_cost=multi.total_cost,
        total_distance_m=multi.total_distance_m,
        total_time_s=multi.total_time_s,
        total_time_min=round(multi.total_time_s / 60.0, 2),
        legs=legs,
    )


# ---------------------------------------------------------------------------
# Dynamic Feedback, Closures & Walking-Time Observations
# ---------------------------------------------------------------------------
@app.post("/congestion/report")
def submit_congestion_report(
    req: CongestionReportRequest,
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    res = report_congestion(
        req.from_node,
        req.to_node,
        req.reported_level,
        note=req.note,
        db_path=db_path,
    )
    if res is None:
        raise HTTPException(status_code=404, detail="Edge not found.")
    return {"status": "recorded", **res}


@app.patch("/edges/status")
def toggle_edge_status(
    req: EdgeStatusRequest,
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    updated = set_edge_open_status(
        req.from_node, req.to_node, req.is_open, db_path=db_path
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Edge not found.")
    return {
        "status": "updated",
        "from_node": req.from_node,
        "to_node": req.to_node,
        "is_open": req.is_open,
    }


@app.post("/observations")
def create_observation(
    req: ObservationRequest,
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    with db_session(db_path) as conn:
        row = find_edge_row(conn, req.from_node, req.to_node)
    if row is None:
        raise HTTPException(status_code=404, detail="Edge not found for walk observation.")

    hour, weekend = resolve_time_context(req.hour_of_day, req.is_weekend)
    cong = float(req.congestion_level) if req.congestion_level is not None else float(row["congestion_level"])
    dist = float(row["distance_m"])
    baseline_pred_s = round((dist / DEFAULT_SPEED_MPS) * cong, 2)

    bundle = get_model_bundle()
    ml_pred_s: float | None = None
    if bundle is not None:
        ml_pred_s = predict_travel_time_s(
            bundle,
            distance_m=dist,
            path_type=row["path_type"],
            is_accessible=bool(row["is_accessible"]),
            hour_of_day=hour,
            is_weekend=weekend,
            weather=req.weather,
            congestion_level=cong,
        )

    obs_id = log_walk_observation(
        from_node=row["from_node"],
        to_node=row["to_node"],
        distance_m=dist,
        path_type=row["path_type"],
        is_accessible=bool(row["is_accessible"]),
        hour_of_day=hour,
        is_weekend=weekend,
        weather=req.weather,
        congestion_level=cong,
        baseline_pred_s=baseline_pred_s,
        actual_time_s=req.actual_time_s,
        source="field",
        db_path=db_path,
    )
    return {
        "status": "logged",
        "observation_id": obs_id,
        "source": "field",
        "distance_m": dist,
        "congestion_level": cong,
        "actual_time_s": req.actual_time_s,
        "baseline_pred_s": baseline_pred_s,
        "baseline_error_s": round(req.actual_time_s - baseline_pred_s, 2),
        "ml_pred_s": ml_pred_s,
        "ml_error_s": round(req.actual_time_s - ml_pred_s, 2) if ml_pred_s is not None else None,
    }


@app.get("/observations/summary")
def observation_summary(db_path: Path = Depends(get_db_path)) -> dict[str, Any]:
    with db_session(db_path) as conn:
        counts = {
            r["source"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM walk_observations GROUP BY source"
            ).fetchall()
        }
        field_stats = conn.execute(
            """
            SELECT
                AVG(ABS(actual_time_s - baseline_pred_s)) AS field_baseline_mae_s,
                AVG(actual_time_s) AS avg_actual_s
            FROM walk_observations
            WHERE source = 'field'
            """
        ).fetchone()
    return {
        "counts_by_source": counts,
        "total_observations": sum(counts.values()),
        "field_baseline_mae_s": (
            round(float(field_stats["field_baseline_mae_s"]), 2)
            if field_stats["field_baseline_mae_s"] is not None
            else None
        ),
        "field_avg_actual_s": (
            round(float(field_stats["avg_actual_s"]), 2)
            if field_stats["avg_actual_s"] is not None
            else None
        ),
    }


# ---------------------------------------------------------------------------
# ML Info & Retraining
# ---------------------------------------------------------------------------
@app.get("/ml/metrics")
def ml_metrics() -> dict[str, Any]:
    bundle = get_model_bundle()
    if bundle is None:
        raise HTTPException(
            status_code=404,
            detail="No trained ML model found. Run `python -m backend.ml.walking_time_model` first.",
        )
    return {
        "model_name": bundle["model_name"],
        "metrics": bundle["metrics"],
        "max_implied_speed_mps": bundle["max_implied_speed_mps"],
        "row_count": bundle["row_count"],
        "test_row_count": bundle["test_row_count"],
        "source_counts": bundle["source_counts"],
        "trained_at": bundle["trained_at"],
    }


@app.post("/ml/retrain", dependencies=[Depends(require_admin)])
def retrain_ml_model(
    req: RetrainRequest,
    db_path: Path = Depends(get_db_path),
) -> dict[str, Any]:
    source_filter = "field" if req.field_only else None
    try:
        bundle = train_and_compare_models(db_path=db_path, source_filter=source_filter)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reload_model_bundle()
    return {
        "status": "retrained",
        "model_name": bundle["model_name"],
        "metrics": bundle["metrics"],
        "source_counts": bundle["source_counts"],
        "trained_at": bundle["trained_at"],
    }


# ---------------------------------------------------------------------------
# Admin CRUD Endpoints (Nodes & Edges)
# ---------------------------------------------------------------------------
@app.post("/admin/nodes", response_model=AdminResponse, status_code=201, dependencies=[Depends(require_admin)])
def admin_create_node(
    req: AdminNodeCreate,
    db_path: Path = Depends(get_db_path),
) -> AdminResponse:
    with db_session(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM nodes WHERE id = ?", (req.id,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail=f"Node '{req.id}' already exists.")
        conn.execute(
            "INSERT INTO nodes (id, name, category, lat, lon, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (req.id, req.name, req.category, req.lat, req.lon, _utc_now()),
        )
    return AdminResponse(status="created", data=req.model_dump())


@app.put("/admin/nodes/{node_id}", response_model=AdminResponse, dependencies=[Depends(require_admin)])
def admin_update_node(
    node_id: str,
    req: AdminNodeUpdate,
    db_path: Path = Depends(get_db_path),
) -> AdminResponse:
    updates = req.model_dump(exclude_none=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No fields supplied for update.")

    warnings: list[str] = []
    with db_session(db_path) as conn:
        current = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if current is None:
            raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")

        new_name = updates.get("name", current["name"])
        new_cat = updates.get("category", current["category"])
        new_lat = float(updates.get("lat", current["lat"]))
        new_lon = float(updates.get("lon", current["lon"]))
        conn.execute(
            "UPDATE nodes SET name = ?, category = ?, lat = ?, lon = ?, updated_at = ? WHERE id = ?",
            (new_name, new_cat, new_lat, new_lon, _utc_now(), node_id),
        )

        # Warn if moving a node breaks Haversine admissibility for any attached edge
        attached = conn.execute(
            """
            SELECT e.from_node, e.to_node, e.distance_m, n1.lat AS lat1, n1.lon AS lon1,
                   n2.lat AS lat2, n2.lon AS lon2
            FROM edges e
            JOIN nodes n1 ON n1.id = e.from_node
            JOIN nodes n2 ON n2.id = e.to_node
            WHERE e.from_node = ? OR e.to_node = ?
            """,
            (node_id, node_id),
        ).fetchall()
        for e in attached:
            straight_m = haversine_m(e["lat1"], e["lon1"], e["lat2"], e["lon2"])
            if float(e["distance_m"]) + 1e-6 < straight_m:
                warnings.append(
                    f"Edge {e['from_node']}->{e['to_node']} distance_m ({e['distance_m']} m) "
                    f"< straight-line ({straight_m:.1f} m). Update this edge to keep A* admissible."
                )

    return AdminResponse(
        status="updated",
        data={"id": node_id, "name": new_name, "category": new_cat, "lat": new_lat, "lon": new_lon},
        warnings=warnings,
    )


@app.delete("/admin/nodes/{node_id}", response_model=AdminResponse, dependencies=[Depends(require_admin)])
def admin_delete_node(node_id: str, db_path: Path = Depends(get_db_path)) -> AdminResponse:
    with db_session(db_path) as conn:
        cur = conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    return AdminResponse(status="deleted", data={"id": node_id})


@app.post("/admin/edges", response_model=AdminResponse, status_code=201, dependencies=[Depends(require_admin)])
def admin_create_edge(
    req: AdminEdgeCreate,
    db_path: Path = Depends(get_db_path),
) -> AdminResponse:
    if req.from_node == req.to_node:
        raise HTTPException(status_code=400, detail="Self-loops are not allowed.")

    with db_session(db_path) as conn:
        u = conn.execute("SELECT lat, lon FROM nodes WHERE id = ?", (req.from_node,)).fetchone()
        v = conn.execute("SELECT lat, lon FROM nodes WHERE id = ?", (req.to_node,)).fetchone()
        if u is None or v is None:
            missing = req.from_node if u is None else req.to_node
            raise HTTPException(status_code=404, detail=f"Node '{missing}' not found.")

        existing = find_edge_row(conn, req.from_node, req.to_node)
        if existing is not None:
            raise HTTPException(status_code=409, detail="Edge already exists between these nodes.")
        if req.bidirectional:
            reverse_row = conn.execute(
                "SELECT 1 FROM edges WHERE from_node = ? AND to_node = ?",
                (req.to_node, req.from_node),
            ).fetchone()
            if reverse_row is not None:
                raise HTTPException(
                    status_code=409,
                    detail="A reverse edge already exists; update or delete it before adding a bidirectional edge.",
                )

        straight_m = haversine_m(u["lat"], u["lon"], v["lat"], v["lon"])
        if req.distance_m + 1e-6 < straight_m:
            raise HTTPException(
                status_code=400,
                detail=f"distance_m ({req.distance_m} m) must be >= straight-line distance ({straight_m:.1f} m) for A* admissibility.",
            )

        conn.execute(
            """
            INSERT INTO edges (
                from_node, to_node, distance_m, path_type,
                is_accessible, is_open, congestion_level, bidirectional, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.from_node,
                req.to_node,
                req.distance_m,
                req.path_type,
                int(req.is_accessible),
                int(req.is_open),
                req.congestion_level,
                int(req.bidirectional),
                _utc_now(),
            ),
        )
    return AdminResponse(status="created", data=req.model_dump())


@app.put(
    "/admin/edges/{from_node}/{to_node}",
    response_model=AdminResponse,
    dependencies=[Depends(require_admin)],
)
def admin_update_edge(
    from_node: str,
    to_node: str,
    req: AdminEdgeUpdate,
    db_path: Path = Depends(get_db_path),
) -> AdminResponse:
    updates = req.model_dump(exclude_none=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No fields supplied for update.")

    with db_session(db_path) as conn:
        row = find_edge_row(conn, from_node, to_node)
        if row is None:
            raise HTTPException(status_code=404, detail="Edge not found.")

        new_dist = float(updates.get("distance_m", row["distance_m"]))
        if "distance_m" in updates:
            u = conn.execute("SELECT lat, lon FROM nodes WHERE id = ?", (row["from_node"],)).fetchone()
            v = conn.execute("SELECT lat, lon FROM nodes WHERE id = ?", (row["to_node"],)).fetchone()
            straight_m = haversine_m(u["lat"], u["lon"], v["lat"], v["lon"])
            if new_dist + 1e-6 < straight_m:
                raise HTTPException(
                    status_code=400,
                    detail=f"distance_m ({new_dist} m) must be >= straight-line distance ({straight_m:.1f} m) for A* admissibility.",
                )

        new_type = updates.get("path_type", row["path_type"])
        new_acc = bool(updates.get("is_accessible", row["is_accessible"]))
        new_open = bool(updates.get("is_open", row["is_open"]))
        new_cong = float(updates.get("congestion_level", row["congestion_level"]))
        new_bi = bool(updates.get("bidirectional", row["bidirectional"]))

        conn.execute(
            """
            UPDATE edges SET
                distance_m = ?, path_type = ?, is_accessible = ?,
                is_open = ?, congestion_level = ?, bidirectional = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_dist, new_type, int(new_acc), int(new_open), new_cong, int(new_bi), _utc_now(), row["id"]),
        )
    return AdminResponse(
        status="updated",
        data={
            "from_node": row["from_node"],
            "to_node": row["to_node"],
            "distance_m": new_dist,
            "path_type": new_type,
            "is_accessible": new_acc,
            "is_open": new_open,
            "congestion_level": new_cong,
            "bidirectional": new_bi,
        },
    )


@app.delete(
    "/admin/edges/{from_node}/{to_node}",
    response_model=AdminResponse,
    dependencies=[Depends(require_admin)],
)
def admin_delete_edge(
    from_node: str,
    to_node: str,
    db_path: Path = Depends(get_db_path),
) -> AdminResponse:
    with db_session(db_path) as conn:
        row = find_edge_row(conn, from_node, to_node)
        if row is None:
            raise HTTPException(status_code=404, detail="Edge not found.")
        conn.execute("DELETE FROM edges WHERE id = ?", (row["id"],))
    return AdminResponse(
        status="deleted",
        data={"from_node": row["from_node"], "to_node": row["to_node"]},
    )