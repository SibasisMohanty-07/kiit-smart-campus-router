from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.algorithms.graph_loader import CampusGraph
from backend.algorithms.routing import (
    AlgorithmName,
    MultiStopResult,
    RouteResult,
    RoutingOptions,
    find_route,
    optimize_multi_stop,
)
from backend.db.database import DEFAULT_SPEED_MPS
from backend.ml.walking_time_model import MODEL_PATH, load_model_bundle, prepare_features

IST = timezone(timedelta(hours=5, minutes=30))
_cached_bundle: dict[str, Any] | None = None
_cached_mtime: float | None = None


def resolve_time_context(
    hour_of_day: int | None,
    is_weekend: bool | None,
) -> tuple[int, bool]:
    now_ist = datetime.now(IST)
    hour = now_ist.hour if hour_of_day is None else int(hour_of_day)
    weekend = (now_ist.weekday() >= 5) if is_weekend is None else bool(is_weekend)
    return hour, weekend


def get_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any] | None:
    """Lazy-load and cache the trained model bundle; auto-refresh if the file changes."""
    global _cached_bundle, _cached_mtime
    if not model_path.exists():
        _cached_bundle = None
        _cached_mtime = None
        return None
    mtime = model_path.stat().st_mtime
    if _cached_bundle is None or _cached_mtime != mtime:
        _cached_bundle = load_model_bundle(model_path)
        _cached_mtime = mtime
    return _cached_bundle


def reload_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any] | None:
    global _cached_bundle, _cached_mtime
    _cached_bundle = None
    _cached_mtime = None
    return get_model_bundle(model_path)


def _lookup_congestion(u: str, edge: dict[str, Any], overrides: dict[tuple[str, str], float]) -> float:
    v = edge["to"]
    if (u, v) in overrides:
        return float(overrides[(u, v)])
    if edge["bidirectional"] and (v, u) in overrides:
        return float(overrides[(v, u)])
    return float(edge["congestion_level"])


def _batch_edge_times(
    graph: CampusGraph,
    options: RoutingOptions,
    bundle: dict[str, Any] | None,
    hour_of_day: int,
    is_weekend: bool,
    weather: str,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """
    Compute per-directed-edge:
    - real_cong: actual congestion level (DB value or request override)
    - baseline_times: static physics travel time in seconds
    - ml_times: ML-predicted travel time in seconds (empty dict if no bundle)
    """
    base_speed = options.walking_speed_mps or graph.walking_speed_mps or DEFAULT_SPEED_MPS
    real_cong: dict[tuple[str, str], float] = {}
    baseline_times: dict[tuple[str, str], float] = {}
    rows: list[dict[str, Any]] = []
    keys: list[tuple[str, str]] = []
    distances: list[float] = []

    for u, edges in graph.adj.items():
        for edge in edges:
            v = edge["to"]
            key = (u, v)
            cong = _lookup_congestion(u, edge, options.congestion_overrides)
            dist = float(edge["distance_m"])
            real_cong[key] = cong
            baseline_times[key] = round((dist / base_speed) * cong, 2)
            if bundle is not None:
                keys.append(key)
                distances.append(dist)
                rows.append(
                    {
                        "distance_m": dist,
                        "congestion_level": cong,
                        "hour_of_day": hour_of_day,
                        "is_weekend": int(is_weekend),
                        "is_accessible": int(bool(edge["is_accessible"])),
                        "path_type": edge["path_type"],
                        "weather": weather,
                    }
                )

    ml_times: dict[tuple[str, str], float] = {}
    if bundle is not None and rows:
        feats = prepare_features(pd.DataFrame(rows))
        preds = np.asarray(bundle["pipeline"].predict(feats), dtype=float)
        max_speed = float(bundle["max_implied_speed_mps"])
        for key, dist, pred in zip(keys, distances, preds):
            lower_bound_s = dist / max_speed
            ml_times[key] = round(max(lower_bound_s, float(pred)), 2)

    return real_cong, baseline_times, ml_times


def _annotate_route(
    result: RouteResult,
    real_cong: dict[tuple[str, str], float],
    baseline_times: dict[tuple[str, str], float],
    ml_times: dict[tuple[str, str], float],
    ml_active: bool,
    override_displayed_time_with_ml: bool,
) -> None:
    for seg in result.segments:
        key = (seg["from"], seg["to"])
        seg["congestion_level"] = real_cong[key]
        seg["baseline_time_s"] = baseline_times[key]
        seg["ml_time_s"] = ml_times.get(key) if ml_active else None
        if override_displayed_time_with_ml and key in ml_times:
            seg["time_s"] = ml_times[key]
    if override_displayed_time_with_ml and ml_active:
        result.total_time_s = round(sum(s["time_s"] for s in result.segments), 2)


def run_route(
    graph: CampusGraph,
    start: str,
    goal: str,
    options: RoutingOptions,
    algorithm: AlgorithmName,
    *,
    use_ml: bool,
    hour_of_day: int | None,
    is_weekend: bool | None,
    weather: str,
) -> tuple[RouteResult | None, bool, str | None]:
    bundle = get_model_bundle() if use_ml else None
    ml_note: str | None = None
    if use_ml and bundle is None:
        ml_note = "ML model not found; fell back to physics baseline."

    hour, weekend = resolve_time_context(hour_of_day, is_weekend)
    real_cong, baseline_times, ml_times = _batch_edge_times(
        graph, options, bundle, hour, weekend, weather
    )
    ml_active = bundle is not None

    if ml_active and options.mode == "time":
        max_speed = float(bundle["max_implied_speed_mps"])
        # Convert each ML time into an equivalent multiplier >= 1.0 so A* stays admissible.
        eff_overrides: dict[tuple[str, str], float] = {}
        for u, edges in graph.adj.items():
            for edge in edges:
                v = edge["to"]
                dist = float(edge["distance_m"])
                pred_s = ml_times[(u, v)]
                eff_overrides[(u, v)] = max(1.0, (pred_s * max_speed) / dist)
        routing_opts = replace(
            options,
            walking_speed_mps=max_speed,
            congestion_overrides=eff_overrides,
        )
    else:
        routing_opts = options

    result = find_route(graph, start, goal, routing_opts, algorithm)
    if result is not None:
        _annotate_route(
            result,
            real_cong,
            baseline_times,
            ml_times,
            ml_active=ml_active,
            override_displayed_time_with_ml=(ml_active and options.mode == "distance"),
        )
    return result, ml_active, ml_note


def run_multi_stop(
    graph: CampusGraph,
    start: str,
    stops: list[str],
    end: str | None,
    options: RoutingOptions,
    algorithm: AlgorithmName,
    *,
    use_ml: bool,
    hour_of_day: int | None,
    is_weekend: bool | None,
    weather: str,
) -> tuple[MultiStopResult | None, bool, str | None]:
    bundle = get_model_bundle() if use_ml else None
    ml_note: str | None = None
    if use_ml and bundle is None:
        ml_note = "ML model not found; fell back to physics baseline."

    hour, weekend = resolve_time_context(hour_of_day, is_weekend)
    real_cong, baseline_times, ml_times = _batch_edge_times(
        graph, options, bundle, hour, weekend, weather
    )
    ml_active = bundle is not None

    if ml_active and options.mode == "time":
        max_speed = float(bundle["max_implied_speed_mps"])
        eff_overrides: dict[tuple[str, str], float] = {}
        for u, edges in graph.adj.items():
            for edge in edges:
                v = edge["to"]
                dist = float(edge["distance_m"])
                eff_overrides[(u, v)] = max(1.0, (ml_times[(u, v)] * max_speed) / dist)
        routing_opts = replace(
            options,
            walking_speed_mps=max_speed,
            congestion_overrides=eff_overrides,
        )
    else:
        routing_opts = options

    multi = optimize_multi_stop(graph, start, stops, end, routing_opts, algorithm)
    if multi is not None:
        override_time = ml_active and options.mode == "distance"
        for leg in multi.legs:
            _annotate_route(
                leg,
                real_cong,
                baseline_times,
                ml_times,
                ml_active=ml_active,
                override_displayed_time_with_ml=override_time,
            )
        if override_time:
            multi.total_time_s = round(sum(leg.total_time_s for leg in multi.legs), 2)
    return multi, ml_active, ml_note