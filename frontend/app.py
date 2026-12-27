from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

import folium
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_API_URL = os.getenv("CAMPUS_API_URL", "http://127.0.0.1:8000").rstrip("/")

CATEGORY_COLORS = {
    "hostel": "purple",
    "academic": "blue",
    "library": "darkgreen",
    "dining": "orange",
    "facility": "cadetblue",
    "gate": "red",
    "landmark": "gray",
}

PATH_COLORS = {
    "indoor": "#16a34a",   # green
    "covered": "#2563eb",  # blue
    "outdoor": "#64748b",  # slate
}

st.set_page_config(
    page_title="KIIT Smart Campus Route Optimizer",
    page_icon="🗺️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# API Helper Functions
# ---------------------------------------------------------------------------
def api_request(
    method: str,
    path: str,
    *,
    base_url: str,
    json_body: dict[str, Any] | None = None,
    admin_key: str | None = None,
) -> tuple[bool, Any]:
    headers: dict[str, str] = {}
    if admin_key:
        headers["X-Admin-Key"] = admin_key
    try:
        resp = requests.request(
            method,
            f"{base_url}{path}",
            json=json_body,
            headers=headers,
            timeout=15,
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return False, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json()
    except requests.ConnectionError:
        return False, (
            f"Cannot connect to FastAPI at `{base_url}`. "
            "Make sure `uvicorn backend.api.main:app --reload` is running in another terminal."
        )
    except Exception as exc:
        return False, str(exc)


def fetch_graph(base_url: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    ok_n, nodes = api_request("GET", "/nodes", base_url=base_url)
    ok_e, edges = api_request("GET", "/edges", base_url=base_url)
    if not ok_n:
        st.error(nodes)
        return None
    if not ok_e:
        st.error(edges)
        return None
    return nodes, edges


def build_campus_map(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    route_coords: list[list[float]] | None = None,
    secondary_coords: list[list[float]] | None = None,
    closed_overrides: set[tuple[str, str]] | None = None,
    highlight_stops: list[str] | None = None,
) -> folium.Map:
    node_map = {n["id"]: n for n in nodes}
    avg_lat = sum(n["lat"] for n in nodes) / len(nodes) if nodes else 20.3535
    avg_lon = sum(n["lon"] for n in nodes) / len(nodes) if nodes else 85.8180

    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=16, tiles="OpenStreetMap")
    closed_set = closed_overrides or set()

    # Draw base campus walkways
    for e in edges:
        u = node_map.get(e["from_node"])
        v = node_map.get(e["to_node"])
        if not u or not v:
            continue

        is_temp_closed = (e["from_node"], e["to_node"]) in closed_set or (
            e["bidirectional"] and (e["to_node"], e["from_node"]) in closed_set
        )
        is_closed = (not e["is_open"]) or is_temp_closed

        if is_closed:
            color, weight, dash = "#dc2626", 3, "6, 6"
            status_txt = "CLOSED"
        else:
            color = PATH_COLORS.get(e["path_type"], "#64748b")
            weight = 3
            dash = None
            status_txt = f"Open ({e['path_type']}, cong={e['congestion_level']:.2f})"

        tooltip = f"{u['name']} ↔ {v['name']} | {e['distance_m']:.0f} m | {status_txt}"
        folium.PolyLine(
            locations=[[u["lat"], u["lon"]], [v["lat"], v["lon"]]],
            color=color,
            weight=weight,
            opacity=0.65,
            dash_array=dash,
            tooltip=tooltip,
        ).add_to(m)

    # Optional secondary comparison route (e.g., shortest distance)
    if secondary_coords and len(secondary_coords) >= 2:
        folium.PolyLine(
            locations=secondary_coords,
            color="#f59e0b",
            weight=5,
            opacity=0.85,
            dash_array="8, 6",
            tooltip="Comparison route",
        ).add_to(m)

    # Active recommended route
    if route_coords and len(route_coords) >= 2:
        folium.PolyLine(
            locations=route_coords,
            color="#e11d48",
            weight=6,
            opacity=0.95,
            tooltip="Recommended route",
        ).add_to(m)

    # Draw node markers
    stop_set = set(highlight_stops or [])
    for n in nodes:
        cat = n["category"]
        color = "red" if n["id"] in stop_set else CATEGORY_COLORS.get(cat, "blue")
        popup_html = f"<b>{n['name']}</b><br/>ID: <code>{n['id']}</code><br/>Type: {cat}"
        folium.Marker(
            location=[n["lat"], n["lon"]],
            tooltip=n["name"],
            popup=folium.Popup(popup_html, max_width=220),
            icon=folium.Icon(color=color, icon="info-sign"),
        ).add_to(m)

    return m


# ---------------------------------------------------------------------------
# Sidebar: Backend Connection & Health
# ---------------------------------------------------------------------------
st.sidebar.title("🗺️ KIIT Router")
api_url = st.sidebar.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")

ok_health, health_data = api_request("GET", "/health", base_url=api_url)
if ok_health:
    st.sidebar.success("API Connected")
    st.sidebar.caption(
        f"Nodes: **{health_data['nodes']}** | Edges: **{health_data['edges']}** | "
        f"Obs: **{health_data['observations']}**"
    )
    ml_badge = (
        f"Loaded (`{health_data['ml_model_name']}`)"
        if health_data.get("ml_model_loaded")
        else "Not loaded (physics fallback)"
    )
    st.sidebar.caption(f"ML Model: {ml_badge}")
else:
    st.sidebar.error("API Offline")

st.sidebar.markdown("---")
st.sidebar.caption("Map legend: 🟢 Indoor · 🔵 Covered · ⚪ Outdoor · 🔴 Closed / Active Route")

# ---------------------------------------------------------------------------
# Load Graph
# ---------------------------------------------------------------------------
st.title("KIIT University — Smart Campus Route Optimizer")
graph_data = fetch_graph(api_url)
if graph_data is None:
    st.stop()

nodes, edges = graph_data
node_name_by_id = {n["id"]: n["name"] for n in nodes}
node_ids = [n["id"] for n in nodes]
edge_labels = {
    f"{node_name_by_id.get(e['from_node'], e['from_node'])} ↔ {node_name_by_id.get(e['to_node'], e['to_node'])} ({e['distance_m']:.0f} m)": (
        e["from_node"],
        e["to_node"],
    )
    for e in edges
}

tab_route, tab_multi, tab_feedback, tab_admin = st.tabs(
    ["🧭 Route Finder", "📍 Multi-Stop", "📢 Feedback & Closures", "⚙️ Admin & ML"]
)

# ===========================================================================
# TAB 1: SINGLE ROUTE & COMPARISON
# ===========================================================================
with tab_route:
    col_ctrl, col_map = st.columns([1, 2], gap="large")
    now_ist = datetime.now(IST)

    with col_ctrl:
        st.subheader("Plan Route")
        default_start = node_ids.index("hostel_q") if "hostel_q" in node_ids else 0
        default_goal = node_ids.index("library") if "library" in node_ids else min(1, len(node_ids) - 1)

        start_id = st.selectbox(
            "Start",
            node_ids,
            index=default_start,
            format_func=lambda nid: node_name_by_id[nid],
            key="r_start",
        )
        goal_id = st.selectbox(
            "Destination",
            node_ids,
            index=default_goal,
            format_func=lambda nid: node_name_by_id[nid],
            key="r_goal",
        )
        algorithm = st.radio("Algorithm", ["astar", "dijkstra"], horizontal=True)
        mode = st.radio("Optimize for", ["time", "distance"], horizontal=True)
        accessible_only = st.checkbox("Accessible routes only (avoid stairs)")
        path_pref = st.selectbox(
            "Indoor / Covered preference",
            ["any", "prefer_covered_indoor", "covered_or_indoor_only"],
        )
        use_ml = st.checkbox("Use ML walking-time predictions", value=True)
        weather = st.selectbox("Weather", ["clear", "hot", "rain"])
        hour = st.slider("Hour of day (IST)", 0, 23, now_ist.hour)
        is_weekend = st.checkbox("Weekend schedule", value=(now_ist.weekday() >= 5))

        temp_closed_labels = st.multiselect(
            "Simulate temporary path closures",
            options=list(edge_labels.keys()),
        )
        closed_payload = [
            {"from_node": edge_labels[lbl][0], "to_node": edge_labels[lbl][1]}
            for lbl in temp_closed_labels
        ]
        closed_set = {edge_labels[lbl] for lbl in temp_closed_labels}

        c_btn1, c_btn2 = st.columns(2)
        run_single = c_btn1.button("Find Best Route", type="primary", use_container_width=True)
        run_compare = c_btn2.button("Compare All", use_container_width=True)

    if run_single:
        ok, res = api_request(
            "POST",
            "/route",
            base_url=api_url,
            json_body={
                "start": start_id,
                "goal": goal_id,
                "algorithm": algorithm,
                "mode": mode,
                "accessible_only": accessible_only,
                "path_preference": path_pref,
                "closed_edges": closed_payload,
                "use_ml": use_ml,
                "hour_of_day": hour,
                "is_weekend": is_weekend,
                "weather": weather,
            },
        )
        st.session_state["last_route"] = (ok, res, closed_set)
        st.session_state.pop("last_compare", None)

    if run_compare:
        ok, res = api_request(
            "POST",
            "/route/compare",
            base_url=api_url,
            json_body={
                "start": start_id,
                "goal": goal_id,
                "accessible_only": accessible_only,
                "path_preference": path_pref,
                "closed_edges": closed_payload,
                "hour_of_day": hour,
                "is_weekend": is_weekend,
                "weather": weather,
            },
        )
        st.session_state["last_compare"] = (ok, res, closed_set)
        st.session_state.pop("last_route", None)

    with col_map:
        active_coords = None
        secondary_coords = None
        map_closed: set[tuple[str, str]] = closed_set

        if "last_route" in st.session_state:
            ok, data, map_closed = st.session_state["last_route"]
            if ok:
                active_coords = data["coordinates"]
        elif "last_compare" in st.session_state:
            ok, data, map_closed = st.session_state["last_compare"]
            if ok:
                primary = data.get("fastest_ml") or data["fastest_baseline"]
                active_coords = primary["coordinates"]
                secondary_coords = data["shortest_distance"]["coordinates"]

        campus_map = build_campus_map(
            nodes,
            edges,
            route_coords=active_coords,
            secondary_coords=secondary_coords,
            closed_overrides=map_closed,
            highlight_stops=[start_id, goal_id],
        )
        st_folium(campus_map, width=None, height=460, returned_objects=[])

        if "last_route" in st.session_state:
            ok, data, _ = st.session_state["last_route"]
            if not ok:
                st.error(data)
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Distance", f"{data['total_distance_m']:.0f} m")
                m2.metric("Est. Time", f"{data['total_time_min']:.1f} min")
                m3.metric("Nodes Expanded", data["nodes_expanded"])
                m4.metric("ML Active", "Yes" if data["ml_used"] else "No")
                st.markdown("**Path:** " + " → ".join(data["path_names"]))
                if data.get("ml_note"):
                    st.warning(data["ml_note"])
                seg_df = pd.DataFrame(data["segments"])[
                    ["from_name", "to_name", "distance_m", "path_type", "congestion_level", "baseline_time_s", "ml_time_s", "is_accessible"]
                ]
                st.dataframe(seg_df, use_container_width=True, hide_index=True)

        elif "last_compare" in st.session_state:
            ok, data, _ = st.session_state["last_compare"]
            if not ok:
                st.error(data)
            else:
                rows = []
                for key, label in [
                    ("shortest_distance", "Shortest Distance (A*)"),
                    ("fastest_baseline", "Fastest Baseline (A*)"),
                    ("fastest_ml", "Fastest ML (A*)"),
                ]:
                    r = data.get(key)
                    if r:
                        rows.append(
                            {
                                "Strategy": label,
                                "Route": " → ".join(r["path_names"]),
                                "Distance (m)": r["total_distance_m"],
                                "Time (min)": r["total_time_min"],
                                "Expanded": r["nodes_expanded"],
                            }
                        )
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                bench = data["algorithm_benchmark"]
                st.info(
                    f"Algorithm Parity Check — Dijkstra expanded **{bench['dijkstra_nodes_expanded']}** nodes, "
                    f"A* expanded **{bench['astar_nodes_expanded']}** nodes | "
                    f"Cost Match: **{bench['baseline_cost_match']}**"
                )

# ===========================================================================
# TAB 2: MULTI-STOP OPTIMIZER
# ===========================================================================
with tab_multi:
    ms_ctrl, ms_map = st.columns([1, 2], gap="large")
    with ms_ctrl:
        st.subheader("Multi-Destination Route")
        ms_start = st.selectbox(
            "Start location",
            node_ids,
            index=node_ids.index("hostel_kp") if "hostel_kp" in node_ids else 0,
            format_func=lambda nid: node_name_by_id[nid],
            key="ms_start",
        )
        default_stops = [s for s in ["library", "foodcourt", "c6"] if s in node_ids]
        ms_stops = st.multiselect(
            "Intermediate stops to visit",
            options=[n for n in node_ids if n != ms_start],
            default=default_stops,
            format_func=lambda nid: node_name_by_id[nid],
        )
        ms_end_choice = st.selectbox(
            "Final destination (optional)",
            options=["<none>"] + node_ids,
            index=(node_ids.index("gate") + 1) if "gate" in node_ids else 0,
            format_func=lambda nid: "End at last stop" if nid == "<none>" else node_name_by_id[nid],
        )
        ms_use_ml = st.checkbox("Use ML travel times", value=True, key="ms_ml")
        ms_run = st.button("Optimize Stop Order", type="primary", use_container_width=True)

    if ms_run:
        if not ms_stops:
            st.warning("Select at least one intermediate stop.")
        else:
            ok, data = api_request(
                "POST",
                "/route/multi-stop",
                base_url=api_url,
                json_body={
                    "start": ms_start,
                    "stops": ms_stops,
                    "end": None if ms_end_choice == "<none>" else ms_end_choice,
                    "use_ml": ms_use_ml,
                },
            )
            st.session_state["last_multi"] = (ok, data)

    with ms_map:
        ms_coords = None
        ms_highlights = [ms_start] + ms_stops
        if "last_multi" in st.session_state and st.session_state["last_multi"][0]:
            ms_coords = st.session_state["last_multi"][1]["coordinates"]
        m_obj = build_campus_map(nodes, edges, route_coords=ms_coords, highlight_stops=ms_highlights)
        st_folium(m_obj, width=None, height=440, returned_objects=[])

        if "last_multi" in st.session_state:
            ok, data = st.session_state["last_multi"]
            if not ok:
                st.error(data)
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Distance", f"{data['total_distance_m']:.0f} m")
                c2.metric("Total Est. Time", f"{data['total_time_min']:.1f} min")
                c3.metric("Solver", data["strategy"])
                st.markdown("**Optimal Stop Order:** " + " → ".join(data["ordered_stop_names"]))
                st.markdown("**Full Walkable Path:** " + " → ".join(data["full_path_names"]))

# ===========================================================================
# TAB 3: FEEDBACK, CLOSURES & WALK OBSERVATIONS
# ===========================================================================
with tab_feedback:
    f1, f2, f3 = st.columns(3, gap="large")

    with f1:
        st.subheader("Report Congestion")
        c_edge_lbl = st.selectbox("Walkway", list(edge_labels.keys()), key="cong_edge")
        c_level = st.slider("Crowd multiplier", 1.0, 3.0, 1.5, 0.1)
        c_note = st.text_input("Optional note", placeholder="e.g., Lunch rush near Food Court")
        if st.button("Submit Crowd Report", use_container_width=True):
            u, v = edge_labels[c_edge_lbl]
            ok, res = api_request(
                "POST",
                "/congestion/report",
                base_url=api_url,
                json_body={"from_node": u, "to_node": v, "reported_level": c_level, "note": c_note},
            )
            if ok:
                st.success(f"Updated congestion to **{res['updated_congestion_level']:.2f}** (rolling avg).")
            else:
                st.error(res)

    with f2:
        st.subheader("Close / Reopen Path")
        t_edge_lbl = st.selectbox("Walkway", list(edge_labels.keys()), key="toggle_edge")
        t_status = st.radio("Set status", ["Open", "Closed"], horizontal=True)
        if st.button("Save Path Status", use_container_width=True):
            u, v = edge_labels[t_edge_lbl]
            ok, res = api_request(
                "PATCH",
                "/edges/status",
                base_url=api_url,
                json_body={"from_node": u, "to_node": v, "is_open": (t_status == "Open")},
            )
            if ok:
                st.success(f"Saved: **{t_status}** — reload to view on map.")
            else:
                st.error(res)

    with f3:
        st.subheader("Log Real Walk Time")
        o_edge_lbl = st.selectbox("Walkway walked", list(edge_labels.keys()), key="obs_edge")
        o_time_s = st.number_input("Actual time (seconds)", min_value=10.0, max_value=3600.0, value=180.0, step=5.0)
        o_weather = st.selectbox("Weather during walk", ["clear", "hot", "rain"], key="obs_weather")
        if st.button("Log Observation", use_container_width=True):
            u, v = edge_labels[o_edge_lbl]
            ok, res = api_request(
                "POST",
                "/observations",
                base_url=api_url,
                json_body={"from_node": u, "to_node": v, "actual_time_s": o_time_s, "weather": o_weather},
            )
            if ok:
                st.success(
                    f"Logged! Baseline pred: **{res['baseline_pred_s']:.1f} s** "
                    f"(err {res['baseline_error_s']:+.1f} s)"
                )
            else:
                st.error(res)

# ===========================================================================
# TAB 4: ADMIN & ML METRICS
# ===========================================================================
with tab_admin:
    st.subheader("ML Model Performance")
    ok_m, m_data = api_request("GET", "/ml/metrics", base_url=api_url)
    if ok_m:
        st.caption(
            f"Active model: **{m_data['model_name']}** | Total rows: **{m_data['row_count']}** "
            f"| Sources: `{m_data['source_counts']}` | Max speed bound: **{m_data['max_implied_speed_mps']} m/s**"
        )
        metrics_df = pd.DataFrame(m_data["metrics"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    else:
        st.info(m_data)

    st.markdown("---")
    admin_key = st.text_input("Admin API Key (optional, required if ADMIN_API_KEY env var is set)", type="password")

    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.subheader("Add New Building / Node")
        new_id = st.text_input("Node ID (lowercase + underscores)", placeholder="e.g., hostel_qc4")
        new_name = st.text_input("Display Name", placeholder="e.g., Queen's Castle 4")
        new_cat = st.selectbox("Category", list(CATEGORY_COLORS.keys()))
        new_lat = st.number_input("Latitude", value=20.3535, format="%.6f")
        new_lon = st.number_input("Longitude", value=85.8180, format="%.6f")
        if st.button("Add Node", use_container_width=True):
            ok, res = api_request(
                "POST",
                "/admin/nodes",
                base_url=api_url,
                admin_key=admin_key or None,
                json_body={
                    "id": new_id.strip(),
                    "name": new_name.strip(),
                    "category": new_cat,
                    "lat": new_lat,
                    "lon": new_lon,
                },
            )
            st.success("Node added! Refresh page to see it.") if ok else st.error(res)

    with a2:
        st.subheader("Retrain ML Model")
        field_only = st.checkbox("Train strictly on real 'field' observations (needs ≥30)")
        if st.button("Retrain Model Now", use_container_width=True):
            ok, res = api_request(
                "POST",
                "/ml/retrain",
                base_url=api_url,
                admin_key=admin_key or None,
                json_body={"field_only": field_only},
            )
            if ok:
                st.success(f"Retrained `{res['model_name']}` at {res['trained_at']}!")
            else:
                st.error(res)