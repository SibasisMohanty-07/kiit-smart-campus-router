from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.algorithms.graph_loader import CampusGraph, DEFAULT_GRAPH_PATH

DB_PATH = Path(__file__).resolve().parent / "campus.db"
DEFAULT_SPEED_MPS = 1.35

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS nodes (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT NOT NULL,
    lat         REAL NOT NULL CHECK (lat BETWEEN -90.0 AND 90.0),
    lon         REAL NOT NULL CHECK (lon BETWEEN -180.0 AND 180.0),
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    from_node        TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    to_node          TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    distance_m       REAL NOT NULL CHECK (distance_m > 0),
    path_type        TEXT NOT NULL CHECK (path_type IN ('outdoor', 'covered', 'indoor')),
    is_accessible    INTEGER NOT NULL CHECK (is_accessible IN (0, 1)),
    is_open          INTEGER NOT NULL CHECK (is_open IN (0, 1)),
    congestion_level REAL NOT NULL CHECK (congestion_level >= 1.0 AND congestion_level <= 3.0),
    bidirectional    INTEGER NOT NULL CHECK (bidirectional IN (0, 1)),
    updated_at       TEXT NOT NULL,
    CHECK (from_node != to_node),
    UNIQUE (from_node, to_node)
);

CREATE TABLE IF NOT EXISTS congestion_reports (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    edge_id        INTEGER NOT NULL REFERENCES edges(id) ON DELETE CASCADE,
    reported_level REAL NOT NULL CHECK (reported_level >= 1.0 AND reported_level <= 3.0),
    note           TEXT DEFAULT '',
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS walk_observations (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    from_node        TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    to_node          TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    distance_m       REAL NOT NULL CHECK (distance_m > 0),
    path_type        TEXT NOT NULL CHECK (path_type IN ('outdoor', 'covered', 'indoor')),
    is_accessible    INTEGER NOT NULL CHECK (is_accessible IN (0, 1)),
    hour_of_day      INTEGER NOT NULL CHECK (hour_of_day BETWEEN 0 AND 23),
    is_weekend       INTEGER NOT NULL CHECK (is_weekend IN (0, 1)),
    weather          TEXT NOT NULL CHECK (weather IN ('clear', 'hot', 'rain')),
    congestion_level REAL NOT NULL CHECK (congestion_level >= 1.0 AND congestion_level <= 3.0),
    baseline_pred_s  REAL NOT NULL CHECK (baseline_pred_s > 0),
    actual_time_s    REAL NOT NULL CHECK (actual_time_s > 0),
    source           TEXT NOT NULL CHECK (source IN ('synthetic', 'field')),
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_node);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_node);
CREATE INDEX IF NOT EXISTS idx_reports_edge ON congestion_reports(edge_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_obs_source ON walk_observations(source);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with FK checks, commit on success, always close."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def seed_from_json(
    json_path: Path = DEFAULT_GRAPH_PATH,
    db_path: Path = DB_PATH,
    overwrite: bool = False,
) -> tuple[int, int]:
    """Seed nodes and edges from campus_graph.json without breaking FK rows."""
    init_db(db_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    now = _utc_now()
    nodes = data["nodes"]
    edges = data["edges"]

    with db_session(db_path) as conn:
        for n in nodes:
            if overwrite:
                conn.execute(
                    """
                    INSERT INTO nodes (id, name, category, lat, lon, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name = excluded.name,
                        category = excluded.category,
                        lat = excluded.lat,
                        lon = excluded.lon,
                        updated_at = excluded.updated_at
                    """,
                    (n["id"], n["name"], n["category"], float(n["lat"]), float(n["lon"]), now),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO nodes (id, name, category, lat, lon, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO NOTHING
                    """,
                    (n["id"], n["name"], n["category"], float(n["lat"]), float(n["lon"]), now),
                )

        for e in edges:
            params = (
                e["from"],
                e["to"],
                float(e["distance_m"]),
                e["path_type"],
                int(bool(e["is_accessible"])),
                int(bool(e["is_open"])),
                float(e["congestion_level"]),
                int(bool(e["bidirectional"])),
                now,
            )
            if overwrite:
                conn.execute(
                    """
                    INSERT INTO edges (
                        from_node, to_node, distance_m, path_type,
                        is_accessible, is_open, congestion_level, bidirectional, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(from_node, to_node) DO UPDATE SET
                        distance_m = excluded.distance_m,
                        path_type = excluded.path_type,
                        is_accessible = excluded.is_accessible,
                        is_open = excluded.is_open,
                        congestion_level = excluded.congestion_level,
                        bidirectional = excluded.bidirectional,
                        updated_at = excluded.updated_at
                    """,
                    params,
                )
            else:
                conn.execute(
                    """
                    INSERT INTO edges (
                        from_node, to_node, distance_m, path_type,
                        is_accessible, is_open, congestion_level, bidirectional, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(from_node, to_node) DO NOTHING
                    """,
                    params,
                )

        node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edge_count = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    return int(node_count), int(edge_count)


def load_graph_from_db(
    db_path: Path = DB_PATH,
    walking_speed_mps: float = DEFAULT_SPEED_MPS,
) -> CampusGraph:
    """Load the live SQLite graph directly into the CampusGraph structure used by routing.py."""
    with db_session(db_path) as conn:
        node_rows = conn.execute("SELECT id, name, category, lat, lon FROM nodes ORDER BY id").fetchall()
        edge_rows = conn.execute(
            """
            SELECT from_node, to_node, distance_m, path_type,
                   is_accessible, is_open, congestion_level, bidirectional
            FROM edges
            """
        ).fetchall()

    nodes: dict[str, dict[str, Any]] = {
        r["id"]: {
            "id": r["id"],
            "name": r["name"],
            "category": r["category"],
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
        }
        for r in node_rows
    }
    adj: dict[str, list[dict[str, Any]]] = {nid: [] for nid in nodes}

    for r in edge_rows:
        common = {
            "distance_m": float(r["distance_m"]),
            "path_type": r["path_type"],
            "is_accessible": bool(r["is_accessible"]),
            "is_open": bool(r["is_open"]),
            "congestion_level": float(r["congestion_level"]),
            "bidirectional": bool(r["bidirectional"]),
        }
        adj[r["from_node"]].append({"to": r["to_node"], **common})
        if common["bidirectional"]:
            adj[r["to_node"]].append({"to": r["from_node"], **common})

    return CampusGraph(
        nodes=nodes,
        adj=adj,
        walking_speed_mps=walking_speed_mps,
        metadata={"source": "sqlite", "db_path": str(db_path)},
    )


def find_edge_row(conn: sqlite3.Connection, from_node: str, to_node: str) -> sqlite3.Row | None:
    """Match an edge in exact direction or reversed if bidirectional."""
    row = conn.execute(
        "SELECT * FROM edges WHERE from_node = ? AND to_node = ?",
        (from_node, to_node),
    ).fetchone()
    if row is not None:
        return row
    return conn.execute(
        "SELECT * FROM edges WHERE from_node = ? AND to_node = ? AND bidirectional = 1",
        (to_node, from_node),
    ).fetchone()


def set_edge_open_status(
    from_node: str,
    to_node: str,
    is_open: bool,
    db_path: Path = DB_PATH,
) -> bool:
    with db_session(db_path) as conn:
        row = find_edge_row(conn, from_node, to_node)
        if row is None:
            return False
        conn.execute(
            "UPDATE edges SET is_open = ?, updated_at = ? WHERE id = ?",
            (int(bool(is_open)), _utc_now(), row["id"]),
        )
        return True


def report_congestion(
    from_node: str,
    to_node: str,
    reported_level: float,
    note: str = "",
    db_path: Path = DB_PATH,
) -> dict[str, Any] | None:
    """Log a user congestion report and update edge congestion to the average of its last 5 reports."""
    if not (1.0 <= reported_level <= 3.0):
        raise ValueError(f"reported_level must be within [1.0, 3.0], got {reported_level}")

    now = _utc_now()
    with db_session(db_path) as conn:
        row = find_edge_row(conn, from_node, to_node)
        if row is None:
            return None

        conn.execute(
            "INSERT INTO congestion_reports (edge_id, reported_level, note, created_at) VALUES (?, ?, ?, ?)",
            (row["id"], float(reported_level), note.strip(), now),
        )
        avg_val = conn.execute(
            """
            SELECT AVG(reported_level) FROM (
                SELECT reported_level
                FROM congestion_reports
                WHERE edge_id = ?
                ORDER BY id DESC
                LIMIT 5
            )
            """,
            (row["id"],),
        ).fetchone()[0]
        new_level = round(float(avg_val), 2)
        conn.execute(
            "UPDATE edges SET congestion_level = ?, updated_at = ? WHERE id = ?",
            (new_level, now, row["id"]),
        )

    return {
        "from_node": row["from_node"],
        "to_node": row["to_node"],
        "updated_congestion_level": new_level,
    }


def log_walk_observation(
    *,
    from_node: str,
    to_node: str,
    distance_m: float,
    path_type: str,
    is_accessible: bool,
    hour_of_day: int,
    is_weekend: bool,
    weather: str,
    congestion_level: float,
    baseline_pred_s: float,
    actual_time_s: float,
    source: str = "field",
    db_path: Path = DB_PATH,
) -> int:
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO walk_observations (
                from_node, to_node, distance_m, path_type, is_accessible,
                hour_of_day, is_weekend, weather, congestion_level,
                baseline_pred_s, actual_time_s, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                from_node,
                to_node,
                float(distance_m),
                path_type,
                int(bool(is_accessible)),
                int(hour_of_day),
                int(bool(is_weekend)),
                weather,
                float(congestion_level),
                float(baseline_pred_s),
                float(actual_time_s),
                source,
                _utc_now(),
            ),
        )
        return int(cur.lastrowid)


def fetch_observations(
    db_path: Path = DB_PATH,
    source: str | None = None,
) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        if source is not None:
            rows = conn.execute(
                "SELECT * FROM walk_observations WHERE source = ? ORDER BY id",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM walk_observations ORDER BY id").fetchall()
    return [dict(r) for r in rows]