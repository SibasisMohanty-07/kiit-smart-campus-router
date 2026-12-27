from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.main import app, get_db_path
from backend.db.database import seed_from_json


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "test_campus.db"
        seed_from_json(db_path=tmp_db, overwrite=True)

        app.dependency_overrides[get_db_path] = lambda: tmp_db
        os.environ["CAMPUS_DB_PATH"] = str(tmp_db)
        try:
            with TestClient(app) as client:
                # 1. Health & graph listing
                h = client.get("/health")
                assert h.status_code == 200, h.text
                h_data = h.json()
                assert h_data["nodes"] == 12 and h_data["edges"] == 22, h_data
                print(f"[OK] /health -> {h_data}")

                nodes = client.get("/nodes").json()
                edges = client.get("/edges").json()
                assert len(nodes) == 12 and len(edges) == 22

                # 2. Single-route A* vs Dijkstra parity
                r_astar = client.post(
                    "/route",
                    json={"start": "hostel_q", "goal": "library", "algorithm": "astar", "mode": "time"},
                )
                r_dijk = client.post(
                    "/route",
                    json={"start": "hostel_q", "goal": "library", "algorithm": "dijkstra", "mode": "time"},
                )
                assert r_astar.status_code == 200 and r_dijk.status_code == 200
                assert math.isclose(r_astar.json()["total_cost"], r_dijk.json()["total_cost"], abs_tol=0.02)
                print(f"[OK] /route (QC3 -> Library): {r_astar.json()['path']} | {r_astar.json()['total_time_s']} s")

                # 3. Accessible + temporary closure + ML routing
                r_ml = client.post(
                    "/route",
                    json={
                        "start": "hostel_q",
                        "goal": "library",
                        "accessible_only": True,
                        "closed_edges": [{"from_node": "foodcourt", "to_node": "library"}],
                        "use_ml": True,
                        "hour_of_day": 13,
                        "is_weekend": False,
                        "weather": "rain",
                    },
                )
                assert r_ml.status_code == 200, r_ml.text
                ml_data = r_ml.json()
                path = ml_data["path"]
                edge_pairs = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
                assert path[0] == "hostel_q" and path[-1] == "library", path
                assert ("hostel_q", "library") not in edge_pairs, path
                assert ("foodcourt", "library") not in edge_pairs, path
                assert all(seg["is_accessible"] for seg in ml_data["segments"]), ml_data["segments"]
                if ml_data["ml_used"]:
                    assert all(seg["ml_time_s"] is not None for seg in ml_data["segments"])
                print(f"[OK] /route (ML, rain, accessible, closure): ml_used={ml_data['ml_used']} | {path}")
                
                # 4. Route comparison endpoint
                cmp_res = client.post(
                    "/route/compare",
                    json={"start": "c2", "goal": "c3", "path_preference": "prefer_covered_indoor", "weather": "hot"},
                )
                assert cmp_res.status_code == 200, cmp_res.text
                assert cmp_res.json()["algorithm_benchmark"]["baseline_cost_match"] is True
                print(f"[OK] /route/compare -> benchmark={cmp_res.json()['algorithm_benchmark']}")

                # 5. Multi-stop optimizer
                multi = client.post(
                    "/route/multi-stop",
                    json={
                        "start": "hostel_kp",
                        "stops": ["library", "foodcourt", "c6"],
                        "end": "gate",
                        "use_ml": True,
                    },
                )
                assert multi.status_code == 200, multi.text
                print(f"[OK] /route/multi-stop -> {multi.json()['ordered_stop_names']}")

                # 6. Congestion report + persistent edge closure/reopen
                rep = client.post(
                    "/congestion/report",
                    json={"from_node": "foodcourt", "to_node": "c2", "reported_level": 2.6, "note": "Lunch rush"},
                )
                assert rep.status_code == 200 and math.isclose(rep.json()["updated_congestion_level"], 2.6, abs_tol=0.01)

                closed = client.patch(
                    "/edges/status",
                    json={"from_node": "library", "to_node": "hostel_q", "is_open": False},
                )
                assert closed.status_code == 200 and closed.json()["is_open"] is False
                reopened = client.patch(
                    "/edges/status",
                    json={"from_node": "library", "to_node": "hostel_q", "is_open": True},
                )
                assert reopened.status_code == 200 and reopened.json()["is_open"] is True
                print("[OK] /congestion/report & /edges/status")

                # 7. Walking-time observation & summary
                obs = client.post(
                    "/observations",
                    json={
                        "from_node": "hostel_q",
                        "to_node": "library",
                        "actual_time_s": 245.0,
                        "hour_of_day": 9,
                        "is_weekend": False,
                        "weather": "clear",
                    },
                )
                assert obs.status_code == 200, obs.text
                summ = client.get("/observations/summary")
                assert summ.status_code == 200 and summ.json()["counts_by_source"]["field"] == 1
                print(f"[OK] /observations & /observations/summary -> {obs.json()}")

                # 8. ML metrics (200 if model file trained in Step 4, 404 otherwise)
                metrics_res = client.get("/ml/metrics")
                assert metrics_res.status_code in (200, 404), metrics_res.text
                print(f"[OK] /ml/metrics status={metrics_res.status_code}")

                # 9. Admin CRUD + Haversine admissibility rejection
                assert client.post(
                    "/admin/nodes",
                    json={"id": "test_a", "name": "Test A", "category": "landmark", "lat": 20.3500, "lon": 85.8100},
                ).status_code == 201
                assert client.post(
                    "/admin/nodes",
                    json={"id": "test_b", "name": "Test B", "category": "landmark", "lat": 20.3550, "lon": 85.8100},
                ).status_code == 201
                assert client.post(
                    "/admin/nodes",
                    json={"id": "test_a", "name": "Dup", "category": "landmark", "lat": 20.3500, "lon": 85.8100},
                ).status_code == 409
                assert client.put("/admin/nodes/test_a", json={"name": "Test A Updated"}).status_code == 200

                # Straight-line distance is ~556 m -> 100 m must be rejected!
                bad_edge = client.post(
                    "/admin/edges",
                    json={"from_node": "test_a", "to_node": "test_b", "distance_m": 100, "path_type": "outdoor"},
                )
                assert bad_edge.status_code == 400, bad_edge.text
                ok_edge = client.post(
                    "/admin/edges",
                    json={"from_node": "test_a", "to_node": "test_b", "distance_m": 700, "path_type": "covered"},
                )
                assert ok_edge.status_code == 201, ok_edge.text
                assert client.put(
                    "/admin/edges/test_a/test_b", json={"distance_m": 720, "congestion_level": 1.3}
                ).status_code == 200
                assert client.delete("/admin/edges/test_a/test_b").status_code == 200
                assert client.delete("/admin/nodes/test_a").status_code == 200
                assert client.delete("/admin/nodes/test_b").status_code == 200
                print("[OK] /admin CRUD & admissibility checks")

                # 10. Optional ADMIN_API_KEY guard
                os.environ["ADMIN_API_KEY"] = "secret-test-key"
                try:
                    assert client.delete("/admin/nodes/nonexistent").status_code == 403
                    assert client.delete(
                        "/admin/nodes/nonexistent",
                        headers={"X-Admin-Key": "secret-test-key"},
                    ).status_code == 404
                    print("[OK] ADMIN_API_KEY header guard")
                finally:
                    os.environ.pop("ADMIN_API_KEY", None)

        finally:
            app.dependency_overrides.clear()
            os.environ.pop("CAMPUS_DB_PATH", None)

    print("\nALL FASTAPI TESTS PASSED!")


if __name__ == "__main__":
    main()