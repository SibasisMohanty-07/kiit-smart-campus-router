from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.db.database import (
    DB_PATH,
    DEFAULT_SPEED_MPS,
    db_session,
    fetch_observations,
    log_walk_observation,
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "walking_time_model.joblib"
NUMERIC_FEATURES = [
    "distance_m",
    "congestion_level",
    "sin_hour",
    "cos_hour",
    "is_weekend",
    "is_peak_hour",
    "is_accessible",
]
CATEGORICAL_FEATURES = ["path_type", "weather"]
BUSY_NODES = {"foodcourt", "c2", "gate", "c6"}
PEAK_HOURS = {8, 9, 10, 12, 13, 17, 18}


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free temporal features shared by training and inference."""
    out = pd.DataFrame(index=df.index)
    out["distance_m"] = df["distance_m"].astype(float)
    out["congestion_level"] = df["congestion_level"].astype(float)
    hours = df["hour_of_day"].astype(float)
    out["sin_hour"] = np.sin(2 * np.pi * hours / 24.0)
    out["cos_hour"] = np.cos(2 * np.pi * hours / 24.0)
    out["is_weekend"] = df["is_weekend"].astype(int)
    out["is_peak_hour"] = (
        df["hour_of_day"].astype(int).isin(PEAK_HOURS) & (out["is_weekend"] == 0)
    ).astype(int)
    out["is_accessible"] = df["is_accessible"].astype(int)
    out["path_type"] = df["path_type"].astype(str)
    out["weather"] = df["weather"].astype(str)
    return out


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_s": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse_s": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def seed_synthetic_observations(
    n_samples: int = 600,
    seed: int = 42,
    db_path: Path = DB_PATH,
    reseed: bool = False,
) -> int:
    """
    Generate clearly tagged synthetic walking-time observations based on campus edges.
    Only touches rows where source='synthetic'; real 'field' rows are never deleted.
    """
    with db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT COUNT(*) FROM walk_observations WHERE source = 'synthetic'"
        ).fetchone()[0]
        if existing > 0 and not reseed:
            return 0
        if reseed and existing > 0:
            conn.execute("DELETE FROM walk_observations WHERE source = 'synthetic'")

        edges = [
            dict(r)
            for r in conn.execute(
                "SELECT from_node, to_node, distance_m, path_type, is_accessible FROM edges"
            ).fetchall()
        ]

    if not edges:
        raise RuntimeError("No edges found in SQLite. Run `python -m backend.db.seed_db` first.")

    rng = np.random.default_rng(seed)
    weather_speed_factors = {
        ("rain", "outdoor"): 0.78,
        ("rain", "covered"): 0.94,
        ("rain", "indoor"): 1.00,
        ("hot", "outdoor"): 0.88,
        ("hot", "covered"): 0.97,
        ("hot", "indoor"): 1.02,
        ("clear", "outdoor"): 1.00,
        ("clear", "covered"): 1.00,
        ("clear", "indoor"): 1.00,
    }

    for _ in range(n_samples):
        edge = edges[int(rng.integers(0, len(edges)))]
        dist = float(edge["distance_m"])
        path_type = edge["path_type"]
        accessible = bool(edge["is_accessible"])
        hour = int(rng.integers(7, 23))
        is_weekend = bool(rng.random() < 0.25)
        weather = str(rng.choice(["clear", "hot", "rain"], p=[0.55, 0.28, 0.17]))

        # Realistic crowd pattern (busier around class changes and Food Court / Main Gate)
        base_cong = 1.08
        if (not is_weekend) and (hour in PEAK_HOURS):
            base_cong += 0.42
        if edge["from_node"] in BUSY_NODES or edge["to_node"] in BUSY_NODES:
            base_cong += 0.22
        if weather == "rain" and path_type == "covered":
            base_cong += 0.18
        congestion = float(np.clip(base_cong + rng.normal(0.0, 0.18), 1.0, 2.7))
        congestion = round(congestion, 2)

        weather_factor = weather_speed_factors[(weather, path_type)]
        stairs_factor = 1.0 if accessible else 0.90
        fatigue_factor = 0.96 if dist > 700 else 1.0
        noise = float(np.clip(rng.normal(1.0, 0.055), 0.82, 1.25))

        baseline_pred_s = (dist / DEFAULT_SPEED_MPS) * congestion
        eff_speed = DEFAULT_SPEED_MPS * weather_factor * stairs_factor * fatigue_factor
        actual_time_s = max(dist / 2.2, (dist / eff_speed) * (congestion ** 1.08) * noise)

        log_walk_observation(
            from_node=edge["from_node"],
            to_node=edge["to_node"],
            distance_m=dist,
            path_type=path_type,
            is_accessible=accessible,
            hour_of_day=hour,
            is_weekend=is_weekend,
            weather=weather,
            congestion_level=congestion,
            baseline_pred_s=round(baseline_pred_s, 2),
            actual_time_s=round(actual_time_s, 2),
            source="synthetic",
            db_path=db_path,
        )

    return n_samples


def train_and_compare_models(
    db_path: Path = DB_PATH,
    source_filter: str | None = None,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    rows = fetch_observations(db_path=db_path, source=source_filter)
    if len(rows) < 30:
        raise ValueError(
            f"Need at least 30 observations to train safely (found {len(rows)} for source={source_filter!r})."
        )

    df = pd.DataFrame(rows)
    X = prepare_features(df)
    y = df["actual_time_s"].to_numpy(dtype=float)
    baseline = df["baseline_pred_s"].to_numpy(dtype=float)
    idx = np.arange(len(df))

    X_train, X_test, y_train, y_test, _idx_tr, idx_te = train_test_split(
        X, y, idx, test_size=0.2, random_state=42
    )
    baseline_test = baseline[idx_te]

    candidates = {
        "ridge_regression": Pipeline(
            [
                ("prep", _build_preprocessor()),
                ("reg", Ridge(alpha=1.0)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", _build_preprocessor()),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=12,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    metrics: dict[str, dict[str, float]] = {
        "physics_baseline": _eval_metrics(y_test, baseline_test)
    }
    fitted: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics[name] = _eval_metrics(y_test, preds)
        fitted[name] = pipe

    best_name = min(
        candidates.keys(),
        key=lambda n: (metrics[n]["mae_s"], metrics[n]["rmse_s"]),
    )

    implied_speeds = df["distance_m"].to_numpy(dtype=float) / y
    max_implied_speed_mps = round(max(1.8, float(np.percentile(implied_speeds, 99))), 2)
    source_counts = {str(k): int(v) for k, v in df["source"].value_counts().items()}

    bundle = {
        "model_name": best_name,
        "pipeline": fitted[best_name],
        "metrics": metrics,
        "max_implied_speed_mps": max_implied_speed_mps,
        "row_count": int(len(df)),
        "test_row_count": int(len(y_test)),
        "source_counts": source_counts,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    return joblib.load(model_path)


def predict_travel_time_s(
    model_bundle: dict[str, Any],
    *,
    distance_m: float,
    path_type: str,
    is_accessible: bool,
    hour_of_day: int,
    is_weekend: bool,
    weather: str,
    congestion_level: float,
) -> float:
    raw = pd.DataFrame(
        [
            {
                "distance_m": distance_m,
                "congestion_level": congestion_level,
                "hour_of_day": hour_of_day,
                "is_weekend": int(bool(is_weekend)),
                "is_accessible": int(bool(is_accessible)),
                "path_type": path_type,
                "weather": weather,
            }
        ]
    )
    feats = prepare_features(raw)
    pred_s = float(model_bundle["pipeline"].predict(feats)[0])
    lower_bound_s = distance_m / float(model_bundle["max_implied_speed_mps"])
    return round(max(lower_bound_s, pred_s), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic walks and train walking-time ML models")
    parser.add_argument("--reseed-synthetic", action="store_true", help="Regenerate synthetic starter walks")
    parser.add_argument("--field-only", action="store_true", help="Train strictly on real 'field' observations")
    parser.add_argument("--samples", type=int, default=600, help="Number of synthetic rows to generate")
    args = parser.parse_args()

    if not args.field_only:
        added = seed_synthetic_observations(n_samples=args.samples, reseed=args.reseed_synthetic)
        if added > 0:
            print(f"Inserted {added} synthetic starter observations (source='synthetic').")
        else:
            print("Synthetic observations already present (skipping duplicate seed).")

    source_filter = "field" if args.field_only else None
    bundle = train_and_compare_models(source_filter=source_filter)

    print(f"\nData sources: {bundle['source_counts']} | Test rows: {bundle['test_row_count']}")
    if "synthetic" in bundle["source_counts"]:
        print("NOTE: Metrics below include synthetic data to validate the ML pipeline, not real-world campus accuracy.")

    print("\n=== Test-Set Comparison (lower MAE/RMSE, higher R2 is better) ===")
    print(f"{'Model':<20} {'MAE (s)':>10} {'RMSE (s)':>10} {'R2':>10}")
    for name, m in bundle["metrics"].items():
        marker = "  <-- saved" if name == bundle["model_name"] else ""
        print(f"{name:<20} {m['mae_s']:>10.2f} {m['rmse_s']:>10.2f} {m['r2']:>10.4f}{marker}")

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Heuristic upper-bound speed (for A* admissibility): {bundle['max_implied_speed_mps']} m/s")

    # Quick sanity-check prediction (e.g., QC3 -> Library, 255 m, rainy 1 PM weekday, crowded)
    demo_dist, demo_cong = 255.0, 1.8
    baseline_s = (demo_dist / DEFAULT_SPEED_MPS) * demo_cong
    ml_s = predict_travel_time_s(
        bundle,
        distance_m=demo_dist,
        path_type="outdoor",
        is_accessible=False,
        hour_of_day=13,
        is_weekend=False,
        weather="rain",
        congestion_level=demo_cong,
    )
    print(
        f"\nSample check (255 m outdoor stairs, rain, weekday 1 PM, cong=1.8): "
        f"Physics baseline = {baseline_s:.1f} s | ML prediction = {ml_s:.1f} s"
    )


if __name__ == "__main__":
    main()