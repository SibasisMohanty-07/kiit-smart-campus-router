from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PathType = Literal["outdoor", "covered", "indoor"]
WeatherType = Literal["clear", "hot", "rain"]
RouteMode = Literal["time", "distance"]
PathPreference = Literal["any", "prefer_covered_indoor", "covered_or_indoor_only"]
AlgorithmName = Literal["dijkstra", "astar"]


class EdgeRef(BaseModel):
    from_node: str = Field(min_length=1)
    to_node: str = Field(min_length=1)


class CongestionOverride(EdgeRef):
    congestion_level: float = Field(ge=1.0, le=3.0)


class NodeOut(BaseModel):
    id: str
    name: str
    category: str
    lat: float
    lon: float


class EdgeOut(BaseModel):
    id: int
    from_node: str
    to_node: str
    distance_m: float
    path_type: PathType
    is_accessible: bool
    is_open: bool
    congestion_level: float
    bidirectional: bool
    updated_at: str


class RouteRequest(BaseModel):
    start: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    algorithm: AlgorithmName = "astar"
    mode: RouteMode = "time"
    accessible_only: bool = False
    path_preference: PathPreference = "any"
    outdoor_penalty: float = Field(default=1.35, ge=1.0, le=5.0)
    walking_speed_mps: float | None = Field(default=None, gt=0.2, le=5.0)
    closed_edges: list[EdgeRef] = Field(default_factory=list)
    congestion_overrides: list[CongestionOverride] = Field(default_factory=list)
    use_ml: bool = False
    hour_of_day: int | None = Field(default=None, ge=0, le=23)
    is_weekend: bool | None = None
    weather: WeatherType = "clear"


class SegmentOut(BaseModel):
    from_node: str
    from_name: str
    to_node: str
    to_name: str
    distance_m: float
    time_s: float
    baseline_time_s: float
    ml_time_s: float | None = None
    cost: float
    path_type: PathType
    congestion_level: float
    is_accessible: bool


class RouteResponse(BaseModel):
    algorithm: AlgorithmName
    mode: RouteMode
    ml_used: bool
    ml_note: str | None = None
    path: list[str]
    path_names: list[str]
    coordinates: list[list[float]]
    total_cost: float
    total_distance_m: float
    total_time_s: float
    total_time_min: float
    nodes_expanded: int
    segments: list[SegmentOut]


class CompareRoutesRequest(BaseModel):
    start: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    accessible_only: bool = False
    path_preference: PathPreference = "any"
    outdoor_penalty: float = Field(default=1.35, ge=1.0, le=5.0)
    walking_speed_mps: float | None = Field(default=None, gt=0.2, le=5.0)
    closed_edges: list[EdgeRef] = Field(default_factory=list)
    congestion_overrides: list[CongestionOverride] = Field(default_factory=list)
    hour_of_day: int | None = Field(default=None, ge=0, le=23)
    is_weekend: bool | None = None
    weather: WeatherType = "clear"


class MultiStopRequest(BaseModel):
    start: str = Field(min_length=1)
    stops: list[str] = Field(min_length=1, max_length=12)
    end: str | None = None
    algorithm: AlgorithmName = "astar"
    mode: RouteMode = "time"
    accessible_only: bool = False
    path_preference: PathPreference = "any"
    outdoor_penalty: float = Field(default=1.35, ge=1.0, le=5.0)
    walking_speed_mps: float | None = Field(default=None, gt=0.2, le=5.0)
    closed_edges: list[EdgeRef] = Field(default_factory=list)
    congestion_overrides: list[CongestionOverride] = Field(default_factory=list)
    use_ml: bool = False
    hour_of_day: int | None = Field(default=None, ge=0, le=23)
    is_weekend: bool | None = None
    weather: WeatherType = "clear"


class MultiStopResponse(BaseModel):
    strategy: str
    ml_used: bool
    ml_note: str | None = None
    ordered_stops: list[str]
    ordered_stop_names: list[str]
    full_path: list[str]
    full_path_names: list[str]
    coordinates: list[list[float]]
    total_cost: float
    total_distance_m: float
    total_time_s: float
    total_time_min: float
    legs: list[RouteResponse]


class CongestionReportRequest(BaseModel):
    from_node: str = Field(min_length=1)
    to_node: str = Field(min_length=1)
    reported_level: float = Field(ge=1.0, le=3.0)
    note: str = Field(default="", max_length=200)


class EdgeStatusRequest(BaseModel):
    from_node: str = Field(min_length=1)
    to_node: str = Field(min_length=1)
    is_open: bool


class ObservationRequest(BaseModel):
    from_node: str = Field(min_length=1)
    to_node: str = Field(min_length=1)
    actual_time_s: float = Field(gt=5.0, le=3600.0)
    hour_of_day: int | None = Field(default=None, ge=0, le=23)
    is_weekend: bool | None = None
    weather: WeatherType = "clear"
    congestion_level: float | None = Field(default=None, ge=1.0, le=3.0)


class RetrainRequest(BaseModel):
    field_only: bool = False


class AdminNodeCreate(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=40)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)


class AdminNodeUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    category: str | None = Field(default=None, min_length=1, max_length=40)
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)


class AdminEdgeCreate(BaseModel):
    from_node: str = Field(min_length=1)
    to_node: str = Field(min_length=1)
    distance_m: float = Field(gt=0.0)
    path_type: PathType
    is_accessible: bool = True
    is_open: bool = True
    congestion_level: float = Field(default=1.0, ge=1.0, le=3.0)
    bidirectional: bool = True


class AdminEdgeUpdate(BaseModel):
    distance_m: float | None = Field(default=None, gt=0.0)
    path_type: PathType | None = None
    is_accessible: bool | None = None
    is_open: bool | None = None
    congestion_level: float | None = Field(default=None, ge=1.0, le=3.0)
    bidirectional: bool | None = None


class AdminResponse(BaseModel):
    status: str
    data: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)