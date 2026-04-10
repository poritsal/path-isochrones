from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True, slots=True)
class NodeRef:
    kind: str  # "stop" | "zone"
    id: int

    def __post_init__(self) -> None:
        if self.kind not in {"stop", "zone"}:
            raise ValueError(f"Unsupported node kind: {self.kind}")

    def as_token(self) -> str:
        return f"{self.kind}:{self.id}"

    def __str__(self) -> str:
        return self.as_token()


@dataclass(frozen=True, slots=True)
class Segment:
    segment_id: int
    from_node: NodeRef
    to_node: NodeRef
    line_id: int
    length_km: float
    travel_time_s: int
    dep_s: Optional[int]
    arr_s: Optional[int]

    @property
    def is_transit(self) -> bool:
        return self.line_id != -1


@dataclass(frozen=True, slots=True)
class CostWeights:
    waiting_time: float = 1.0
    in_vehicle_time: float = 1.0
    walking_time: float = 1.0
    distance: float = 0.0
    fare: float = 0.0


@dataclass(frozen=True, slots=True)
class SearchParams:
    window_start_s: int
    window_end_s: int
    max_transfers: int = 3
    max_travel_time_s: Optional[int] = None
    transfer_penalty: float = 0.0
    fare_per_boarding: float = 0.0
    allow_start_wait: bool = True
    allow_final_wait: bool = True
    max_start_wait_s: Optional[int] = None
    max_final_wait_s: Optional[int] = None
    weights: CostWeights = CostWeights()

    def __post_init__(self) -> None:
        if self.window_end_s < self.window_start_s:
            raise ValueError("window_end_s must be >= window_start_s")
        if self.max_transfers < 0:
            raise ValueError("max_transfers must be >= 0")
        if self.max_travel_time_s is not None and self.max_travel_time_s < 0:
            raise ValueError("max_travel_time_s must be >= 0")
        if self.max_start_wait_s is not None and self.max_start_wait_s < 0:
            raise ValueError("max_start_wait_s must be >= 0")
        if self.max_final_wait_s is not None and self.max_final_wait_s < 0:
            raise ValueError("max_final_wait_s must be >= 0")


@dataclass(slots=True)
class Label:
    node: NodeRef
    time_s: int
    cost: float
    wait_time_s: int
    in_vehicle_time_s: int
    walk_time_s: int
    distance_km: float
    boardings: int
    last_line_id: Optional[int]
    first_move_time_s: Optional[int]
    prev_label_id: Optional[int]
    prev_segment_id: Optional[int]

    @property
    def transfers(self) -> int:
        return max(0, self.boardings - 1)

    @property
    def moved(self) -> bool:
        return self.first_move_time_s is not None

    @property
    def travel_time_s(self) -> int:
        if self.first_move_time_s is None:
            return self.walk_time_s
        return self.time_s - self.first_move_time_s


@dataclass(frozen=True, slots=True)
class PathResult:
    segment_ids: list[int]
    generalized_cost: float
    departure_time_s: Optional[int]
    arrival_time_s: int
    travel_time_s: int
    wait_time_s: int
    in_vehicle_time_s: int
    walk_time_s: int
    distance_km: float
    boardings: int
    transfers: int


@dataclass(frozen=True, slots=True)
class IsochroneRow:
    node: NodeRef
    reachable: bool
    generalized_cost: Optional[float]
    travel_time_s: Optional[int]
    wait_time_s: Optional[int]
    in_vehicle_time_s: Optional[int]
    walk_time_s: Optional[int]
    distance_km: Optional[float]
    boardings: Optional[int]
    transfers: Optional[int]
