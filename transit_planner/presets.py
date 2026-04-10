from __future__ import annotations

from dataclasses import dataclass

from .models import CostWeights


@dataclass(frozen=True, slots=True)
class SearchPreset:
    name: str
    description: str
    max_transfers: int
    transfer_penalty: float
    fare_per_boarding: float
    allow_start_wait: bool
    allow_final_wait: bool
    weights: CostWeights


DEFAULT_PRESET = SearchPreset(
    name="custom",
    description="Neutral baseline (no extra penalties, equal time weights).",
    max_transfers=3,
    transfer_penalty=0.0,
    fare_per_boarding=0.0,
    allow_start_wait=True,
    allow_final_wait=True,
    weights=CostWeights(
        waiting_time=1.0,
        in_vehicle_time=1.0,
        walking_time=1.0,
        distance=0.0,
        fare=0.0,
    ),
)


PRESETS: dict[str, SearchPreset] = {
    "student": SearchPreset(
        name="student",
        description="Student profile: allows up to 3 transfers with moderate transfer penalty.",
        max_transfers=3,
        transfer_penalty=5.0,
        fare_per_boarding=0.0,
        allow_start_wait=True,
        allow_final_wait=True,
        weights=CostWeights(
            waiting_time=1.2,
            in_vehicle_time=1.0,
            walking_time=1.3,
            distance=0.0,
            fare=0.0,
        ),
    ),
    "balanced": SearchPreset(
        name="balanced",
        description="Balanced profile: fewer transfers and stronger waiting/transfer penalties.",
        max_transfers=2,
        transfer_penalty=7.5,
        fare_per_boarding=0.0,
        allow_start_wait=True,
        allow_final_wait=True,
        weights=CostWeights(
            waiting_time=1.5,
            in_vehicle_time=1.0,
            walking_time=1.4,
            distance=0.0,
            fare=0.0,
        ),
    ),
    "strict": SearchPreset(
        name="strict",
        description="Strict profile: discourages waiting/walking and transfer-heavy itineraries.",
        max_transfers=1,
        transfer_penalty=11.6666666667,
        fare_per_boarding=0.0,
        allow_start_wait=True,
        allow_final_wait=True,
        weights=CostWeights(
            waiting_time=2.0,
            in_vehicle_time=1.0,
            walking_time=1.8,
            distance=0.0,
            fare=0.0,
        ),
    ),
}


def preset_names() -> list[str]:
    return sorted(PRESETS.keys())


def resolve_preset(name: str | None) -> SearchPreset:
    if not name or name == "custom":
        return DEFAULT_PRESET
    preset = PRESETS.get(name)
    if preset is None:
        raise KeyError(f"Unknown preset: {name}")
    return preset
