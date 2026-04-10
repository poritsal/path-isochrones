from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Iterable

from .models import IsochroneRow, NodeRef


TimeFormatter = Callable[[int | None], str | None]


def serialize_isochrone_row(row: IsochroneRow, format_time_s: TimeFormatter) -> dict[str, object]:
    return {
        "node": row.node.as_token(),
        "reachable": row.reachable,
        "generalized_cost": row.generalized_cost,
        "travel_time_s": row.travel_time_s,
        "travel_time_hms": format_time_s(row.travel_time_s) if row.travel_time_s is not None else None,
        "wait_time_s": row.wait_time_s,
        "in_vehicle_time_s": row.in_vehicle_time_s,
        "walk_time_s": row.walk_time_s,
        "distance_km": row.distance_km,
        "boardings": row.boardings,
        "transfers": row.transfers,
    }


def write_isochrone_csv(
    rows: Iterable[IsochroneRow],
    output_path: Path,
    format_time_s: TimeFormatter,
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=[
                "node",
                "reachable",
                "generalized_cost",
                "travel_time_s",
                "travel_time_hms",
                "wait_time_s",
                "in_vehicle_time_s",
                "walk_time_s",
                "distance_km",
                "boardings",
                "transfers",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(serialize_isochrone_row(row, format_time_s))


def load_node_coordinates_csv(csv_path: str | Path) -> dict[str, tuple[float, float]]:
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        headers = [header.strip().lower() for header in (reader.fieldnames or [])]
        if not headers:
            raise ValueError("Coordinates CSV has no headers")

        lon_key = _pick_first(headers, ["lon", "lng", "longitude", "x"])
        lat_key = _pick_first(headers, ["lat", "latitude", "y"])
        if lon_key is None or lat_key is None:
            raise ValueError(
                "Coordinates CSV must contain longitude and latitude columns "
                "(e.g. lon/lat or lng/latitude)."
            )

        normalized_rows: dict[str, tuple[float, float]] = {}
        for raw in reader:
            row = {key.strip().lower(): (value.strip() if value is not None else "") for key, value in raw.items()}
            token = _node_token_from_row(row)
            if token is None:
                continue
            lon = float(row[lon_key])
            lat = float(row[lat_key])
            normalized_rows[token] = (lon, lat)
    return normalized_rows


def build_isochrone_geojson(
    rows: Iterable[IsochroneRow],
    coordinates: dict[str, tuple[float, float]],
    format_time_s: TimeFormatter,
    fail_on_missing_coordinates: bool = False,
) -> tuple[dict[str, object], dict[str, object]]:
    features: list[dict[str, object]] = []
    missing_tokens: list[str] = []
    total_rows = 0

    for row in rows:
        total_rows += 1
        token = row.node.as_token()
        point = coordinates.get(token)
        if point is None:
            if fail_on_missing_coordinates:
                raise ValueError(f"Missing coordinates for node '{token}'")
            missing_tokens.append(token)
            continue

        lon, lat = point
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": serialize_isochrone_row(row, format_time_s),
            }
        )

    summary = {
        "rows_total": total_rows,
        "features_total": len(features),
        "missing_coordinates_total": len(missing_tokens),
        "missing_coordinates_examples": missing_tokens[:20],
    }

    payload: dict[str, object] = {
        "type": "FeatureCollection",
        "features": features,
        "metadata": summary,
    }
    return payload, summary


def write_isochrone_geojson(
    rows: Iterable[IsochroneRow],
    coordinates: dict[str, tuple[float, float]],
    output_path: Path,
    format_time_s: TimeFormatter,
    fail_on_missing_coordinates: bool = False,
) -> dict[str, object]:
    payload, summary = build_isochrone_geojson(
        rows=rows,
        coordinates=coordinates,
        format_time_s=format_time_s,
        fail_on_missing_coordinates=fail_on_missing_coordinates,
    )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_isochrone_summary_rows(
    rows: dict[str, list[IsochroneRow]],
    thresholds_s: list[int],
    format_time_s: TimeFormatter,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    sorted_thresholds = sorted(set(thresholds_s))

    for scope, scope_rows in rows.items():
        objects_total = len(scope_rows)
        reachable_rows = [row for row in scope_rows if row.reachable and row.travel_time_s is not None]
        reachable_total = len(reachable_rows)
        reachable_zones_total = sum(1 for row in reachable_rows if row.node.kind == "zone")
        reachable_stops_total = sum(1 for row in reachable_rows if row.node.kind == "stop")

        for threshold in sorted_thresholds:
            within = [row for row in reachable_rows if row.travel_time_s is not None and row.travel_time_s <= threshold]
            within_total = len(within)
            within_zones = sum(1 for row in within if row.node.kind == "zone")
            within_stops = sum(1 for row in within if row.node.kind == "stop")

            avg_time_s = None
            avg_cost = None
            if within:
                avg_time_s = sum(row.travel_time_s or 0 for row in within) / len(within)
                avg_cost = sum(row.generalized_cost or 0.0 for row in within) / len(within)

            out.append(
                {
                    "scope": scope,
                    "threshold_s": threshold,
                    "threshold_hms": format_time_s(threshold),
                    "objects_total": objects_total,
                    "reachable_total": reachable_total,
                    "reachable_zones_total": reachable_zones_total,
                    "reachable_stops_total": reachable_stops_total,
                    "within_total": within_total,
                    "within_zones": within_zones,
                    "within_stops": within_stops,
                    "within_share_of_scope_pct": (within_total / objects_total * 100.0) if objects_total else 0.0,
                    "within_share_of_reachable_pct": (within_total / reachable_total * 100.0)
                    if reachable_total
                    else 0.0,
                    "avg_within_travel_time_s": avg_time_s,
                    "avg_within_travel_time_hms": format_time_s(int(avg_time_s)) if avg_time_s is not None else None,
                    "avg_within_generalized_cost": avg_cost,
                }
            )

    return out


def write_isochrone_summary_csv(
    rows: dict[str, list[IsochroneRow]],
    output_path: Path,
    thresholds_s: list[int],
    format_time_s: TimeFormatter,
) -> list[dict[str, object]]:
    payload = build_isochrone_summary_rows(
        rows=rows,
        thresholds_s=thresholds_s,
        format_time_s=format_time_s,
    )
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=[
                "scope",
                "threshold_s",
                "threshold_hms",
                "objects_total",
                "reachable_total",
                "reachable_zones_total",
                "reachable_stops_total",
                "within_total",
                "within_zones",
                "within_stops",
                "within_share_of_scope_pct",
                "within_share_of_reachable_pct",
                "avg_within_travel_time_s",
                "avg_within_travel_time_hms",
                "avg_within_generalized_cost",
            ],
        )
        writer.writeheader()
        writer.writerows(payload)
    return payload


def _pick_first(options: list[str], preferred: list[str]) -> str | None:
    for key in preferred:
        if key in options:
            return key
    return None


def _node_token_from_row(row: dict[str, str]) -> str | None:
    node_col = _pick_first(list(row.keys()), ["node", "node_token", "token"])
    if node_col is not None and row.get(node_col):
        return _normalize_token(row[node_col])

    kind_col = _pick_first(list(row.keys()), ["node_kind", "kind", "type"])
    id_col = _pick_first(list(row.keys()), ["node_id", "id"])
    if kind_col is not None and id_col is not None and row.get(kind_col) and row.get(id_col):
        kind = row[kind_col].strip().lower()
        ident = int(float(row[id_col]))
        return NodeRef(kind, ident).as_token()

    stop_col = _pick_first(list(row.keys()), ["stop_id", "stop"])
    zone_col = _pick_first(list(row.keys()), ["zone_id", "zone"])

    stop_token = _token_from_scalar("stop", row.get(stop_col, "") if stop_col else "")
    zone_token = _token_from_scalar("zone", row.get(zone_col, "") if zone_col else "")
    if stop_token is not None and zone_token is not None:
        raise ValueError("Coordinates row contains both stop and zone ids; keep only one per row.")
    if stop_token is not None:
        return stop_token
    if zone_token is not None:
        return zone_token
    return None


def _token_from_scalar(kind: str, raw: str) -> str | None:
    value = raw.strip()
    if value == "":
        return None
    parsed = int(float(value))
    if parsed == -1:
        return None
    return NodeRef(kind, parsed).as_token()


def _normalize_token(raw: str) -> str:
    value = raw.strip().lower()
    if value.startswith("s:"):
        return NodeRef("stop", int(value.split(":", 1)[1])).as_token()
    if value.startswith("z:"):
        return NodeRef("zone", int(value.split(":", 1)[1])).as_token()
    if value.startswith("stop:") or value.startswith("zone:"):
        kind, ident_raw = value.split(":", 1)
        return NodeRef(kind, int(ident_raw)).as_token()
    if value.startswith("s") and value[1:].isdigit():
        return NodeRef("stop", int(value[1:])).as_token()
    if value.startswith("z") and value[1:].isdigit():
        return NodeRef("zone", int(value[1:])).as_token()
    raise ValueError(
        f"Invalid node token '{raw}' in coordinates CSV. Use stop:<id> or zone:<id>."
    )
