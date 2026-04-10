from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .exports import (
    load_node_coordinates_csv,
    serialize_isochrone_row,
    write_isochrone_csv,
    write_isochrone_geojson,
    write_isochrone_summary_csv,
)
from .graph import TransitGraph
from .models import CostWeights, IsochroneRow, NodeRef, SearchParams
from .polygonize import (
    build_isochrone_polygons,
    load_isochrone_points_geojson,
    write_isochrone_polygons_geojson,
)
from .presets import PRESETS, SearchPreset, preset_names, resolve_preset
from .router import TransitRouter


def parse_node(token: str) -> NodeRef:
    raw = token.strip().lower()
    if not raw:
        raise ValueError("Empty node token")

    if raw.startswith("stop:"):
        return NodeRef("stop", int(raw.split(":", 1)[1]))
    if raw.startswith("zone:"):
        return NodeRef("zone", int(raw.split(":", 1)[1]))
    if raw.startswith("s:"):
        return NodeRef("stop", int(raw.split(":", 1)[1]))
    if raw.startswith("z:"):
        return NodeRef("zone", int(raw.split(":", 1)[1]))
    if raw.startswith("s") and raw[1:].isdigit():
        return NodeRef("stop", int(raw[1:]))
    if raw.startswith("z") and raw[1:].isdigit():
        return NodeRef("zone", int(raw[1:]))

    raise ValueError(f"Unsupported node format '{token}'. Use stop:<id> or zone:<id>.")


def parse_nodes_list(raw: str) -> list[NodeRef]:
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Nodes list is empty")
    return [parse_node(token) for token in tokens]


def parse_time_s(raw: str) -> int:
    value = raw.strip()
    if value.isdigit():
        return int(value)
    parts = value.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(
            f"Invalid time '{raw}'. Use seconds or HH:MM[:SS], for example 07:30 or 07:30:15."
        )
    h = int(parts[0])
    m = int(parts[1])
    s = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= m <= 59 and 0 <= s <= 59):
        raise ValueError(f"Invalid time '{raw}'. Minutes and seconds must be in [0, 59].")
    return h * 3600 + m * 60 + s


def parse_optional_time_s(raw: str | None) -> int | None:
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    return parse_time_s(value)


def parse_time_thresholds(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return [15 * 60, 30 * 60, 45 * 60, 60 * 60]
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Summary thresholds list is empty")
    return [parse_time_s(token) for token in tokens]


def format_time_s(value: int | None) -> str | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None

    total_s = int(round(numeric))
    if total_s < 0:
        return None

    days, rem = divmod(total_s, 24 * 3600)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    base = f"{h:02d}:{m:02d}:{s:02d}"
    if days == 0:
        return base
    return f"{days}d+{base}"


def _add_search_params_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        choices=["custom", *preset_names()],
        default="custom",
        help="Preset profile for search parameters. Explicit flags override preset values.",
    )
    parser.add_argument(
        "--window-start",
        required=True,
        help="Window start in seconds or HH:MM[:SS].",
    )
    parser.add_argument(
        "--window-end",
        required=True,
        help="Window end in seconds or HH:MM[:SS].",
    )
    parser.add_argument(
        "--max-transfers",
        type=int,
        default=None,
        help="Maximum number of transfers (default from selected preset).",
    )
    parser.add_argument(
        "--max-travel-time",
        default=None,
        help=(
            "Optional cap for total travel time (seconds or HH:MM[:SS]); "
            "labels above this threshold are pruned."
        ),
    )
    parser.add_argument(
        "--transfer-penalty",
        type=float,
        default=None,
        help="Transfer penalty in minutes; converted to seconds inside the model.",
    )
    parser.add_argument(
        "--fare-per-boarding",
        type=float,
        default=None,
        help="Base fare amount for each transit boarding (default from preset).",
    )
    parser.add_argument(
        "--waiting-weight",
        type=float,
        default=None,
        help="Weight for waiting time (default from preset).",
    )
    parser.add_argument(
        "--in-vehicle-weight",
        type=float,
        default=None,
        help="Weight for in-vehicle time (default from preset).",
    )
    parser.add_argument(
        "--walking-weight",
        type=float,
        default=None,
        help="Weight for walking time (default from preset).",
    )
    parser.add_argument(
        "--distance-weight",
        type=float,
        default=None,
        help="Weight for segment distance in kilometers (default from preset).",
    )
    parser.add_argument(
        "--fare-weight",
        type=float,
        default=None,
        help="Weight for fare component (default from preset).",
    )
    parser.add_argument(
        "--allow-start-wait",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow waiting before the first boarding (default from preset).",
    )
    parser.add_argument(
        "--allow-final-wait",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow waiting after the final alighting in arrive-mode queries.",
    )
    parser.add_argument(
        "--max-start-wait",
        default=None,
        help=(
            "Optional cap for start waiting before the first boarding "
            "(seconds or HH:MM[:SS])."
        ),
    )
    parser.add_argument(
        "--max-final-wait",
        default=None,
        help=(
            "Optional cap for final waiting in arrive-mode queries "
            "(seconds or HH:MM[:SS])."
        ),
    )


def _build_search_params(args: argparse.Namespace, preset: SearchPreset) -> SearchParams:
    weights = CostWeights(
        waiting_time=preset.weights.waiting_time
        if args.waiting_weight is None
        else args.waiting_weight,
        in_vehicle_time=preset.weights.in_vehicle_time
        if args.in_vehicle_weight is None
        else args.in_vehicle_weight,
        walking_time=preset.weights.walking_time
        if args.walking_weight is None
        else args.walking_weight,
        distance=preset.weights.distance
        if args.distance_weight is None
        else args.distance_weight,
        fare=preset.weights.fare if args.fare_weight is None else args.fare_weight,
    )

    max_travel_time_s = parse_optional_time_s(args.max_travel_time)
    transfer_penalty_minutes = (
        preset.transfer_penalty if args.transfer_penalty is None else args.transfer_penalty
    )

    return SearchParams(
        window_start_s=parse_time_s(args.window_start),
        window_end_s=parse_time_s(args.window_end),
        max_transfers=preset.max_transfers if args.max_transfers is None else args.max_transfers,
        max_travel_time_s=max_travel_time_s,
        transfer_penalty=transfer_penalty_minutes * 60.0,
        fare_per_boarding=preset.fare_per_boarding
        if args.fare_per_boarding is None
        else args.fare_per_boarding,
        allow_start_wait=preset.allow_start_wait
        if args.allow_start_wait is None
        else args.allow_start_wait,
        allow_final_wait=preset.allow_final_wait
        if args.allow_final_wait is None
        else args.allow_final_wait,
        max_start_wait_s=parse_optional_time_s(args.max_start_wait),
        max_final_wait_s=parse_optional_time_s(args.max_final_wait),
        weights=weights,
    )


def _sorted_isochrone_rows(
    rows: dict[NodeRef, IsochroneRow],
    sort_by: str,
) -> list[IsochroneRow]:
    out = list(rows.values())
    if sort_by == "cost":
        out.sort(
            key=lambda row: (
                not row.reachable,
                float("inf") if row.generalized_cost is None else row.generalized_cost,
                row.node.kind,
                row.node.id,
            )
        )
        return out
    if sort_by == "time":
        out.sort(
            key=lambda row: (
                not row.reachable,
                float("inf") if row.travel_time_s is None else row.travel_time_s,
                row.node.kind,
                row.node.id,
            )
        )
        return out
    out.sort(key=lambda row: (row.node.kind, row.node.id))
    return out


def _filter_isochrone_rows(
    rows: list[IsochroneRow],
    include_unreachable: bool,
    reachable_within_s: int | None,
    max_generalized_cost: float | None,
) -> list[IsochroneRow]:
    filtered: list[IsochroneRow] = []
    for row in rows:
        if not row.reachable:
            if include_unreachable and reachable_within_s is None and max_generalized_cost is None:
                filtered.append(row)
            continue

        if reachable_within_s is not None:
            if row.travel_time_s is None or row.travel_time_s > reachable_within_s:
                continue
        if max_generalized_cost is not None:
            if row.generalized_cost is None or row.generalized_cost > max_generalized_cost:
                continue
        filtered.append(row)
    return filtered


def _preset_payload(preset: SearchPreset) -> dict[str, object]:
    return {
        "name": preset.name,
        "description": preset.description,
        "max_transfers": preset.max_transfers,
        "transfer_penalty": preset.transfer_penalty,
        "fare_per_boarding": preset.fare_per_boarding,
        "allow_start_wait": preset.allow_start_wait,
        "allow_final_wait": preset.allow_final_wait,
        "weights": {
            "waiting_time": preset.weights.waiting_time,
            "in_vehicle_time": preset.weights.in_vehicle_time,
            "walking_time": preset.weights.walking_time,
            "distance": preset.weights.distance,
            "fare": preset.weights.fare,
        },
    }


def _compute_isochrone_context(
    router: TransitRouter,
    args: argparse.Namespace,
    params: SearchParams,
) -> dict[str, object]:
    seeds = parse_nodes_list(args.seeds)
    rows = router.isochrone(seeds=seeds, params=params, mode=args.mode)
    sorted_rows = _sorted_isochrone_rows(rows, sort_by=args.sort_by)

    reachable_within_s = parse_time_s(args.reachable_within) if args.reachable_within else None
    export_rows = _filter_isochrone_rows(
        sorted_rows,
        include_unreachable=args.include_unreachable,
        reachable_within_s=reachable_within_s,
        max_generalized_cost=args.max_generalized_cost,
    )
    reachable_total = sum(1 for row in sorted_rows if row.reachable)
    return {
        "seeds": seeds,
        "sorted_rows": sorted_rows,
        "reachable_within_s": reachable_within_s,
        "export_rows": export_rows,
        "reachable_total": reachable_total,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transit_planner",
        description=(
            "Public transit shortest path and isochrone engine for schedule-based and walking segments."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    presets_parser = subparsers.add_parser(
        "presets",
        help="Show built-in search presets.",
    )
    presets_parser.add_argument(
        "--format",
        choices=["table", "json"],
        default="table",
        help="Output format for preset descriptions.",
    )

    polygonize_parser = subparsers.add_parser(
        "polygonize",
        help="Build isochrone polygons from point GeoJSON.",
    )
    polygonize_parser.add_argument(
        "--points-geojson",
        required=True,
        help="Path to point GeoJSON produced by isochrone --format geojson.",
    )
    polygonize_parser.add_argument(
        "--output",
        default="isochrone_polygons.geojson",
        help="Output polygon GeoJSON path.",
    )
    polygonize_parser.add_argument(
        "--thresholds",
        default="00:10,00:20,00:30,00:45,01:00",
        help=(
            "Comma-separated travel-time thresholds "
            "(seconds or HH:MM[:SS]), e.g. 00:10,00:20,00:30."
        ),
    )
    polygonize_parser.add_argument(
        "--cluster-link-distance",
        type=float,
        default=1200.0,
        help="Single-link clustering distance in meters (default: 1200).",
    )
    polygonize_parser.add_argument(
        "--method",
        choices=["convex", "concave"],
        default="convex",
        help="Polygonization method.",
    )
    polygonize_parser.add_argument(
        "--concave-k",
        type=int,
        default=3,
        help="Initial k for concave hull (ignored for convex).",
    )
    polygonize_parser.add_argument(
        "--min-points",
        type=int,
        default=3,
        help="Minimum number of points required to build one polygon (default: 3).",
    )
    polygonize_parser.add_argument(
        "--time-property",
        default="travel_time_s",
        help="Point property field with travel time in seconds.",
    )
    polygonize_parser.add_argument(
        "--reachable-property",
        default="reachable",
        help="Point property field with boolean reachability flag.",
    )

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run full map pipeline: isochrone points + summary + polygons.",
    )
    pipeline_parser.add_argument("--data", required=True, help="Path to segments CSV.")
    pipeline_parser.add_argument(
        "--mode",
        choices=["depart", "arrive"],
        default="depart",
        help=(
            "depart: from seeds to all objects. "
            "arrive: from all objects to seeds (arrival-window query)."
        ),
    )
    pipeline_parser.add_argument(
        "--seeds",
        required=True,
        help="Comma-separated seed objects, e.g. zone:3,stop:41.",
    )
    pipeline_parser.add_argument(
        "--coords",
        required=True,
        help="Path to coordinates CSV for point layer export.",
    )
    pipeline_parser.add_argument(
        "--out-prefix",
        default="isochrone",
        help="Output prefix for generated files if specific outputs are omitted.",
    )
    pipeline_parser.add_argument(
        "--points-output",
        help="Optional points GeoJSON output path (default: <out-prefix>_points.geojson).",
    )
    pipeline_parser.add_argument(
        "--summary-output",
        help="Optional summary CSV output path (default: <out-prefix>_summary.csv).",
    )
    pipeline_parser.add_argument(
        "--polygons-output",
        help="Optional polygons GeoJSON output path (default: <out-prefix>_polygons.geojson).",
    )
    pipeline_parser.add_argument(
        "--include-unreachable",
        action="store_true",
        help="Include unreachable objects in intermediate point export if no threshold filters are set.",
    )
    pipeline_parser.add_argument(
        "--reachable-within",
        default=None,
        help="Keep only reachable objects with travel time <= threshold (seconds or HH:MM[:SS]).",
    )
    pipeline_parser.add_argument(
        "--max-generalized-cost",
        type=float,
        default=None,
        help="Keep only reachable objects with generalized_cost <= threshold.",
    )
    pipeline_parser.add_argument(
        "--sort-by",
        choices=["node", "cost", "time"],
        default="node",
        help="Sorting mode for intermediate rows.",
    )
    pipeline_parser.add_argument(
        "--fail-on-missing-coordinates",
        action="store_true",
        help="Fail if any exported point has no coordinates.",
    )
    pipeline_parser.add_argument(
        "--summary-thresholds",
        default=None,
        help=(
            "Comma-separated time thresholds for summary bins "
            "(seconds or HH:MM[:SS]), e.g. 00:15,00:30,00:45,01:00."
        ),
    )
    pipeline_parser.add_argument(
        "--polygon-thresholds",
        default="00:10,00:20,00:30,00:45,01:00",
        help=(
            "Comma-separated travel-time thresholds for polygons "
            "(seconds or HH:MM[:SS])."
        ),
    )
    pipeline_parser.add_argument(
        "--cluster-link-distance",
        type=float,
        default=1200.0,
        help="Single-link clustering distance in meters for polygonization.",
    )
    pipeline_parser.add_argument(
        "--method",
        choices=["convex", "concave"],
        default="concave",
        help="Polygonization method.",
    )
    pipeline_parser.add_argument(
        "--concave-k",
        type=int,
        default=3,
        help="Initial k for concave hull (ignored for convex).",
    )
    pipeline_parser.add_argument(
        "--min-points",
        type=int,
        default=3,
        help="Minimum number of points required to build one polygon.",
    )
    _add_search_params_arguments(pipeline_parser)

    path_parser = subparsers.add_parser("path", help="Find shortest path between two objects.")
    path_parser.add_argument("--data", required=True, help="Path to segments CSV.")
    path_parser.add_argument(
        "--mode",
        choices=["depart", "arrive"],
        default="depart",
        help="depart: departure-window query, arrive: arrival-window query.",
    )
    path_parser.add_argument("--origin", required=True, help="Origin object, e.g. zone:3 or stop:41.")
    path_parser.add_argument(
        "--destination",
        required=True,
        help="Destination object, e.g. zone:12 or stop:355.",
    )
    path_parser.add_argument(
        "--output",
        help="Optional JSON output path. If omitted, JSON is printed to stdout.",
    )
    _add_search_params_arguments(path_parser)

    iso_parser = subparsers.add_parser(
        "isochrone",
        help="Compute generalized-cost reachability to all objects.",
    )
    iso_parser.add_argument("--data", required=True, help="Path to segments CSV.")
    iso_parser.add_argument(
        "--mode",
        choices=["depart", "arrive"],
        default="depart",
        help=(
            "depart: from seeds to all objects. "
            "arrive: from all objects to seeds (arrival-window query)."
        ),
    )
    iso_parser.add_argument(
        "--seeds",
        required=True,
        help="Comma-separated seed objects, e.g. zone:3,stop:41.",
    )
    iso_parser.add_argument(
        "--format",
        choices=["csv", "json", "geojson"],
        default="csv",
        help="Output format for isochrone results.",
    )
    iso_parser.add_argument(
        "--output",
        help=(
            "Output path. If omitted: JSON is printed to stdout; CSV defaults to isochrone_results.csv."
        ),
    )
    iso_parser.add_argument(
        "--include-unreachable",
        action="store_true",
        help="Include unreachable objects in output (without threshold filters).",
    )
    iso_parser.add_argument(
        "--reachable-within",
        default=None,
        help="Keep only reachable objects with travel time <= threshold (seconds or HH:MM[:SS]).",
    )
    iso_parser.add_argument(
        "--max-generalized-cost",
        type=float,
        default=None,
        help="Keep only reachable objects with generalized_cost <= threshold.",
    )
    iso_parser.add_argument(
        "--sort-by",
        choices=["node", "cost", "time"],
        default="node",
        help="Sorting mode for output rows.",
    )
    iso_parser.add_argument(
        "--coords",
        help=(
            "Path to coordinates CSV used for GeoJSON export. Supported columns: "
            "node + lon/lat OR node_kind+node_id + lon/lat OR stop_id/zone_id + lon/lat."
        ),
    )
    iso_parser.add_argument(
        "--fail-on-missing-coordinates",
        action="store_true",
        help="For GeoJSON export, fail if any exported node has no coordinates.",
    )
    iso_parser.add_argument(
        "--summary-output",
        help=(
            "Optional summary CSV output path. For geojson format, "
            "defaults to <geojson_stem>_summary.csv."
        ),
    )
    iso_parser.add_argument(
        "--summary-thresholds",
        default=None,
        help=(
            "Comma-separated time thresholds for summary bins "
            "(seconds or HH:MM[:SS]), e.g. 00:15,00:30,00:45,01:00."
        ),
    )
    _add_search_params_arguments(iso_parser)

    return parser


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        payload = [_preset_payload(PRESETS[name]) for name in preset_names()]
        if args.format == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        for preset in payload:
            print(f"{preset['name']}: {preset['description']}")
            print(
                "  max_transfers={max_transfers}, transfer_penalty_min={transfer_penalty}, "
                "allow_start_wait={allow_start_wait}, allow_final_wait={allow_final_wait}".format(
                    **preset
                )
            )
            weights = preset["weights"]
            print(
                "  weights(wait={waiting_time}, in_vehicle={in_vehicle_time}, walk={walking_time}, "
                "distance={distance}, fare={fare})".format(**weights)
            )
        return 0

    if args.command == "polygonize":
        thresholds = parse_time_thresholds(args.thresholds)
        points = load_isochrone_points_geojson(
            geojson_path=args.points_geojson,
            time_property=args.time_property,
            reachable_property=args.reachable_property,
        )
        payload, summary = build_isochrone_polygons(
            points=points,
            thresholds_s=thresholds,
            cluster_link_distance_m=args.cluster_link_distance,
            min_points=args.min_points,
            method=args.method,
            concave_k=args.concave_k,
        )
        output_path = Path(args.output)
        write_isochrone_polygons_geojson(payload, output_path)
        print(str(output_path.resolve()))
        print(
            "polygons_total={polygons_total}; thresholds_total={thresholds_total}; points_total={points_total}; method={method}".format(
                **summary
            )
        )
        return 0

    graph = TransitGraph.from_csv(args.data)
    router = TransitRouter(graph)
    preset = resolve_preset(args.preset)
    params = _build_search_params(args, preset)

    if args.command == "path":
        origin = parse_node(args.origin)
        destination = parse_node(args.destination)
        result = router.shortest_path(origin, destination, params=params, mode=args.mode)
        if result is None:
            payload = {
                "found": False,
                "message": "Path is not reachable under current constraints.",
                "preset": preset.name,
            }
        else:
            payload = {
                "found": True,
                "mode": args.mode,
                "preset": _preset_payload(preset),
                "origin": origin.as_token(),
                "destination": destination.as_token(),
                "window": {
                    "start_s": params.window_start_s,
                    "end_s": params.window_end_s,
                    "start_hms": format_time_s(params.window_start_s),
                    "end_hms": format_time_s(params.window_end_s),
                    "max_travel_time_s": params.max_travel_time_s,
                    "max_travel_time_hms": format_time_s(params.max_travel_time_s)
                    if params.max_travel_time_s is not None
                    else None,
                },
                "resolved_params": {
                    "max_transfers": params.max_transfers,
                    "transfer_penalty": params.transfer_penalty,
                    "transfer_penalty_minutes": params.transfer_penalty / 60.0,
                    "fare_per_boarding": params.fare_per_boarding,
                    "allow_start_wait": params.allow_start_wait,
                    "allow_final_wait": params.allow_final_wait,
                    "max_start_wait_s": params.max_start_wait_s,
                    "max_start_wait_hms": format_time_s(params.max_start_wait_s)
                    if params.max_start_wait_s is not None
                    else None,
                    "max_final_wait_s": params.max_final_wait_s,
                    "max_final_wait_hms": format_time_s(params.max_final_wait_s)
                    if params.max_final_wait_s is not None
                    else None,
                    "weights": {
                        "waiting_time": params.weights.waiting_time,
                        "in_vehicle_time": params.weights.in_vehicle_time,
                        "walking_time": params.weights.walking_time,
                        "distance": params.weights.distance,
                        "fare": params.weights.fare,
                    },
                },
                "metrics": {
                    "generalized_cost": result.generalized_cost,
                    "departure_time_s": result.departure_time_s,
                    "departure_time_hms": format_time_s(result.departure_time_s),
                    "arrival_time_s": result.arrival_time_s,
                    "arrival_time_hms": format_time_s(result.arrival_time_s),
                    "travel_time_s": result.travel_time_s,
                    "travel_time_hms": format_time_s(result.travel_time_s),
                    "wait_time_s": result.wait_time_s,
                    "in_vehicle_time_s": result.in_vehicle_time_s,
                    "walk_time_s": result.walk_time_s,
                    "distance_km": result.distance_km,
                    "boardings": result.boardings,
                    "transfers": result.transfers,
                },
                "segment_ids": result.segment_ids,
                "segments": router.segment_dicts(result.segment_ids),
            }

        output = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(output, encoding="utf-8")
        else:
            print(output)
        return 0

    if args.command in {"isochrone", "pipeline"}:
        context = _compute_isochrone_context(router=router, args=args, params=params)
        seeds = context["seeds"]
        sorted_rows = context["sorted_rows"]
        reachable_within_s = context["reachable_within_s"]
        export_rows = context["export_rows"]
        reachable_total = context["reachable_total"]

        if args.command == "isochrone":
            if args.format == "json":
                payload = {
                    "mode": args.mode,
                    "preset": _preset_payload(preset),
                    "seeds": [seed.as_token() for seed in seeds],
                    "window": {
                        "start_s": params.window_start_s,
                        "end_s": params.window_end_s,
                        "start_hms": format_time_s(params.window_start_s),
                        "end_hms": format_time_s(params.window_end_s),
                        "max_travel_time_s": params.max_travel_time_s,
                        "max_travel_time_hms": format_time_s(params.max_travel_time_s)
                        if params.max_travel_time_s is not None
                        else None,
                    },
                    "filters": {
                        "include_unreachable": args.include_unreachable,
                        "reachable_within_s": reachable_within_s,
                        "reachable_within_hms": format_time_s(reachable_within_s)
                        if reachable_within_s is not None
                        else None,
                        "max_generalized_cost": args.max_generalized_cost,
                    },
                    "summary": {
                        "objects_total": len(sorted_rows),
                        "reachable_total": reachable_total,
                        "exported_total": len(export_rows),
                    },
                    "results": [serialize_isochrone_row(row, format_time_s) for row in export_rows],
                }
                output = json.dumps(payload, ensure_ascii=False, indent=2)
                if args.output:
                    Path(args.output).write_text(output, encoding="utf-8")
                else:
                    print(output)
                return 0

            if args.format == "csv":
                output_path = Path(args.output) if args.output else Path("isochrone_results.csv")
                write_isochrone_csv(export_rows, output_path, format_time_s)
                if args.summary_output:
                    thresholds = parse_time_thresholds(args.summary_thresholds)
                    summary_payload = write_isochrone_summary_csv(
                        rows={"all": sorted_rows, "exported": export_rows},
                        output_path=Path(args.summary_output),
                        thresholds_s=thresholds,
                        format_time_s=format_time_s,
                    )
                    print(str(Path(args.summary_output).resolve()))
                    print(f"summary_rows={len(summary_payload)}")
                print(str(output_path.resolve()))
                return 0

            if args.coords is None:
                parser.error("--coords is required when --format geojson")
            coordinates = load_node_coordinates_csv(args.coords)
            output_path = Path(args.output) if args.output else Path("isochrone_points.geojson")
            summary = write_isochrone_geojson(
                rows=export_rows,
                coordinates=coordinates,
                output_path=output_path,
                format_time_s=format_time_s,
                fail_on_missing_coordinates=args.fail_on_missing_coordinates,
            )
            summary_thresholds = parse_time_thresholds(args.summary_thresholds)
            summary_output = (
                Path(args.summary_output)
                if args.summary_output
                else output_path.with_name(f"{output_path.stem}_summary.csv")
            )
            summary_payload = write_isochrone_summary_csv(
                rows={"all": sorted_rows, "exported": export_rows},
                output_path=summary_output,
                thresholds_s=summary_thresholds,
                format_time_s=format_time_s,
            )
            print(str(output_path.resolve()))
            print(str(summary_output.resolve()))
            print(
                "features_total={features_total}; missing_coordinates_total={missing_coordinates_total}".format(
                    **summary
                )
            )
            print(f"summary_rows={len(summary_payload)}")
            return 0

        # pipeline command
        prefix = Path(args.out_prefix)
        points_output = Path(args.points_output) if args.points_output else Path(f"{prefix}_points.geojson")
        summary_output = Path(args.summary_output) if args.summary_output else Path(f"{prefix}_summary.csv")
        polygons_output = (
            Path(args.polygons_output) if args.polygons_output else Path(f"{prefix}_polygons.geojson")
        )

        coordinates = load_node_coordinates_csv(args.coords)
        points_summary = write_isochrone_geojson(
            rows=export_rows,
            coordinates=coordinates,
            output_path=points_output,
            format_time_s=format_time_s,
            fail_on_missing_coordinates=args.fail_on_missing_coordinates,
        )
        summary_thresholds = parse_time_thresholds(args.summary_thresholds)
        summary_payload = write_isochrone_summary_csv(
            rows={"all": sorted_rows, "exported": export_rows},
            output_path=summary_output,
            thresholds_s=summary_thresholds,
            format_time_s=format_time_s,
        )

        polygon_thresholds = parse_time_thresholds(args.polygon_thresholds)
        points = load_isochrone_points_geojson(points_output)
        polygons_payload, polygons_summary = build_isochrone_polygons(
            points=points,
            thresholds_s=polygon_thresholds,
            cluster_link_distance_m=args.cluster_link_distance,
            min_points=args.min_points,
            method=args.method,
            concave_k=args.concave_k,
        )
        write_isochrone_polygons_geojson(polygons_payload, polygons_output)

        print(str(points_output.resolve()))
        print(str(summary_output.resolve()))
        print(str(polygons_output.resolve()))
        print(
            "features_total={features_total}; missing_coordinates_total={missing_coordinates_total}; summary_rows={summary_rows}; polygons_total={polygons_total}; method={method}".format(
                features_total=points_summary["features_total"],
                missing_coordinates_total=points_summary["missing_coordinates_total"],
                summary_rows=len(summary_payload),
                polygons_total=polygons_summary["polygons_total"],
                method=polygons_summary["method"],
            )
        )
        return 0

    parser.error("Unsupported command")
    return 2


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
