from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .models import NodeRef, Segment


def _to_int(raw: str) -> int:
    return int(float(raw))


def _to_float(raw: str) -> float:
    return float(raw)


def _parse_endpoint(zone_id: str, stop_id: str) -> NodeRef:
    zone = _to_int(zone_id)
    stop = _to_int(stop_id)
    if zone != -1 and stop == -1:
        return NodeRef("zone", zone)
    if zone == -1 and stop != -1:
        return NodeRef("stop", stop)
    raise ValueError(f"Invalid endpoint combination: zone={zone}, stop={stop}")


class TransitGraph:
    def __init__(self, segments: Iterable[Segment]) -> None:
        self.segments = list(segments)
        self.segment_by_id = {segment.segment_id: segment for segment in self.segments}

        self.walk_out: dict[NodeRef, list[Segment]] = defaultdict(list)
        self.transit_out: dict[int, list[Segment]] = defaultdict(list)
        self.transit_dep_s: dict[int, list[int]] = {}

        self.nodes: set[NodeRef] = set()
        self.stop_ids: set[int] = set()
        self.zone_ids: set[int] = set()
        self.max_schedule_time_s = 0

        for segment in self.segments:
            self.nodes.add(segment.from_node)
            self.nodes.add(segment.to_node)
            if segment.from_node.kind == "stop":
                self.stop_ids.add(segment.from_node.id)
            else:
                self.zone_ids.add(segment.from_node.id)
            if segment.to_node.kind == "stop":
                self.stop_ids.add(segment.to_node.id)
            else:
                self.zone_ids.add(segment.to_node.id)

            if segment.is_transit:
                if segment.from_node.kind != "stop":
                    raise ValueError("Transit segment must start from a stop")
                if segment.dep_s is None or segment.arr_s is None:
                    raise ValueError("Transit segment must have dep_s and arr_s")
                self.transit_out[segment.from_node.id].append(segment)
                self.max_schedule_time_s = max(
                    self.max_schedule_time_s,
                    segment.dep_s,
                    segment.arr_s,
                )
            else:
                self.walk_out[segment.from_node].append(segment)
                self.max_schedule_time_s = max(self.max_schedule_time_s, segment.travel_time_s)

        for stop_id, edges in self.transit_out.items():
            edges.sort(key=lambda edge: edge.dep_s if edge.dep_s is not None else -1)
            self.transit_dep_s[stop_id] = [
                edge.dep_s if edge.dep_s is not None else -1 for edge in edges
            ]

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "TransitGraph":
        path = Path(csv_path)
        segments: list[Segment] = []

        with path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            required = {
                "from_zone_id",
                "from_stop_id",
                "to_zone_id",
                "to_stop_id",
                "line_id",
                "length",
                "time",
                "dep",
                "arr",
            }
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"CSV is missing required fields: {sorted(missing)}")

            for segment_id, row in enumerate(reader):
                from_node = _parse_endpoint(row["from_zone_id"], row["from_stop_id"])
                to_node = _parse_endpoint(row["to_zone_id"], row["to_stop_id"])
                line_id = _to_int(row["line_id"])
                dep = _to_int(row["dep"])
                arr = _to_int(row["arr"])
                dep_s = None if dep == -1 else dep
                arr_s = None if arr == -1 else arr
                segments.append(
                    Segment(
                        segment_id=segment_id,
                        from_node=from_node,
                        to_node=to_node,
                        line_id=line_id,
                        length_km=_to_float(row["length"]),
                        travel_time_s=_to_int(row["time"]),
                        dep_s=dep_s,
                        arr_s=arr_s,
                    )
                )

        return cls(segments)

    @classmethod
    def from_segments(cls, segments: Iterable[Segment]) -> "TransitGraph":
        return cls(segments)

    def reversed(self, anchor_time_s: int | None = None) -> tuple["TransitGraph", int]:
        anchor = anchor_time_s
        if anchor is None:
            # One extra day keeps all reversed times positive in one-day timetables.
            anchor = self.max_schedule_time_s + 24 * 3600

        reversed_segments: list[Segment] = []
        for segment in self.segments:
            if segment.is_transit:
                dep = segment.dep_s
                arr = segment.arr_s
                if dep is None or arr is None:
                    raise ValueError("Transit segment without dep/arr cannot be reversed")
                reversed_segments.append(
                    Segment(
                        segment_id=segment.segment_id,
                        from_node=segment.to_node,
                        to_node=segment.from_node,
                        line_id=segment.line_id,
                        length_km=segment.length_km,
                        travel_time_s=segment.travel_time_s,
                        dep_s=anchor - arr,
                        arr_s=anchor - dep,
                    )
                )
            else:
                reversed_segments.append(
                    Segment(
                        segment_id=segment.segment_id,
                        from_node=segment.to_node,
                        to_node=segment.from_node,
                        line_id=-1,
                        length_km=segment.length_km,
                        travel_time_s=segment.travel_time_s,
                        dep_s=None,
                        arr_s=None,
                    )
                )

        return TransitGraph.from_segments(reversed_segments), anchor
