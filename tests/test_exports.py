from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from transit_planner.exports import (
    build_isochrone_geojson,
    build_isochrone_summary_rows,
    load_node_coordinates_csv,
    write_isochrone_geojson,
    write_isochrone_summary_csv,
)
from transit_planner.models import IsochroneRow, NodeRef


def _format_time(value: int | None) -> str | None:
    if value is None:
        return None
    return str(value)


class ExportsTests(unittest.TestCase):
    def test_load_node_coordinates_schema_a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "coords.csv"
            with path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(["node", "lon", "lat"])
                writer.writerow(["stop:1", "37.5", "55.7"])
                writer.writerow(["zone:2", "37.6", "55.8"])

            coords = load_node_coordinates_csv(path)
            self.assertEqual(coords["stop:1"], (37.5, 55.7))
            self.assertEqual(coords["zone:2"], (37.6, 55.8))

    def test_load_node_coordinates_schema_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "coords.csv"
            with path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(["node_kind", "node_id", "lon", "lat"])
                writer.writerow(["stop", "1", "37.5", "55.7"])
                writer.writerow(["zone", "2", "37.6", "55.8"])

            coords = load_node_coordinates_csv(path)
            self.assertEqual(coords["stop:1"], (37.5, 55.7))
            self.assertEqual(coords["zone:2"], (37.6, 55.8))

    def test_build_geojson_skips_missing_coordinates(self) -> None:
        rows = [
            IsochroneRow(
                node=NodeRef("stop", 1),
                reachable=True,
                generalized_cost=100.0,
                travel_time_s=100,
                wait_time_s=10,
                in_vehicle_time_s=60,
                walk_time_s=30,
                distance_km=1.2,
                boardings=1,
                transfers=0,
            ),
            IsochroneRow(
                node=NodeRef("zone", 2),
                reachable=True,
                generalized_cost=200.0,
                travel_time_s=200,
                wait_time_s=20,
                in_vehicle_time_s=120,
                walk_time_s=60,
                distance_km=2.2,
                boardings=2,
                transfers=1,
            ),
        ]
        payload, summary = build_isochrone_geojson(
            rows=rows,
            coordinates={"stop:1": (37.5, 55.7)},
            format_time_s=_format_time,
        )
        self.assertEqual(payload["type"], "FeatureCollection")
        self.assertEqual(len(payload["features"]), 1)
        self.assertEqual(summary["features_total"], 1)
        self.assertEqual(summary["missing_coordinates_total"], 1)
        self.assertEqual(summary["missing_coordinates_examples"], ["zone:2"])

    def test_write_geojson_file(self) -> None:
        rows = [
            IsochroneRow(
                node=NodeRef("stop", 1),
                reachable=True,
                generalized_cost=100.0,
                travel_time_s=100,
                wait_time_s=10,
                in_vehicle_time_s=60,
                walk_time_s=30,
                distance_km=1.2,
                boardings=1,
                transfers=0,
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.geojson"
            summary = write_isochrone_geojson(
                rows=rows,
                coordinates={"stop:1": (37.5, 55.7)},
                output_path=path,
                format_time_s=_format_time,
            )
            self.assertTrue(path.exists())
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["type"], "FeatureCollection")
            self.assertEqual(len(data["features"]), 1)
            self.assertEqual(summary["features_total"], 1)

    def test_build_summary_rows(self) -> None:
        rows = [
            IsochroneRow(
                node=NodeRef("zone", 1),
                reachable=True,
                generalized_cost=100.0,
                travel_time_s=600,
                wait_time_s=10,
                in_vehicle_time_s=400,
                walk_time_s=190,
                distance_km=2.0,
                boardings=1,
                transfers=0,
            ),
            IsochroneRow(
                node=NodeRef("stop", 2),
                reachable=True,
                generalized_cost=200.0,
                travel_time_s=1200,
                wait_time_s=20,
                in_vehicle_time_s=800,
                walk_time_s=380,
                distance_km=3.0,
                boardings=1,
                transfers=0,
            ),
            IsochroneRow(
                node=NodeRef("stop", 3),
                reachable=False,
                generalized_cost=None,
                travel_time_s=None,
                wait_time_s=None,
                in_vehicle_time_s=None,
                walk_time_s=None,
                distance_km=None,
                boardings=None,
                transfers=None,
            ),
        ]
        payload = build_isochrone_summary_rows(
            rows={"all": rows, "exported": rows[:2]},
            thresholds_s=[900, 1800],
            format_time_s=_format_time,
        )
        self.assertEqual(len(payload), 4)
        first = payload[0]
        self.assertEqual(first["scope"], "all")
        self.assertEqual(first["threshold_s"], 900)
        self.assertEqual(first["within_total"], 1)
        self.assertEqual(first["within_zones"], 1)
        self.assertEqual(first["within_stops"], 0)

    def test_write_summary_csv_file(self) -> None:
        rows = [
            IsochroneRow(
                node=NodeRef("zone", 1),
                reachable=True,
                generalized_cost=100.0,
                travel_time_s=600,
                wait_time_s=10,
                in_vehicle_time_s=400,
                walk_time_s=190,
                distance_km=2.0,
                boardings=1,
                transfers=0,
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            payload = write_isochrone_summary_csv(
                rows={"all": rows, "exported": rows},
                output_path=path,
                thresholds_s=[900],
                format_time_s=_format_time,
            )
            self.assertEqual(len(payload), 2)
            self.assertTrue(path.exists())
            raw = path.read_text(encoding="utf-8")
            self.assertIn("scope,threshold_s", raw)
            self.assertIn("all,900", raw)


if __name__ == "__main__":
    unittest.main()
