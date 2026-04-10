from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from transit_planner.polygonize import (
    build_isochrone_polygons,
    load_isochrone_points_geojson,
)


class PolygonizeTests(unittest.TestCase):
    def test_polygonize_thresholds_and_clusters(self) -> None:
        points_geojson = {
            "type": "FeatureCollection",
            "features": [
                _pt(0.0, 0.0, 300),
                _pt(0.0, 0.01, 300),
                _pt(0.01, 0.0, 300),
                _pt(1.0, 1.0, 700),
                _pt(1.0, 1.01, 700),
                _pt(1.01, 1.0, 700),
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.geojson"
            path.write_text(json.dumps(points_geojson), encoding="utf-8")
            points = load_isochrone_points_geojson(path)

        payload, summary = build_isochrone_polygons(
            points=points,
            thresholds_s=[400, 800],
            cluster_link_distance_m=2000,
            min_points=3,
        )
        self.assertEqual(payload["type"], "FeatureCollection")
        self.assertEqual(summary["thresholds_total"], 2)
        self.assertEqual(summary["polygons_total"], 3)
        self.assertEqual(len(payload["features"]), 3)

        thresholds = [feature["properties"]["threshold_s"] for feature in payload["features"]]
        self.assertEqual(thresholds.count(400), 1)
        self.assertEqual(thresholds.count(800), 2)

    def test_reachable_filter_is_applied(self) -> None:
        points_geojson = {
            "type": "FeatureCollection",
            "features": [
                _pt(0.0, 0.0, 300, reachable=True),
                _pt(0.0, 0.01, 300, reachable=True),
                _pt(0.01, 0.0, 300, reachable=False),
                _pt(0.01, 0.01, 300, reachable=True),
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.geojson"
            path.write_text(json.dumps(points_geojson), encoding="utf-8")
            points = load_isochrone_points_geojson(path)

        payload, summary = build_isochrone_polygons(
            points=points,
            thresholds_s=[400],
            cluster_link_distance_m=2000,
            min_points=3,
        )
        self.assertEqual(summary["polygons_total"], 1)
        self.assertEqual(len(payload["features"]), 1)

    def test_concave_method_reduces_area_on_l_shape(self) -> None:
        points_geojson = {
            "type": "FeatureCollection",
            "features": [
                _pt(0.0, 0.0, 300),
                _pt(0.0, 3.0, 300),
                _pt(1.0, 3.0, 300),
                _pt(1.0, 1.0, 300),
                _pt(2.0, 1.0, 300),
                _pt(2.0, 3.0, 300),
                _pt(3.0, 3.0, 300),
                _pt(3.0, 0.0, 300),
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.geojson"
            path.write_text(json.dumps(points_geojson), encoding="utf-8")
            points = load_isochrone_points_geojson(path)

        convex_payload, convex_summary = build_isochrone_polygons(
            points=points,
            thresholds_s=[400],
            cluster_link_distance_m=500000,
            min_points=3,
            method="convex",
        )
        concave_payload, concave_summary = build_isochrone_polygons(
            points=points,
            thresholds_s=[400],
            cluster_link_distance_m=500000,
            min_points=3,
            method="concave",
            concave_k=3,
        )

        self.assertEqual(convex_summary["polygons_total"], 1)
        self.assertEqual(concave_summary["polygons_total"], 1)
        convex_ring = convex_payload["features"][0]["geometry"]["coordinates"][0]
        concave_ring = concave_payload["features"][0]["geometry"]["coordinates"][0]
        convex_area = _polygon_area(convex_ring)
        concave_area = _polygon_area(concave_ring)
        self.assertLess(concave_area, convex_area)
        self.assertGreater(concave_area, 0.0)
        self.assertEqual(concave_payload["features"][0]["properties"]["method"], "concave")


def _pt(lon: float, lat: float, travel_time_s: int, reachable: bool = True) -> dict[str, object]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "travel_time_s": travel_time_s,
            "reachable": reachable,
        },
    }


def _polygon_area(ring: list[list[float]]) -> float:
    area = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


if __name__ == "__main__":
    unittest.main()
