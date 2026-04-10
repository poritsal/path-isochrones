from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from transit_planner.cli import run


class PipelineCliTests(unittest.TestCase):
    def test_pipeline_creates_points_summary_and_polygons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "segments.csv"
            coords_path = root / "coords.csv"
            out_prefix = root / "layer"

            with data_path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(
                    [
                        "from_zone_id",
                        "from_stop_id",
                        "to_zone_id",
                        "to_stop_id",
                        "line_id",
                        "length",
                        "time",
                        "dep",
                        "arr",
                    ]
                )
                writer.writerow([1, -1, -1, 10, -1, 0.1, 60, -1, -1])   # zone1 -> stop10
                writer.writerow([-1, 10, -1, 11, 1, 1.0, 100, 120, 220])  # stop10 -> stop11
                writer.writerow([-1, 11, 2, -1, -1, 0.1, 60, -1, -1])   # stop11 -> zone2

            with coords_path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(["node", "lon", "lat"])
                writer.writerow(["zone:1", 37.6000, 55.7500])
                writer.writerow(["stop:10", 37.6010, 55.7510])
                writer.writerow(["stop:11", 37.6020, 55.7520])
                writer.writerow(["zone:2", 37.6030, 55.7530])

            with redirect_stdout(io.StringIO()):
                rc = run(
                    [
                        "pipeline",
                        "--data",
                        str(data_path),
                        "--mode",
                        "depart",
                        "--seeds",
                        "zone:1",
                        "--window-start",
                        "00:00",
                        "--window-end",
                        "00:05",
                        "--coords",
                        str(coords_path),
                        "--out-prefix",
                        str(out_prefix),
                        "--summary-thresholds",
                        "00:05,00:10",
                        "--polygon-thresholds",
                        "00:10",
                        "--cluster-link-distance",
                        "2000",
                        "--method",
                        "convex",
                        "--min-points",
                        "3",
                    ]
                )
            self.assertEqual(rc, 0)

            points = Path(f"{out_prefix}_points.geojson")
            summary = Path(f"{out_prefix}_summary.csv")
            polygons = Path(f"{out_prefix}_polygons.geojson")

            self.assertTrue(points.exists())
            self.assertTrue(summary.exists())
            self.assertTrue(polygons.exists())


if __name__ == "__main__":
    unittest.main()
