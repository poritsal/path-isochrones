from __future__ import annotations

import unittest

from transit_planner.graph import TransitGraph
from transit_planner.models import CostWeights, NodeRef, SearchParams, Segment
from transit_planner.router import TransitRouter


class TransitRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        zone1 = NodeRef("zone", 1)
        zone2 = NodeRef("zone", 2)
        zone3 = NodeRef("zone", 3)
        stop1 = NodeRef("stop", 1)
        stop2 = NodeRef("stop", 2)
        stop3 = NodeRef("stop", 3)
        stop4 = NodeRef("stop", 4)
        stop5 = NodeRef("stop", 5)

        segments = [
            Segment(0, zone1, stop1, -1, 0.2, 60, None, None),
            Segment(1, stop3, zone2, -1, 0.2, 60, None, None),
            Segment(2, stop1, stop2, 10, 1.0, 60, 100, 160),
            Segment(3, stop2, stop3, 10, 1.0, 60, 160, 220),
            Segment(4, stop1, stop3, 20, 2.0, 190, 130, 320),
            Segment(5, stop1, stop4, 30, 1.0, 30, 90, 120),
            Segment(6, stop4, stop5, 31, 1.0, 60, 130, 190),
            Segment(7, stop5, zone3, -1, 0.2, 50, None, None),
        ]

        self.zone1 = zone1
        self.zone2 = zone2
        self.zone3 = zone3
        self.router = TransitRouter(TransitGraph.from_segments(segments))
        self.params = SearchParams(
            window_start_s=0,
            window_end_s=200,
            max_transfers=3,
            transfer_penalty=0.0,
            fare_per_boarding=0.0,
            allow_start_wait=True,
            allow_final_wait=True,
            weights=CostWeights(),
        )

    def test_depart_path_prefers_better_cost(self) -> None:
        result = self.router.shortest_path(self.zone1, self.zone2, self.params, mode="depart")
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.segment_ids, [0, 2, 3, 1])
        self.assertEqual(result.departure_time_s, 40)
        self.assertEqual(result.arrival_time_s, 280)
        self.assertEqual(result.travel_time_s, 240)
        self.assertEqual(result.wait_time_s, 0)
        self.assertEqual(result.transfers, 0)

    def test_arrive_mode_respects_arrival_window(self) -> None:
        with_final_wait = SearchParams(
            window_start_s=280,
            window_end_s=320,
            max_transfers=3,
            transfer_penalty=0.0,
            fare_per_boarding=0.0,
            allow_start_wait=True,
            allow_final_wait=True,
            weights=CostWeights(),
        )
        result_with_wait = self.router.shortest_path(
            self.zone1,
            self.zone2,
            with_final_wait,
            mode="arrive",
        )
        self.assertIsNotNone(result_with_wait)
        assert result_with_wait is not None
        self.assertEqual(result_with_wait.segment_ids, [0, 2, 3, 1])
        self.assertEqual(result_with_wait.departure_time_s, 40)
        self.assertEqual(result_with_wait.arrival_time_s, 280)
        self.assertGreaterEqual(result_with_wait.arrival_time_s, 280)
        self.assertLessEqual(result_with_wait.arrival_time_s, 320)

        no_final_wait = SearchParams(
            window_start_s=280,
            window_end_s=320,
            max_transfers=3,
            transfer_penalty=0.0,
            fare_per_boarding=0.0,
            allow_start_wait=True,
            allow_final_wait=False,
            weights=CostWeights(),
        )
        result_no_wait = self.router.shortest_path(self.zone1, self.zone2, no_final_wait, mode="arrive")
        self.assertIsNotNone(result_no_wait)
        assert result_no_wait is not None
        self.assertEqual(result_no_wait.segment_ids, [0, 2, 3, 1])
        self.assertEqual(result_no_wait.departure_time_s, 40)
        self.assertEqual(result_no_wait.arrival_time_s, 280)
        self.assertGreaterEqual(result_no_wait.arrival_time_s, 280)
        self.assertLessEqual(result_no_wait.arrival_time_s, 320)

    def test_transfer_limit_blocks_multi_line_route(self) -> None:
        no_transfer = SearchParams(
            window_start_s=0,
            window_end_s=200,
            max_transfers=0,
            transfer_penalty=0.0,
            fare_per_boarding=0.0,
            allow_start_wait=True,
            allow_final_wait=True,
            weights=CostWeights(),
        )
        blocked = self.router.shortest_path(self.zone1, self.zone3, no_transfer, mode="depart")
        self.assertIsNone(blocked)

        one_transfer = SearchParams(
            window_start_s=0,
            window_end_s=200,
            max_transfers=1,
            transfer_penalty=0.0,
            fare_per_boarding=0.0,
            allow_start_wait=True,
            allow_final_wait=True,
            weights=CostWeights(),
        )
        reachable = self.router.shortest_path(self.zone1, self.zone3, one_transfer, mode="depart")
        self.assertIsNotNone(reachable)
        assert reachable is not None
        self.assertEqual(reachable.segment_ids, [0, 5, 6, 7])
        self.assertEqual(reachable.transfers, 1)

    def test_isochrone_reports_zone_metrics(self) -> None:
        rows = self.router.isochrone([self.zone1], self.params, mode="depart")
        row = rows[self.zone2]
        self.assertTrue(row.reachable)
        self.assertEqual(row.travel_time_s, 240)
        self.assertEqual(row.transfers, 0)


class TeacherSampleRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        zone1 = NodeRef("zone", 1)
        zone2 = NodeRef("zone", 2)
        stop1 = NodeRef("stop", 1)
        stop2 = NodeRef("stop", 2)
        stop3 = NodeRef("stop", 3)
        stop4 = NodeRef("stop", 4)

        segments = [
            Segment(0, zone2, stop4, -1, 0.6, 540, None, None),
            Segment(1, zone1, stop1, -1, 0.6, 540, None, None),
            Segment(2, stop1, zone1, -1, 0.6, 540, None, None),
            Segment(3, stop4, zone2, -1, 0.6, 540, None, None),
            Segment(4, stop1, stop2, 1, 10.0, 720, 22200, 22920),
            Segment(5, stop2, stop3, 1, 10.0, 1200, 22920, 24120),
            Segment(6, stop3, stop4, 1, 7.0, 780, 24120, 24900),
            Segment(7, stop1, stop2, 2, 10.0, 720, 24900, 25620),
            Segment(8, stop2, stop3, 2, 10.0, 1200, 25620, 26820),
            Segment(9, stop3, stop4, 2, 7.0, 780, 26820, 27600),
            Segment(10, stop1, stop2, 3, 10.0, 720, 26700, 27420),
            Segment(11, stop2, stop3, 3, 10.0, 1200, 27420, 28620),
            Segment(12, stop3, stop4, 3, 7.0, 780, 28620, 29400),
            Segment(13, stop4, stop3, 4, 7.0, 780, 22800, 23580),
            Segment(14, stop3, stop2, 4, 10.0, 1200, 23580, 24780),
            Segment(15, stop2, stop1, 4, 10.0, 720, 24780, 25500),
            Segment(16, stop4, stop3, 5, 7.0, 780, 25500, 26280),
            Segment(17, stop3, stop2, 5, 10.0, 1200, 26280, 27480),
            Segment(18, stop2, stop1, 5, 10.0, 720, 27480, 28200),
            Segment(19, stop4, stop3, 6, 7.0, 780, 27900, 28680),
            Segment(20, stop3, stop2, 6, 10.0, 1200, 28680, 29880),
            Segment(21, stop2, stop1, 6, 10.0, 720, 29880, 30600),
            Segment(22, stop2, stop4, 7, 10.0, 960, 23100, 24060),
            Segment(23, stop2, stop4, 8, 10.0, 960, 25500, 26460),
            Segment(24, stop2, stop4, 9, 10.0, 960, 27900, 28860),
            Segment(25, stop4, stop2, 10, 10.0, 960, 24300, 25260),
            Segment(26, stop4, stop2, 11, 10.0, 960, 26700, 27660),
            Segment(27, stop4, stop2, 12, 10.0, 960, 29100, 30060),
        ]

        self.origin = zone1
        self.destination = zone2
        self.router = TransitRouter(TransitGraph.from_segments(segments))

    def _params(
        self,
        *,
        window_start_s: int,
        window_end_s: int,
        max_transfers: int,
        transfer_penalty: float = 0.0,
        allow_start_wait: bool = False,
        max_start_wait_s: int | None = None,
    ) -> SearchParams:
        return SearchParams(
            window_start_s=window_start_s,
            window_end_s=window_end_s,
            max_transfers=max_transfers,
            transfer_penalty=transfer_penalty,
            fare_per_boarding=0.0,
            allow_start_wait=allow_start_wait,
            allow_final_wait=False,
            max_start_wait_s=max_start_wait_s,
            weights=CostWeights(),
        )

    def test_depart_window_shifts_exit_to_avoid_first_wait(self) -> None:
        result = self.router.shortest_path(
            self.origin,
            self.destination,
            self._params(
                window_start_s=6 * 3600,
                window_end_s=6 * 3600 + 10 * 60,
                max_transfers=0,
            ),
            mode="depart",
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.segment_ids, [1, 4, 5, 6, 3])
        self.assertEqual(result.departure_time_s, 6 * 3600 + 60)
        self.assertEqual(result.wait_time_s, 0)
        self.assertEqual(result.travel_time_s, 63 * 60)

    def test_transfer_penalty_in_seconds_changes_best_route(self) -> None:
        result = self.router.shortest_path(
            self.origin,
            self.destination,
            self._params(
                window_start_s=6 * 3600,
                window_end_s=6 * 3600 + 10 * 60,
                max_transfers=1,
                transfer_penalty=20 * 60.0,
            ),
            mode="depart",
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.segment_ids, [1, 4, 5, 6, 3])
        self.assertEqual(result.transfers, 0)

    def test_bounded_start_wait_allows_late_first_boarding(self) -> None:
        result = self.router.shortest_path(
            self.origin,
            self.destination,
            self._params(
                window_start_s=5 * 3600 + 30 * 60,
                window_end_s=6 * 3600,
                max_transfers=0,
                allow_start_wait=True,
                max_start_wait_s=5 * 60,
            ),
            mode="depart",
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.departure_time_s, 6 * 3600)
        self.assertEqual(result.wait_time_s, 60)
        self.assertEqual(result.travel_time_s, 64 * 60)

    def test_first_boarding_is_forbidden_when_start_wait_is_disabled(self) -> None:
        result = self.router.shortest_path(
            self.origin,
            self.destination,
            self._params(
                window_start_s=5 * 3600 + 30 * 60,
                window_end_s=6 * 3600,
                max_transfers=0,
            ),
            mode="depart",
        )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
