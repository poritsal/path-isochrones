from __future__ import annotations

import argparse
import unittest

from transit_planner.cli import _build_search_params
from transit_planner.presets import resolve_preset


class CliParamsTests(unittest.TestCase):
    def test_build_search_params_converts_transfer_penalty_minutes_to_seconds(self) -> None:
        args = argparse.Namespace(
            window_start="06:00",
            window_end="06:10",
            max_transfers=None,
            max_travel_time=None,
            transfer_penalty=20.0,
            fare_per_boarding=None,
            waiting_weight=None,
            in_vehicle_weight=None,
            walking_weight=None,
            distance_weight=None,
            fare_weight=None,
            allow_start_wait=False,
            allow_final_wait=False,
            max_start_wait="00:05",
            max_final_wait="00:07",
        )

        params = _build_search_params(args, resolve_preset("custom"))

        self.assertEqual(params.transfer_penalty, 1200.0)
        self.assertEqual(params.max_start_wait_s, 300)
        self.assertEqual(params.max_final_wait_s, 420)


if __name__ == "__main__":
    unittest.main()
