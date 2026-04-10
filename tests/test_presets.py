from __future__ import annotations

import unittest

from transit_planner.presets import PRESETS, resolve_preset


class PresetsTests(unittest.TestCase):
    def test_student_preset_exists(self) -> None:
        self.assertIn("student", PRESETS)
        student = PRESETS["student"]
        self.assertGreaterEqual(student.max_transfers, 1)
        self.assertGreaterEqual(student.weights.waiting_time, 1.0)

    def test_resolve_custom(self) -> None:
        custom = resolve_preset("custom")
        self.assertEqual(custom.name, "custom")
        self.assertEqual(custom.max_transfers, 3)

    def test_unknown_preset_raises(self) -> None:
        with self.assertRaises(KeyError):
            resolve_preset("unknown")


if __name__ == "__main__":
    unittest.main()
