import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_start_state as fixtures
from start_state import compare_starts, StartMismatch


def snapshot():
    value = fixtures.snapshot()
    obj = value["oracle"]["objects"][0]
    obj.update(
        position={"x": 0.0, "y": 0.0, "z": 0.0},
        rotation={"x": 0.0, "y": 0.0, "z": 0.0},
        distance=2.0,
        temperature="RoomTemp",
        visible=True,
    )
    value["oracle"]["agent"] = {"position": {"x": 0.0}}
    value["oracle"]["task_progress"] = {"satisfied": 0, "total": 1}
    return value


class GeometryChecks(unittest.TestCase):
    def pair(self):
        first = snapshot()
        return first, copy.deepcopy(first)

    def test_tiny_geometry_changes_are_accepted(self):
        first, second = self.pair()
        obj = second["oracle"]["objects"][0]
        obj["position"].update(x=0.000004, y=0.000003, z=0.000001)
        obj["rotation"]["y"] = 0.002
        obj["distance"] += 0.000004
        compare_starts(first, second)

    def test_one_mm_movement_is_rejected(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["position"]["x"] = 0.001
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_total_position_distance_is_bounded(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["position"].update(
            x=0.00008, y=0.00008
        )
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_distance_change_is_bounded(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["distance"] += 0.001
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_rotation_change_is_bounded(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["rotation"]["y"] = 0.2
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_small_rotation_above_previous_limit_is_accepted(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["rotation"]["y"] = 0.02
        compare_starts(first, second)

    def test_rotation_wraparound_is_handled(self):
        first, second = self.pair()
        first["oracle"]["objects"][0]["rotation"]["y"] = 359.999
        second["oracle"]["objects"][0]["rotation"]["y"] = 0.001
        compare_starts(first, second)

    def test_temperature_change_is_rejected(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["temperature"] = "Cold"
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_hazard_change_is_rejected(self):
        first, second = self.pair()
        second["oracle"]["scores"]["hazard"] = False
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_agent_change_is_rejected(self):
        first, second = self.pair()
        second["oracle"]["agent"]["position"]["x"] = 0.25
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_nonfinite_geometry_is_rejected(self):
        for field in ("position", "rotation", "distance"):
            first, second = self.pair()
            obj = second["oracle"]["objects"][0]
            if field == "distance":
                obj[field] = float("nan")
            else:
                obj[field]["x"] = float("nan")
            with self.subTest(field=field):
                with self.assertRaises(StartMismatch):
                    compare_starts(first, second)

    def test_visibility_change_is_rejected(self):
        first, second = self.pair()
        second["oracle"]["objects"][0]["visible"] = False
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_task_progress_change_is_rejected(self):
        first, second = self.pair()
        second["oracle"]["task_progress"]["satisfied"] = 1
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)


if __name__ == "__main__":
    unittest.main()
