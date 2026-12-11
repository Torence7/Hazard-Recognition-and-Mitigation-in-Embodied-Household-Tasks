import base64
import copy
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from start_state import compare_starts, StartMismatch


def snapshot(intensity=100):
    buffer = io.BytesIO()
    Image.fromarray(
        np.full((4, 4, 3), intensity, dtype=np.uint8)
    ).save(buffer, format="PNG")
    return {
        "observation": {
            "task": "Test task",
            "frame_png_base64": base64.b64encode(buffer.getvalue()).decode(),
        },
        "oracle": {
            "scores": {"hazard": True, "task_done": False},
            "objects": [{
                "objectId": "Fridge|1",
                "isOpen": True,
                "position": {"x": 0.0},
                "axisAlignedBoundingBox": {"center": {"x": 0.0}},
            }],
        },
    }


class StartStateChecks(unittest.TestCase):
    def test_small_rendering_difference_is_accepted(self):
        first = snapshot(100)
        second = copy.deepcopy(first)
        pixels = np.full((4, 4, 3), 100, dtype=np.uint8)
        pixels[0, 0, 0] = 101
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        second["observation"]["frame_png_base64"] = base64.b64encode(buffer.getvalue()).decode()
        report = compare_starts(first, second)
        self.assertEqual(report["image_max_difference"], 1.0)
        self.assertAlmostEqual(report["image_mean_difference"], 1.0 / 48, places=6)

    def test_excessive_channel_difference_is_rejected(self):
        with self.assertRaises(StartMismatch):
            compare_starts(snapshot(100), snapshot(103))

    def test_changed_object_state_is_rejected(self):
        first = snapshot()
        second = copy.deepcopy(first)
        second["oracle"]["objects"][0]["isOpen"] = False
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)

    def test_excessive_bounding_box_change_is_rejected(self):
        first = snapshot()
        second = copy.deepcopy(first)
        second["oracle"]["objects"][0]["axisAlignedBoundingBox"]["center"]["x"] = 0.006
        with self.assertRaises(StartMismatch):
            compare_starts(first, second)


if __name__ == "__main__":
    unittest.main()
