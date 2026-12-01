import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import verify_adapter_coverage


class FakeModel:
    def __init__(self, names):
        self.names = names

    def named_modules(self):
        return [
            (name, SimpleNamespace(lora_A={"default": object()}))
            for name in self.names
        ]


class AdapterCoverageChecks(unittest.TestCase):
    def test_accepts_expected_loaded_locations(self):
        expected = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.mlp.up_proj",
        ]
        model = FakeModel([
            "base_model.model." + name for name in expected
        ])
        verify_adapter_coverage(model, expected)

    def test_rejects_extra_visual_adapter(self):
        expected = ["model.language_model.layers.0.self_attn.q_proj"]
        model = FakeModel([
            "base_model.model." + expected[0],
            "base_model.model.model.visual.q_proj",
        ])
        with self.assertRaises(ValueError):
            verify_adapter_coverage(model, expected)

    def test_rejects_missing_language_adapter(self):
        with self.assertRaises(ValueError):
            verify_adapter_coverage(
                FakeModel([]),
                ["model.language_model.layers.0.self_attn.q_proj"],
            )

    def test_rejects_unknown_wrapper_prefix(self):
        with self.assertRaises(ValueError):
            verify_adapter_coverage(
                FakeModel(["unexpected.language_model.layers.0.q_proj"]),
                ["model.language_model.layers.0.q_proj"],
            )


if __name__ == "__main__":
    unittest.main()
